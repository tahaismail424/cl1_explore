"""Held-out synthetic-spike recovery on stimulated CL1 trials."""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from numbers import Integral

import numpy as np
import pandas as pd

from ..filters import SPIKE_BAND_HZ, SpikeBandpass
from ..io.recording import (
    EVENT_SEPARATION_MS,
    N_ELECTRODES,
    UV_PER_COUNT,
    WAVEFORM_HALF_WIDTH_MS,
    _baseline_statistics,
    _threshold_event_times,
)
from .remover import ArtifactRemover


def _leave_one_out_median(trials):
    """Return the median without each trial, sorting only once per sample and channel."""
    n = len(trials)
    if n < 2:
        raise ValueError("Leave-one-out artifact fitting requires at least two repeats per arm")
    ordered = np.sort(trials, axis=0)
    middle = n // 2
    lower, center = ordered[middle - 1:middle + 1]
    if n % 2 == 0:
        return np.where(trials <= lower, center, lower)
    upper = ordered[middle + 1]
    lo = np.where(trials < center, center, lower)
    hi = np.where(trials > center, center, upper)
    return (lo + hi) * 0.5


def _offsets(traces, pre):
    return np.median(traces[:, :pre], axis=1)


def _median_waveform(snippets, minimum, amplitude_uv):
    if len(snippets) < minimum:
        return None
    waveform = np.median(snippets, axis=0)
    # Taper the endpoints to zero while preserving the alignment of the median peak.
    waveform *= np.hanning(waveform.size)
    peak = float(np.max(np.abs(waveform)))
    if not np.isfinite(peak) or peak <= 0:
        return None
    if amplitude_uv is not None:
        waveform *= amplitude_uv / (UV_PER_COUNT * peak)
    return waveform


class _Validation:
    def __init__(self, remover, multiplier, minimum, polarity, amplitude_uv, electrodes,
                 template_multiplier=4.0, bandpass_hz=SPIKE_BAND_HZ):
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("multiplier must be finite and positive")
        if isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum < 1:
            raise ValueError("min_waveforms must be a positive integer")
        if polarity not in {"both", "below", "above"}:
            raise ValueError("polarity must be 'both', 'below', or 'above'")
        if amplitude_uv is not None and (not np.isfinite(amplitude_uv) or amplitude_uv <= 0):
            raise ValueError("amplitude_uv must be finite and positive")
        if not electrodes or any(not isinstance(e, Integral) or not 0 <= e < N_ELECTRODES for e in electrodes):
            raise ValueError("listening electrodes must be channel numbers between 0 and 63")
        self.remover = remover
        self.recording = remover.recording
        self.multiplier = float(multiplier)
        self.template_multiplier = float(template_multiplier)
        self.minimum = minimum
        self.polarity = polarity
        self.amplitude_uv = amplitude_uv
        self.electrodes = np.array(list(dict.fromkeys(electrodes)))
        entry = self.recording.recording()
        self.pre = entry["pre"]
        self.fs = entry["fs"]
        self.bandpass = SpikeBandpass(self.fs, bandpass_hz) if bandpass_hz is not None else None
        self.times = self.recording.time_ms()
        self.radius = max(1, round(WAVEFORM_HALF_WIDTH_MS * self.fs / 1000))
        self.min_gap = int(EVENT_SEPARATION_MS * self.fs / 1000)
        if not self.pre or not entry["arms"].get("sham", {}).get("n"):
            raise ValueError("Synthetic validation requires sham trials with a pre-pulse baseline")

        sham = self.recording._cached_or_read_arm("sham")[:, :, self.electrodes].astype(np.float32)
        offsets = _offsets(sham, self.pre)
        self.noise = (self.recording._spike_band_noise(self.bandpass, self.electrodes)
                      if self.bandpass is not None else _baseline_statistics(sham[:, :self.pre].copy())[1])
        snippets = self.snippets(sham, offsets, None)
        self.sham_waveforms = [
            _median_waveform(list(chain.from_iterable(trials)), minimum, amplitude_uv)
            for trials in snippets
        ]
        self.polynomial = remover if remover.mode == "polynomial" else ArtifactRemover(
            self.recording, mode="polynomial", artifact_window_ms=remover.artifact_window_ms,
            poly_order=remover.poly_order,
        )
        self.eraasr_usable = remover._eraasr_usable_channels() if remover.mode == "eraasr" else None

    def detect(self, traces, offsets, window, noise=None, *, for_template=False):
        if self.bandpass is not None:
            traces = self.bandpass.apply(traces, axis=1)
            offsets = np.zeros_like(offsets)
        peaks = _threshold_event_times(
            traces, offsets, self.noise if noise is None else noise, self.times, self.min_gap,
            multiplier=self.template_multiplier if for_template else self.multiplier,
            polarity=self.polarity, window=window,
        )
        result = np.empty(len(peaks), dtype=object)
        result[:] = peaks
        return result.reshape(len(traces), len(self.electrodes))

    def snippets(self, traces, offsets, window):
        detected = self.detect(traces, offsets, window, for_template=True)
        result = [[[] for _ in traces] for _ in self.electrodes]
        for trial, channel in np.ndindex(detected.shape):
            for peak in np.searchsorted(self.times, detected[trial, channel]):
                if self.radius <= peak < len(self.times) - self.radius:
                    # Inject the original waveform at a peak selected in the
                    # detection band, then apply the bandpass after correction.
                    portion = traces[trial, peak - self.radius:peak + self.radius + 1, channel]
                    if np.isfinite(portion).all():
                        result[channel][trial].append(portion - offsets[trial, channel])
        return result

    def polynomial_controls(self, raw):
        corrected = raw.astype(np.float32, copy=True)
        self.polynomial._polynomial(corrected)
        return corrected

    def uninjected_polynomial(self, key, raw):
        saved = self.recording.corrected_arms.get("polynomial", {})
        parameters = self.recording.artifact_parameters.get("polynomial")
        if key in saved and parameters == self.polynomial._parameters():
            return saved[key]
        return self.polynomial_controls(raw)

    def fallbacks(self, cleaned, offsets):
        # Keep the whole source snippet beyond the early validation interval.
        lower = 5.0 + self.radius * 1000 / self.fs
        return self.snippets(cleaned[:, :, self.electrodes], offsets, (lower, self.times[-1]))

    def prepare_templates(self, offsets, cleaned):
        needed = [w is None and n > 0 for w, n in zip(self.sham_waveforms, self.noise)]
        fallback = self.fallbacks(cleaned, offsets) if any(needed) else None
        templates = np.zeros((len(offsets), 2 * self.radius + 1, len(self.electrodes)), dtype=np.float32)
        sources = np.full(offsets.shape, None, dtype=object)
        for channel, waveform in enumerate(self.sham_waveforms):
            if waveform is not None:
                templates[:, :, channel] = waveform
                sources[:, channel] = "sham"
            elif needed[channel]:
                trials = fallback[channel]
                for held_out in range(len(trials)):
                    pool = list(chain.from_iterable(trials[:held_out] + trials[held_out + 1:]))
                    waveform = _median_waveform(pool, self.minimum, self.amplitude_uv)
                    if waveform is not None:
                        templates[held_out, :, channel] = waveform
                        sources[held_out, channel] = "polynomial"
        return templates, sources

    def held_out_controls(self, target, offsets, electrode, cfg, arms, weak, currents):
        read = self.recording._cached_or_read_arm

        def centered(key):
            data = read(key)[:, :, self.electrodes].astype(np.float32)
            return data[:, self.pre:] - _offsets(data, self.pre)[:, None, :]

        control = target.copy()
        post = target[:, self.pre:] - offsets[:, None, :]
        if self.remover.mode == "median":
            predicted = _leave_one_out_median(post)
        elif self.remover.mode == "weak_pulse":
            pair = weak[cfg]
            predicted = pair["ratio"] * np.median(centered(arms[electrode, pair["g"]]), axis=0)
        elif self.remover.mode == "four_pulse":
            if len(post) < 2:
                raise ValueError("Leave-one-out artifact fitting requires at least two repeats per arm")
            # Only the target clip is held out. Repeats in other arms have independent IDs.
            other = sum(current * centered(arms[electrode, other_cfg]).mean(axis=0)
                        for other_cfg, current in currents.items() if other_cfg != cfg)
            target_mean = (post.sum(axis=0) - post) / (len(post) - 1)
            slope = (other + currents[cfg] * target_mean) / sum(i * i for i in currents.values())
            predicted = currents[cfg] * slope
        else:
            raise ValueError(f"No template-based validation for {self.remover.mode!r}")
        control[:, self.pre:] -= predicted
        return control

    def evaluate(self, job, arms, weak, currents, positions, samples, tolerance, inject_at_control_crossings):
        electrode, cfg, key = job
        raw = self.recording._cached_or_read_arm(key)
        target = raw[:, :, self.electrodes].astype(np.float32)
        offsets = _offsets(target, self.pre)
        polynomial = self.remover.mode == "polynomial"
        need_fallback = any(w is None and n > 0 for w, n in zip(self.sham_waveforms, self.noise))
        cleaned = self.uninjected_polynomial(key, raw) if polynomial or need_fallback else None
        eraasr = None
        if polynomial:
            control = cleaned[:, :, self.electrodes]
        elif self.eraasr_usable is not None:
            eraasr = self.remover._eraasr(raw, electrode, key, self.eraasr_usable,
                                         targets=self.electrodes, keep_projections=True)
            control = eraasr.traces
        else:
            control = self.held_out_controls(target, offsets, electrode, cfg, arms, weak, currents)
        templates, sources = self.prepare_templates(offsets, cleaned)
        actual_times = self.times[samples]
        tolerance += 1e-9  # Keep peaks at the inclusive floating-point boundary.
        control_peaks = self.detect(control, offsets, (actual_times[0] - tolerance, actual_times[-1] + tolerance))
        grid_shape = (*sources.shape, len(samples))
        control_crossings = np.zeros(grid_shape, dtype=bool)
        has_template = pd.notna(sources) & (self.noise > 0)
        detections = np.full(grid_shape, np.nan)
        attempted = np.zeros(grid_shape, dtype=bool)
        for index, (sample, when) in enumerate(zip(samples, actual_times)):
            for row in np.ndindex(sources.shape):
                control_crossings[*row, index] = any(abs(peak - when) <= tolerance for peak in control_peaks[row])
            eligible = has_template
            if not inject_at_control_crossings:
                eligible = eligible & ~control_crossings[:, :, index]
            attempted[:, :, index] = eligible
            active = np.flatnonzero(eligible.any(axis=1))
            if not active.size:
                continue
            inject = slice(sample - self.radius, sample + self.radius + 1)
            additions = templates[active] * eligible[active, None, :]
            if polynomial:
                injected = raw[active].astype(np.float32)
                injected[:, inject, self.electrodes] += additions
                test = self.polynomial_controls(injected)[:, :, self.electrodes]
            elif eraasr is not None:
                test = eraasr.injected(control, active, self.electrodes, eligible[active], inject, additions)
            else:
                # Injection and subtraction commute for a frozen in-fold template.
                test = control[active].copy()
                test[:, inject] += additions
            noise = np.where(eligible[active, None, :], self.noise, 0)
            peaks = self.detect(test, offsets[active], (when - tolerance, when + tolerance), noise)
            for local, channel in np.argwhere(eligible[active]):
                if peaks[local, channel]:
                    detections[active[local], channel, index] = min(
                        peaks[local, channel], key=lambda peak: abs(peak - when)
                    )

        rows = []
        for trial, channel in np.ndindex(sources.shape):
            hit = np.isfinite(detections[trial, channel])
            trials_tested = attempted[trial, channel].sum()
            source = sources[trial, channel]
            rows.append({
                "stim_electrode": electrode, "cfg": cfg, "trial": trial,
                "electrode": self.electrodes[channel],
                "template_source": source,
                "detection_threshold_uv": float(self.multiplier * self.noise[channel] * UV_PER_COUNT)
                if self.noise[channel] > 0 else np.nan,
                "injected_amplitude_uv": float(np.max(np.abs(templates[trial, :, channel])) * UV_PER_COUNT) if source else np.nan,
                "control_peaks_ms": control_peaks[trial, channel],
                "control_crossing_positions_ms": tuple(positions[control_crossings[trial, channel]]),
                "excluded_positions_ms": () if inject_at_control_crossings else tuple(positions[control_crossings[trial, channel]]),
                "attempted_positions_ms": tuple(positions[attempted[trial, channel]]),
                "detected_spikes_ms": tuple(zip(positions[hit], detections[trial, channel, hit])),
                "synthetic_detection_rate": hit.sum() / trials_tested if trials_tested else np.nan,
                "control_crossing_rate": control_crossings[trial, channel].mean() if self.noise[channel] > 0 else np.nan,
            })
        return rows


def synthetic_waveform(remover, stim_electrode, cfg, electrode, multiplier, minimum, polarity,
                       held_out, amplitude_uv, bandpass_hz):
    validation = _Validation(remover, multiplier, minimum, polarity, amplitude_uv, [electrode],
                             template_multiplier=multiplier, bandpass_hz=bandpass_hz)
    key = f"{stim_electrode}_{cfg}"
    repeats = validation.recording.list_arms()[key]
    if held_out is not None:
        validation.recording._validate_trial(held_out, repeats)
    waveform = validation.sham_waveforms[0]
    if waveform is None and validation.noise[0] > 0:
        raw = validation.recording._cached_or_read_arm(key)
        cleaned = validation.uninjected_polynomial(key, raw)
        offsets = _offsets(raw[:, :, [electrode]], validation.pre)
        fallback = validation.fallbacks(cleaned, offsets)[0]
        pool = list(chain.from_iterable(trial for index, trial in enumerate(fallback) if index != held_out))
        waveform = _median_waveform(pool, minimum, amplitude_uv)
    return None if waveform is None else waveform * UV_PER_COUNT


def cross_validate(remover, multiplier, subset, stim_electrodes, listening_electrodes, positions_ms,
                   tolerance, minimum, polarity, amplitude_uv, inject_at_control_crossings, bandpass_hz):
    positions = np.asarray(sorted(set(positions_ms)), dtype=float)
    if not positions.size or not np.isfinite(positions).all() or (positions < 1).any() or (positions > 5).any():
        raise ValueError("positions_ms must contain finite latencies from 1 to 5 ms")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance_ms must be finite and non-negative")
    arms, weak, currents, groups = remover._correction_jobs(subset)
    if stim_electrodes is not None:
        selected = set(stim_electrodes)
        if selected - groups.keys():
            raise ValueError(f"No eligible arms for stimulating electrodes {selected - groups.keys()}")
        groups = {electrode: group for electrode, group in groups.items() if electrode in selected}
    jobs = [(electrode, cfg, key) for electrode, group in groups.items() for cfg, key in group.items()]
    if not jobs:
        raise ValueError("No eligible stimulated arms to validate")
    electrodes = list(range(N_ELECTRODES)) if listening_electrodes is None else list(listening_electrodes)
    validation = _Validation(remover, multiplier, minimum, polarity, amplitude_uv, electrodes,
                             bandpass_hz=bandpass_hz)
    samples = validation.pre + np.rint(positions * validation.fs / 1000).astype(int)
    if np.unique(samples).size != samples.size or samples[-1] + validation.radius >= len(validation.times):
        raise ValueError("Injection positions must map to distinct samples with room for the full waveform")

    def evaluate(job):
        return validation.evaluate(job, arms, weak, currents, positions, samples, tolerance, inject_at_control_crossings)

    with ThreadPoolExecutor(max_workers=remover.n_jobs) as executor:
        rows = pd.DataFrame(chain.from_iterable(executor.map(evaluate, jobs)))
    return _store_summary(validation, rows, positions, tolerance, inject_at_control_crossings)


def _store_summary(validation, rows, positions, tolerance, inject_at_control_crossings):
    remover = validation.remover
    recording = remover.recording
    band = validation.bandpass.bandpass_hz if validation.bandpass is not None else None
    if recording.summary is None:
        recording.calc_summary(bandpass_hz=band)
    summary = recording.summary
    label = remover.mode
    if remover.mode == "eraasr" and not remover.eraasr_trial_rank:
        label = "eraasr_channel_only"
    prefix = f"cv_{label}_{validation.multiplier}x"
    settings = {
        "positions_ms": tuple(positions), "tolerance_ms": tolerance,
        "polarity": validation.polarity, "min_waveforms": validation.minimum,
        "amplitude_uv": validation.amplitude_uv,
        "template_multiplier": validation.template_multiplier,
        "artifact_window_ms": remover.artifact_window_ms, "poly_order": remover.poly_order,
    }
    if inject_at_control_crossings:
        settings["inject_at_control_crossings"] = True
    if remover.mode == "eraasr":
        settings.update(remover._parameters())
    if band is not None:
        low, high = band
        prefix = f"cv_{label}_bp{low:g}-{high:g}Hz_{validation.multiplier}x"
        settings["bandpass_hz"] = band
        settings["template_detection_bandpass_hz"] = band
    configuration = dict(summary.attrs.get("artifact_cross_validation", {}))
    if prefix in configuration and configuration[prefix] != settings:
        summary = summary.drop(columns=[column for column in summary if column.startswith(prefix + "_")])
    configuration[prefix] = settings
    keys = ["stim_electrode", "cfg", "trial", "electrode"]
    lookup = pd.MultiIndex.from_frame(summary[keys])
    indices = lookup.get_indexer(pd.MultiIndex.from_frame(rows[keys]))
    if (indices < 0).any():
        raise ValueError("Recording summary is missing benchmark trial rows")
    index = summary.index[indices]
    updates = rows.drop(columns=keys).add_prefix(f"{prefix}_").set_axis(index)
    new_columns = updates.columns.difference(summary.columns, sort=False)
    for column in updates.columns.intersection(summary.columns, sort=False):
        summary.loc[index, column] = updates[column]
    if len(new_columns):
        attrs = summary.attrs.copy()
        summary = pd.concat([summary, updates[new_columns].reindex(summary.index)], axis=1)
        summary.attrs = attrs
    summary.attrs["artifact_cross_validation"] = configuration
    recording.summary = summary
    return prefix, rows
