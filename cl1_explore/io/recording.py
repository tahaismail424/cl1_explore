"""Read one block from the CL1 stimulation export."""

from __future__ import annotations

import bz2
import gzip
import json
import lzma
import pickle
import re
from copy import copy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from ..artifact_removal import normalize_mode
from ..filters import SPIKE_BAND_HZ, SpikeBandpass

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "fdata"
UV_PER_COUNT = 0.195
N_ELECTRODES = 64
RAW_DTYPE = np.dtype("<i2")
MAD_NORMAL_SCALE = 0.6745
EVENT_THRESHOLD_SIGMAS = 4
EVENT_SEPARATION_MS = 0.5
WAVEFORM_HALF_WIDTH_MS = 1.0
EARLY_WINDOW_MS = (1.0, 5.0)
SNAPSHOT_OPENERS = {"gzip": gzip.open, "bz2": bz2.open, "xz": lzma.open, "none": open}


class CL1Recording:
    """A single recording block, with voltage loaded one arm at a time.

    data_root is the directory containing index.json and its recording folders.
    """

    def __init__(self, recording_id: str, data_root: str | Path = DEFAULT_DATA_ROOT):
        self.recording_id = recording_id
        self.data_root = Path(data_root)
        self._cache: dict[str, np.ndarray] = {}
        self.summary: pd.DataFrame | None = None
        self.sorting_results: dict[int | str, dict[int, pd.DataFrame]] = {}
        self.corrected_arms: dict[str, dict[str, np.ndarray]] = {}
        self.corrected_sorting_results: dict[str, dict[int | str, dict[int, pd.DataFrame]]] = {}
        self.artifact_parameters: dict[str, dict] = {}
        self._index = json.loads(
            (self.data_root / "index.json").read_text(encoding="utf-8")
        )
        for entry in self._index["recordings"]:
            if entry["id"] == recording_id:
                self._recording = entry
                break
        else:
            raise KeyError(recording_id)

    def index(self):
        """Return the export's full index."""
        return self._index

    def recording(self):
        """Return the index entry for this recording."""
        return self._recording

    def save(
        self,
        path: str | Path,
        *,
        compression: Literal["gzip", "bz2", "xz", "none"] = "gzip",
        include_cache: bool = False,
    ) -> Path:
        """Save metadata, results, and corrected arrays, optionally including cached raw arrays."""
        if compression not in SNAPSHOT_OPENERS:
            raise ValueError("compression must be 'gzip', 'bz2', 'xz', or 'none'")
        path = Path(path)
        snapshot = copy(self)
        snapshot.data_root = self.data_root.resolve()
        if not include_cache:
            snapshot._cache = {}
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with SNAPSHOT_OPENERS[compression](temporary_path, "wb") as stream:
                pickle.dump(snapshot, stream, protocol=5)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path, *, data_root: str | Path | None = None) -> CL1Recording:
        """Load a trusted snapshot and optionally point it at a relocated copy of the export."""
        path = Path(path)
        with path.open("rb") as stream:
            header = stream.read(6)
        magic = {b"\x1f\x8b": "gzip", b"BZh": "bz2", b"\xfd7zXZ\x00": "xz"}
        compression = next((name for prefix, name in magic.items() if header.startswith(prefix)), "none")
        with SNAPSHOT_OPENERS[compression](path, "rb") as stream:
            recording = pickle.load(stream)
        if not isinstance(recording, cls):
            raise TypeError(f"Expected a {cls.__name__} snapshot")
        recording.__dict__.setdefault("corrected_arms", {})
        recording.__dict__.setdefault("corrected_sorting_results", {})
        recording.__dict__.setdefault("artifact_parameters", {})
        if data_root is not None:
            recording.data_root = Path(data_root)
        return recording

    def list_arms(self) -> dict[str, int]:
        """Return arm keys and their stored repeat counts."""
        return {key: arm["n"] for key, arm in self.recording()["arms"].items()}

    def find_config(self, current_ua: float, phase_order: str | None = None) -> int:
        """Find a recording-local configuration by current and optional phase order.

        An omitted phase order matches any setting at that current. An explicit
        phase order only matches settings that document it.
        """
        if phase_order is not None:
            phase_order = phase_order.strip().lower()
            if phase_order not in {"negative-first", "positive-first"}:
                raise ValueError("phase_order must be 'negative-first' or 'positive-first'")

        matches = []
        for cfg, label in enumerate(self.recording()["cfg"]):
            current = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:u|µ|μ)a\b", label, re.IGNORECASE)
            if current is None or float(current.group(1)) != current_ua:
                continue
            if phase_order is None or label.strip().lower().startswith(phase_order + " "):
                matches.append(cfg)

        query = f"{current_ua} µA in {self.recording_id}"
        if phase_order is not None:
            query += f" ({phase_order})"
        if not matches:
            raise ValueError(f"No configuration matches {query}")
        if len(matches) > 1:
            raise ValueError(f"Multiple configurations match {query}. Specify phase_order.")
        return matches[0]

    def load_arm(
        self,
        electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        microvolts: bool = True,
        *,
        from_cache: bool = True,
        artifact_removal: str | None = None,
    ) -> np.ndarray:
        """Load raw voltage or a previously corrected arm. Sham uses raw voltage."""
        if not sham and electrode is None:
            raise ValueError("Specify the stimulating electrode or set sham=True.")
        key = "sham" if sham else f"{electrode:d}_{cfg:d}"
        mode = normalize_mode(artifact_removal)
        if mode and not sham:
            corrected = self._arm_for_mode(key, mode).copy()
            return corrected * UV_PER_COUNT if microvolts else corrected
        raw = self._cache_arm(key) if from_cache else self._read_arm(key)
        return raw.astype(np.float32) * UV_PER_COUNT if microvolts else raw.copy()

    def cache_data(self) -> None:
        """Load all remaining arms, including sham, into memory as raw counts."""
        for key in self.recording()["arms"]:
            self._cache_arm(key)

    def _cache_arm(self, key: str) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = self._read_arm(key)
        return self._cache[key]

    def _cached_or_read_arm(self, key: str) -> np.ndarray:
        """Read raw counts without retaining an additional arm in memory."""
        return self._cache[key] if key in self._cache else self._read_arm(key)

    def _arm_for_mode(self, key: str, mode: str | None) -> np.ndarray:
        if mode is None or key == "sham":
            return self._cached_or_read_arm(key)
        try:
            return self.corrected_arms[mode][key]
        except KeyError as exc:
            raise ValueError(f"No {mode} correction for arm {key}. Run ArtifactRemover with mode={mode!r} first.") from exc

    def _store_corrected_arms(self, mode: str, arms: dict[str, np.ndarray], parameters: dict, *, reset: bool) -> None:
        changed_cfgs = {int(key.split("_")[1]) for key in arms}
        results = self.corrected_sorting_results.get(mode, {})
        for condition, channels in list(results.items()):
            events = next(iter(channels.values()), None)
            fitted_conditions = (condition,) if events is None else events.attrs.get("sorting_conditions", (condition,))
            if reset or changed_cfgs.intersection(fitted_conditions):
                if condition == "sham" and self.sorting_results.get("sham") is channels:
                    self.sorting_results.pop("sham")
                results.pop(condition)
        if reset:
            self.corrected_arms.pop(mode, None)
            self.corrected_sorting_results.pop(mode, None)
        self.artifact_parameters[mode] = parameters
        self.corrected_arms.setdefault(mode, {}).update(arms)
        if self.summary is not None:
            prefix = f"threshold_event_times_ms_corrected_{mode}_"
            self.summary = self.summary.drop(columns=[c for c in self.summary if c.startswith(prefix)])

    def _load_baseline(self, channels: slice = slice(None)) -> np.ndarray:
        pre = self.recording()["pre"]
        arms = self.list_arms()
        n_channels = len(range(N_ELECTRODES)[channels])
        baseline = np.empty((sum(arms.values()), pre, n_channels), dtype=np.float32)
        start = 0
        for key, repeats in arms.items():
            stop = start + repeats
            baseline[start:stop] = self._cached_or_read_arm(key)[:, :pre, channels]
            start = stop
        return baseline

    def _spike_band_noise(
        self, bandpass: SpikeBandpass, channels: slice | np.ndarray = slice(None),
    ) -> np.ndarray:
        pre = self.recording()["pre"]
        if self.list_arms().get("sham"):
            sham = self._cached_or_read_arm("sham")[:, :, channels]
            baseline = bandpass.apply(sham, axis=1)[:, :pre].copy()
        else:
            baseline = bandpass.apply(self._load_baseline(channels), axis=1)
        return _baseline_statistics(baseline)[1]

    def calc_summary(self, *, bandpass_hz: tuple[float, float] | None = SPIKE_BAND_HZ) -> None:
        """Summarize raw clips and list candidate peak times in the inclusive 1–5 ms window.

        The spike-band threshold uses filtered sham baseline noise when available.
        Mean and extrema describe the original voltage.
        Event counts are missing when the baseline noise is zero or unavailable.
        """
        entry = self.recording()
        bandpass = SpikeBandpass(entry["fs"], bandpass_hz) if bandpass_hz is not None else None
        self.cache_data()
        arms = entry["arms"]
        min_gap = int(EVENT_SEPARATION_MS * entry["fs"] / 1000)
        times_ms = self.time_ms()
        if bandpass is None:
            offsets, noise = _baseline_statistics(self._load_baseline())
        else:
            noise = self._spike_band_noise(bandpass)

        frames = []
        start = 0
        for key in arms:
            sham = key == "sham"
            stim_electrode, cfg = (None, None) if sham else map(int, key.split("_"))
            trials = self._cache[key]
            means = trials.mean(axis=1) * UV_PER_COUNT
            repeats, electrodes = means.shape
            stop = start + repeats
            if bandpass is None:
                event_times = _threshold_event_times(trials, offsets[start:stop], noise, times_ms, min_gap)
            else:
                filtered = bandpass.apply(trials, axis=1)
                event_times = _threshold_event_times(filtered, np.zeros_like(means), noise, times_ms, min_gap)
            event_counts = pd.array([len(times) for times in event_times], dtype="Int64")
            event_counts[np.tile(~(noise > 0), repeats)] = pd.NA
            start = stop
            frames.append(pd.DataFrame({
                "sham": sham,
                "stim_electrode": pd.array([stim_electrode] * means.size, dtype="Int64"),
                "electrode": np.tile(np.arange(electrodes), repeats),
                "cfg": pd.array([cfg] * means.size, dtype="Int64"),
                "trial": np.repeat(np.arange(repeats), electrodes),
                "mean": means.ravel(),
                "min_uv": trials.min(axis=1).ravel() * UV_PER_COUNT,
                "max_uv": trials.max(axis=1).ravel() * UV_PER_COUNT,
                "baseline_noise_uv": np.tile(noise * UV_PER_COUNT, repeats),
                "num_threshold_events": event_counts,
                "threshold_event_times_ms": event_times,
            }))
        self.summary = pd.concat(frames, ignore_index=True)
        self.summary.attrs["bandpass_hz"] = None if bandpass is None else bandpass.bandpass_hz

    def plot_trial(
        self,
        trial: int,
        listening_electrode: int,
        *,
        stim_electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        full_scale: bool = False,
        artifact_removal: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot one zero-based trial in µV with both event thresholds and return its axes.

        Trial numbers are local to the selected stimulation arm or sham. The
        trace uses raw voltage by default and the thresholds are relative to its pre-pulse
        median. Channels with zero or unavailable baseline noise have no lines.
        Stimulated trials use robust y-limits outside 0–5 ms unless full_scale is True.
        """
        from matplotlib import pyplot as plt

        mode = None if sham else normalize_mode(artifact_removal)
        trace = self._trial_counts(trial, listening_electrode, stim_electrode, cfg, sham, mode)
        trace = trace.astype(float) * UV_PER_COUNT
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3), layout="constrained")
        ax.plot(self.time_ms(), trace, linewidth=0.9)
        self._format_trial_plot(
            ax, trace[None, :], listening_electrode, sham, full_scale, show_threshold=True,
        )
        condition = "sham" if sham else f"stim {stim_electrode}, cfg {cfg}"
        if mode:
            condition += f" · {mode}"
        ax.set_title(f"{self.recording_id} · {condition} · trial {trial} · listen {listening_electrode}")
        ax.legend()
        return ax

    def plot_trials(
        self,
        listening_electrode: int,
        *,
        trials: list[int] | np.ndarray | None = None,
        stim_electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        full_scale: bool = False,
        artifact_removal: str | None = None,
        show_threshold: bool = False,
        ax: Axes | None = None,
    ) -> Axes:
        """Overlay selected repeats and their sample-wise mean voltage in µV.

        Use trials=None for all repeats in the arm. Blanked samples appear as
        gaps and contribute to the mean only where a repeat has valid voltage.
        """
        from matplotlib import pyplot as plt
        from matplotlib.collections import LineCollection

        mode = None if sham else normalize_mode(artifact_removal)
        counts = self._channel_counts(listening_electrode, stim_electrode, cfg, sham, mode)
        if trials is not None:
            indices = np.asarray(trials)
            if indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu":
                raise ValueError("trials must be a non-empty sequence of repeat indices")
            if np.unique(indices).size != indices.size:
                raise ValueError("trials must contain unique repeat indices")
            self._validate_trial(int(indices.min()), len(counts))
            self._validate_trial(int(indices.max()), len(counts))
            counts = counts[indices]
        if not len(counts):
            raise ValueError("The selected arm has no repeats")

        voltage = counts.astype(float) * UV_PER_COUNT
        times_ms = self.time_ms()
        finite = np.isfinite(voltage)
        n_valid = finite.sum(axis=0)
        mean = np.divide(
            voltage.sum(axis=0, where=finite), n_valid,
            out=np.full(len(times_ms), np.nan), where=n_valid > 0,
        )
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3), layout="constrained")
        segments = np.stack((np.broadcast_to(times_ms, voltage.shape), voltage), axis=-1)
        ax.add_collection(LineCollection(segments, colors="tab:blue", alpha=0.18, linewidths=0.6))
        ax.plot(times_ms, mean, color="tab:blue", linewidth=1.7, label="Mean")
        ax.autoscale_view()
        self._format_trial_plot(ax, voltage, listening_electrode, sham, full_scale, show_threshold)
        condition = "sham" if sham else f"stim {stim_electrode}, cfg {cfg}"
        if mode:
            condition += f" · {mode}"
        ax.set_title(f"{self.recording_id} · {condition} · listen {listening_electrode} · n={len(voltage)}")
        return ax

    def _format_trial_plot(self, ax, traces, listening_electrode, sham, full_scale, show_threshold):
        times_ms = self.time_ms()
        alignment = "Sham alignment" if sham else "Pulse"
        ax.axvline(0, color="0.45", linestyle=":", label=alignment)
        threshold_levels = []
        pre = self.recording()["pre"]
        if show_threshold and pre:
            if self.summary is None or self.summary.attrs.get("bandpass_hz") is not None:
                channel = slice(listening_electrode, listening_electrode + 1)
                _, noise = _baseline_statistics(self._load_baseline(channel))
                noise_uv = noise[0] * UV_PER_COUNT
            else:
                channel_rows = self.summary["electrode"].eq(listening_electrode)
                noise_uv = self.summary.loc[channel_rows, "baseline_noise_uv"].iloc[0]
            threshold_uv = EVENT_THRESHOLD_SIGMAS * noise_uv
        else:
            threshold_uv = 0
        if threshold_uv > 0:
            baseline_uv = np.median(traces[:, :pre], axis=1).mean()
            threshold_levels = [baseline_uv - threshold_uv, baseline_uv + threshold_uv]
            ax.axhline(
                threshold_levels[1], color="tab:orange", linestyle="--",
                label=f"±{EVENT_THRESHOLD_SIGMAS}× baseline noise",
            )
            ax.axhline(threshold_levels[0], color="tab:orange", linestyle="--")
        if not sham and not full_scale and ax.get_autoscaley_on():
            samples = traces[:, (times_ms < 0) | (times_ms > EARLY_WINDOW_MS[1])]
            samples = samples[np.isfinite(samples)]
            if samples.size:
                low, high = np.percentile(samples, [1, 99])
                low = min([low, *threshold_levels])
                high = max([high, *threshold_levels])
                padding = max(0.1 * (high - low), 1.0)
                ax.set_ylim(low - padding, high + padding)
        ax.set(xlabel=f"Time from {alignment.lower()} (ms)", ylabel="Voltage (µV)")

    def plot_spikes(
        self,
        trial: int | None,
        listening_electrode: int,
        *,
        stim_electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        threshold_multiplier: float = EVENT_THRESHOLD_SIGMAS,
        polarity: str = "both",
        event_window_ms: tuple[float, float] | None = None,
        artifact_removal: str | None = None,
        bandpass_hz: tuple[float, float] | None = SPIKE_BAND_HZ,
        ax: Axes | None = None,
    ) -> Axes:
        """Overlay ±1 ms of baseline-centered voltage around candidate peak times.

        Pass trial=None to overlay all repeats of the selected arm or sham.
        Select 'both', 'below', or 'above' in the requested spike band.
        Pass bandpass_hz=None to use voltage relative to the pre-pulse median.
        The optional inclusive window uses time relative to pulse or sham alignment.
        New detector settings add a timestamp column populated for each plotted row.
        """
        from matplotlib import pyplot as plt
        from matplotlib.collections import LineCollection

        multiplier = float(threshold_multiplier)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("threshold_multiplier must be finite and positive")
        if polarity not in {"both", "below", "above"}:
            raise ValueError("polarity must be 'both', 'below', or 'above'")
        window_label = "full_clip"
        if event_window_ms is not None:
            lower, upper = map(float, event_window_ms)
            if not (np.isfinite(lower) and np.isfinite(upper) and lower <= upper):
                raise ValueError("event_window_ms must contain finite, ordered bounds")
            event_window_ms = (lower, upper)
            window_label = f"{lower!r}_to_{upper!r}ms"

        mode = None if sham else normalize_mode(artifact_removal)
        entry = self.recording()
        bandpass = SpikeBandpass(entry["fs"], bandpass_hz) if bandpass_hz is not None else None
        band = None if bandpass is None else bandpass.bandpass_hz
        counts = self._channel_counts(listening_electrode, stim_electrode, cfg, sham, mode)
        if trial is not None:
            self._validate_trial(trial, len(counts))
        if self.summary is None:
            self.calc_summary(bandpass_hz=band)
        summary = self.summary
        matches = summary["sham"].eq(sham) & summary["electrode"].eq(listening_electrode)
        if not sham:
            matches &= summary["stim_electrode"].eq(stim_electrode) & summary["cfg"].eq(cfg)
        if trial is not None:
            matches &= summary["trial"].eq(trial)
        selected = summary.loc[matches, ["trial", "baseline_noise_uv"]]
        counts = counts[selected["trial"].to_numpy()]

        times_ms = self.time_ms()
        pre = entry["pre"]
        same_band = summary.attrs.get("bandpass_hz") == band
        if same_band:
            noise_uv = float(selected["baseline_noise_uv"].iloc[0])
        else:
            channel = slice(listening_electrode, listening_electrode + 1)
            if bandpass is None:
                _, noise = _baseline_statistics(self._load_baseline(channel))
            else:
                noise = self._spike_band_noise(bandpass, channel)
            noise_uv = float(noise[0]) * UV_PER_COUNT
        if bandpass is not None:
            counts = bandpass.apply(counts)
        offsets = np.median(counts[:, :pre], axis=1) if pre and bandpass is None else np.zeros(len(counts))
        column = "threshold_event_times_ms"
        settings = (multiplier, polarity, event_window_ms)
        if mode or not same_band or settings != (EVENT_THRESHOLD_SIGMAS, "both", EARLY_WINDOW_MS):
            if mode:
                column += f"_corrected_{mode}"
            column += f"_{multiplier!r}x_{polarity}_{window_label}"
            if band is not None:
                column += f"_bp{band[0]!r}-{band[1]!r}Hz"
            if column not in summary:
                summary[column] = pd.Series(pd.NA, index=summary.index, dtype=object)
            missing = summary.loc[selected.index, column].isna().to_numpy()
            if missing.any():
                # Baseline noise is constant across trials for a given listening channel.
                detected = _threshold_event_times(
                    counts[missing, :, None],
                    offsets[missing, None],
                    np.array([noise_uv / UV_PER_COUNT]),
                    times_ms,
                    int(EVENT_SEPARATION_MS * entry["fs"] / 1000),
                    multiplier=multiplier,
                    polarity=polarity,
                    window=event_window_ms,
                )
                rows = selected.index[missing]
                summary.loc[rows, column] = pd.Series(detected, index=rows, dtype=object)

        event_times = summary.loc[selected.index, column]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        radius = max(1, round(WAVEFORM_HALF_WIDTH_MS * entry["fs"] / 1000))
        voltage = (counts - offsets[:, None]) * UV_PER_COUNT
        waveforms = []
        for trace, peak_times in zip(voltage, event_times):
            for peak in np.searchsorted(times_ms, peak_times):
                samples = slice(max(0, peak - radius), peak + radius + 1)
                waveforms.append(np.column_stack((times_ms[samples] - times_ms[peak], trace[samples])))
        if trial is None and waveforms:
            ax.add_collection(LineCollection(waveforms, colors="tab:blue", alpha=0.25, linewidths=0.8))
            ax.autoscale_view(scalex=False)
        elif trial is not None:
            for waveform in waveforms:
                ax.plot(*waveform.T, color="tab:blue", alpha=0.4, linewidth=0.9)
        if not waveforms:
            message = "No threshold events" if noise_uv > 0 else "No usable baseline noise"
            ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
        repeat_label = f"{len(counts)} trials" if trial is None else f"trial {trial}"
        if mode:
            repeat_label += f" · {mode}"
        ax.set(
            xlim=(-WAVEFORM_HALF_WIDTH_MS, WAVEFORM_HALF_WIDTH_MS),
            xlabel="Time from peak (ms)", ylabel="Voltage from baseline (µV)",
            title=f"{self.recording_id} · {repeat_label} · listen {listening_electrode} · {len(waveforms)} events",
        )
        return ax

    def plot_sorted_spikes(
        self,
        listening_electrode: int | None = None,
        *,
        trial: int | None = None,
        stim_electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        ncols: int = 6,
        artifact_removal: str | None = None,
    ) -> Figure:
        """Overlay assigned waveforms and their mean in one panel per Wave_clus unit.

        With no listening electrode or trial specified, plot every unit across
        all repeats of the selected cfg or sham. Specify the stimulating electrode
        for a single stimulated trial because repeat numbers are arm-local.
        With sham and an artifact mode, use that mode's pooled sham labels if present.
        """
        from matplotlib import pyplot as plt
        from matplotlib.collections import LineCollection

        if ncols < 1:
            raise ValueError("ncols must be positive")
        if sham and stim_electrode is not None:
            raise ValueError("Omit stim_electrode for sham")
        if not sham and trial is not None and stim_electrode is None:
            raise ValueError("Specify stim_electrode when plotting a single stimulated trial")
        condition = "sham" if sham else cfg
        mode = normalize_mode(artifact_removal)
        if sham and "sham" not in self.corrected_sorting_results.get(mode, {}):
            mode = None
        results = self.sorting_results if mode is None else self.corrected_sorting_results.get(mode, {})
        if mode and not sham:
            keys = [key for key in self.list_arms() if key.endswith(f"_{cfg}")]
            if stim_electrode is not None:
                keys = [f"{stim_electrode}_{cfg}"]
            for key in keys:
                self._arm_for_mode(key, mode)
        if condition not in results:
            raise ValueError(f"No sorting results for {condition!r}. Run Sorter.sort() with artifact_removal={mode!r} first.")
        channels = results[condition]
        if listening_electrode is not None:
            if listening_electrode not in channels:
                raise IndexError(f"No sorting results for listening electrode {listening_electrode}")
            channels = {listening_electrode: channels[listening_electrode]}
        if trial is not None or stim_electrode is not None:
            key = "sham" if sham else f"{stim_electrode}_{cfg}"
            repeats = self.list_arms()[key]
            if trial is not None:
                self._validate_trial(trial, repeats)

        panels = []
        for electrode, events in sorted(channels.items()):
            selected = events["unit_id"].gt(0)
            if stim_electrode is not None:
                selected &= events["stim_electrode"].eq(stim_electrode)
            if trial is not None:
                selected &= events["trial"].eq(trial)
            for unit_id, members in events.loc[selected].groupby("unit_id", sort=True):
                panels.append((electrode, unit_id, members))

        columns = min(ncols, max(1, len(panels)))
        rows = max(1, (len(panels) + columns - 1) // columns)
        fig, axes = plt.subplots(
            rows, columns, squeeze=False, sharex=True,
            figsize=(2.6 * columns, 1.9 * rows + 0.7), layout="constrained",
        )
        scope = "sham" if sham else f"cfg {cfg}"
        if stim_electrode is not None:
            scope += f" · stim {stim_electrode}"
        if mode:
            scope += f" · {mode}"
        fig.suptitle(f"{self.recording_id} · {scope} · {'all trials' if trial is None else f'trial {trial}'}")
        if not panels:
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No assigned waveforms", ha="center", va="center")
            return fig

        fs = self.recording()["fs"]
        pre = self.recording()["pre"]
        bandpass_hz = next(iter(channels.values())).attrs.get("bandpass_hz")
        bandpass = SpikeBandpass(fs, bandpass_hz) if bandpass_hz is not None else None
        radius = max(1, round(WAVEFORM_HALF_WIDTH_MS * fs / 1000))
        relative_samples = np.arange(-radius, radius + 1)
        relative_ms = relative_samples * (1000 / fs)
        arms = {}
        for ax, (electrode, unit_id, members) in zip(axes.flat, panels):
            chunks = []
            for stimulating_channel, events in members.groupby("stim_electrode", dropna=False):
                key = "sham" if sham else f"{stimulating_channel}_{cfg}"
                if key not in arms:
                    arms[key] = self._arm_for_mode(key, mode)
                arm = arms[key]
                repeats = events["trial"].to_numpy()
                peaks = events["sample"].to_numpy()
                samples = peaks[:, None] + relative_samples
                if bandpass is None:
                    offsets = np.median(arm[repeats, :pre, electrode], axis=1) if pre else np.zeros(len(repeats))
                    waveforms = arm[repeats[:, None], samples, electrode] - offsets[:, None]
                else:
                    selected, inverse = np.unique(repeats, return_inverse=True)
                    filtered = bandpass.apply(arm[selected, :, electrode])
                    waveforms = filtered[inverse[:, None], samples]
                chunks.append(waveforms * UV_PER_COUNT)

            voltage = np.concatenate(chunks)
            segments = np.stack((np.broadcast_to(relative_ms, voltage.shape), voltage), axis=-1)
            ax.add_collection(LineCollection(segments, colors="tab:blue", alpha=0.16, linewidths=0.7))
            ax.plot(relative_ms, voltage.mean(axis=0), color="tab:blue", linewidth=1.6)
            ax.autoscale_view(scalex=False)
            ax.set_xlim(relative_ms[0], relative_ms[-1])
            ax.set_title(f"Ch {electrode} · Unit {unit_id} · n={len(voltage)}", fontsize=9)

        for ax in list(axes.flat)[len(panels):]:
            fig.delaxes(ax)
        fig.supxlabel("Time from peak (ms)")
        fig.supylabel("Voltage from baseline (µV)")
        return fig

    def _trial_counts(
        self, trial: int, listening_electrode: int, stim_electrode: int | None, cfg: int, sham: bool,
        artifact_removal: str | None = None,
    ) -> np.ndarray:
        counts = self._channel_counts(listening_electrode, stim_electrode, cfg, sham, artifact_removal)
        self._validate_trial(trial, len(counts))
        return counts[trial]

    def _channel_counts(
        self, listening_electrode: int, stim_electrode: int | None, cfg: int, sham: bool,
        artifact_removal: str | None = None,
    ) -> np.ndarray:
        if not 0 <= listening_electrode < N_ELECTRODES:
            raise IndexError(f"listening_electrode must be between 0 and {N_ELECTRODES - 1}")
        if not sham and stim_electrode is None:
            raise ValueError("Specify the stimulating electrode or set sham=True.")
        mode = None if sham else normalize_mode(artifact_removal)
        key = "sham" if sham else f"{stim_electrode:d}_{cfg:d}"
        arm = self._cache_arm(key) if mode is None else self._arm_for_mode(key, mode)
        return arm[:, :, listening_electrode]

    @staticmethod
    def _validate_trial(trial: int, repeats: int) -> None:
        if not 0 <= trial < repeats:
            raise IndexError(f"trial must be between 0 and {repeats - 1} for this arm")

    def _read_arm(self, key: str) -> np.ndarray:
        entry = self.recording()
        arm = entry["arms"][key]
        raw = np.fromfile(self.data_root / arm["file"], dtype=RAW_DTYPE)
        return raw.reshape(arm["n"], entry["T"], N_ELECTRODES)

    def time_ms(self) -> np.ndarray:
        """Return sample times relative to the pulse or sham alignment point."""
        entry = self.recording()
        return (np.arange(entry["T"]) - entry["pre"]) / entry["fs"] * 1000

    def verify(self) -> bool:
        """Check that this recording's files exist and have the expected size."""
        entry = self.recording()
        problems = 0
        for arm in entry["arms"].values():
            path = self.data_root / arm["file"]
            expected = arm["n"] * entry["T"] * N_ELECTRODES * RAW_DTYPE.itemsize
            try:
                actual = path.stat().st_size
            except FileNotFoundError:
                print("MISSING", path)
                problems += 1
                continue
            if actual != expected or not path.is_file():
                print("WRONG SIZE OR TYPE", path, "expected", expected, "bytes")
                problems += 1
        print(f"{len(entry['arms'])} files checked, {problems} problems")
        return problems == 0


def _baseline_statistics(baseline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-trial medians and per-channel noise in counts, using baseline as scratch."""
    repeats, pre, electrodes = baseline.shape
    if not pre or not repeats:
        return np.full((repeats, electrodes), np.nan), np.full(electrodes, np.nan)

    offsets = np.median(baseline, axis=1)
    baseline -= offsets[:, None, :]
    np.abs(baseline, out=baseline)
    noise = np.median(
        baseline.reshape(-1, electrodes), axis=0, overwrite_input=True
    ) / MAD_NORMAL_SCALE
    return offsets, noise


def _threshold_event_times(
    trials: np.ndarray,
    offsets: np.ndarray,
    noise: np.ndarray,
    times_ms: np.ndarray,
    min_gap: int,
    *,
    multiplier: float = EVENT_THRESHOLD_SIGMAS,
    polarity: str = "both",
    window: tuple[float, float] | None = EARLY_WINDOW_MS,
) -> list[tuple[float, ...]]:
    """Find peaks before applying the time window so it cannot split an excursion."""
    repeats, _, electrodes = trials.shape
    event_times = [()] * (repeats * electrodes)
    in_window = np.ones(times_ms.size, dtype=bool)
    if window is not None:
        lower, upper = window
        in_window = (times_ms >= lower) & (times_ms <= upper)
    centered = trials - offsets[:, None, :]
    if polarity == "both":
        signal = np.abs(centered, out=centered)
    elif polarity == "below":
        signal = -centered
    else:
        signal = centered
    crossed = (signal > multiplier * noise) & (noise > 0)
    for repeat, electrode in np.argwhere(crossed[:, in_window, :].any(axis=1)):
        trace = signal[repeat, :, electrode]
        edges = np.flatnonzero(np.diff(crossed[repeat, :, electrode], prepend=False, append=False))
        peaks = [start + trace[start:stop].argmax() for start, stop in edges.reshape(-1, 2)]
        blocked = np.zeros(trace.size, dtype=bool)
        retained = []
        for peak in sorted(peaks, key=lambda index: trace[index], reverse=True):
            if not blocked[peak]:
                blocked[max(0, peak - min_gap):peak + min_gap + 1] = True
                retained.append(peak)
        event_times[repeat * electrodes + electrode] = tuple(
            float(times_ms[peak]) for peak in sorted(retained) if in_window[peak]
        )
    return event_times
