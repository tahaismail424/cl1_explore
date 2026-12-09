"""Fit and store artifact-corrected copies of stimulated arms."""

import re
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from ..filters import SPIKE_BAND_HZ

from .eraasr import clean_arm as clean_eraasr_arm

if TYPE_CHECKING:
    import pandas as pd

    from ..io.recording import CL1Recording


def normalize_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    name = re.sub(r"[\s-]+", "_", mode.strip().lower())
    name = {"median_subtraction": "median", "spikelab_polynomial": "polynomial", "spikelab": "polynomial"}.get(name, name)
    if name == "none":
        return None
    if name not in {"median", "weak_pulse", "four_pulse", "polynomial", "eraasr"}:
        raise ValueError("Choose artifact removal 'median', 'weak_pulse', 'four_pulse', 'polynomial', or 'eraasr'")
    return name


class ArtifactRemover:
    """Correct stimulated arms and store float32 traces in ADC-count units."""

    def __init__(
        self, recording: "CL1Recording", *, mode: str = "median", n_jobs: int = 1,
        artifact_window_ms: float = 10.0, poly_order: int = 3,
        eraasr_channel_rank: int = 4, eraasr_trial_rank: int = 2,
        eraasr_window_ms: tuple[float, float] = (0.0, 60.0),
        eraasr_channel_exclusions: dict[int, tuple[int, ...]] | None = None,
    ):
        if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs < 1:
            raise ValueError("n_jobs must be a positive integer")
        self.mode = normalize_mode(mode)
        if self.mode is None:
            raise ValueError("ArtifactRemover requires an artifact removal mode")
        if not np.isfinite(artifact_window_ms) or artifact_window_ms <= 0:
            raise ValueError("artifact_window_ms must be finite and positive")
        if isinstance(poly_order, bool) or not isinstance(poly_order, Integral) or poly_order < 0:
            raise ValueError("poly_order must be a non-negative integer")
        self.recording = recording
        self.n_jobs = n_jobs
        self.artifact_window_ms = artifact_window_ms
        self.poly_order = poly_order
        for name, rank, minimum in (("eraasr_channel_rank", eraasr_channel_rank, 1),
                                    ("eraasr_trial_rank", eraasr_trial_rank, 0)):
            if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < minimum:
                raise ValueError(f"{name} must be an integer ≥ {minimum}")
        start, stop = map(float, eraasr_window_ms)
        if not (np.isfinite(start) and np.isfinite(stop) and 0 <= start < stop):
            raise ValueError("eraasr_window_ms must be finite, increasing, and post-pulse")
        exclusions = {key: tuple(values) for key, values in (eraasr_channel_exclusions or {}).items()}
        from ..io.recording import N_ELECTRODES

        for target, neighbors in exclusions.items():
            if any(isinstance(ch, bool) or not isinstance(ch, Integral) or not 0 <= ch < N_ELECTRODES
                   for ch in (target, *neighbors)):
                raise ValueError(f"ERAASR channel exclusions must contain channel IDs from 0 to {N_ELECTRODES - 1}")
        self.eraasr_channel_rank = int(eraasr_channel_rank)
        self.eraasr_trial_rank = int(eraasr_trial_rank)
        self.eraasr_window_ms = (start, stop)
        self.eraasr_channel_exclusions = {int(key): tuple(sorted(set(values))) for key, values in exclusions.items()}

    def apply(self, subset=None, *, overwrite: bool = False) -> "CL1Recording":
        """Correct eligible stimulated arms and reuse saved arms with matching settings."""
        arms, weak, currents, jobs = self._correction_jobs(subset)
        parameters = self._parameters()
        reset = self.recording.artifact_parameters.get(self.mode, parameters) != parameters
        cached = {} if reset else self.recording.corrected_arms.get(self.mode, {})
        pending = [
            (electrode, {cfg: key for cfg, key in group.items() if overwrite or key not in cached})
            for electrode, group in jobs.items()
        ]
        pending = [(electrode, group) for electrode, group in pending if group]
        if not pending:
            return self.recording
        usable = self._eraasr_usable_channels() if self.mode == "eraasr" else None
        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            def correct(job):
                electrode, group = job
                return self._correct_electrode(electrode, group, arms, weak, currents, usable)

            corrected = {}
            for result in executor.map(correct, pending):
                corrected.update(result)
        if corrected:
            self.recording._store_corrected_arms(self.mode, corrected, parameters, reset=reset)
        return self.recording

    def _parameters(self):
        if self.mode == "polynomial":
            return {"artifact_window_ms": self.artifact_window_ms, "poly_order": self.poly_order}
        if self.mode == "eraasr":
            return {
                "eraasr_channel_rank": self.eraasr_channel_rank, "eraasr_trial_rank": self.eraasr_trial_rank,
                "eraasr_window_ms": self.eraasr_window_ms,
                "eraasr_channel_exclusions": self.eraasr_channel_exclusions.copy(),
            }
        return {}

    def _eraasr_usable_channels(self):
        if self.recording.list_arms().get("sham"):
            sham = self.recording._cached_or_read_arm("sham")
            return sham.max(axis=(0, 1)) != sham.min(axis=(0, 1))
        from ..io.recording import N_ELECTRODES

        return np.ones(N_ELECTRODES, dtype=bool)

    def _eraasr(self, raw, electrode, key, usable, *, targets=None, keep_projections=False):
        entry = self.recording.recording()
        return clean_eraasr_arm(
            raw, pre=entry["pre"], fs=entry["fs"], stim_electrode=electrode,
            channel_rank=self.eraasr_channel_rank, trial_rank=self.eraasr_trial_rank,
            window_ms=self.eraasr_window_ms, exclusions=self.eraasr_channel_exclusions,
            usable_channels=usable, targets=targets, keep_projections=keep_projections, arm_key=key,
        )

    def _correction_jobs(self, subset):
        entry = self.recording.recording()
        arms = {tuple(map(int, key.split("_"))): key for key in entry["arms"] if key != "sham"}
        requested = None if subset is None else set(subset)
        if requested is not None:
            requested.discard("sham")
            unknown = requested - {cfg for _, cfg in arms}
            if unknown:
                raise ValueError(f"Unknown stimulated configurations: {unknown}")
        if not arms or requested == set():
            return arms, {}, {}, {}

        weak = {int(cfg): pair for cfg, pair in entry.get("weak", {}).items()}
        currents = self._signed_currents(entry.get("cfg", [])) if self.mode == "four_pulse" else {}
        jobs = {}
        for (electrode, cfg), key in arms.items():
            if self.mode == "weak_pulse" and (cfg not in weak or (electrode, weak[cfg]["g"]) not in arms):
                continue
            if self.mode == "four_pulse" and (cfg not in currents or any((electrode, g) not in arms for g in currents)):
                continue
            if requested is not None and cfg not in requested:
                continue
            jobs.setdefault(electrode, {})[cfg] = key
        if not jobs or (requested is not None and requested - {cfg for group in jobs.values() for cfg in group}):
            raise ValueError(f"No eligible arms for {self.mode} in the requested configurations")
        return arms, weak, currents, jobs

    def synthetic_waveform(
        self, stim_electrode: int, cfg: int, listening_electrode: int, *,
        multiplier: float = 4.0, min_waveforms: int = 5, polarity: str = "below",
        held_out_trial: int | None = None, amplitude_uv: float | None = None,
        bandpass_hz: tuple[float, float] | None = SPIKE_BAND_HZ,
    ) -> np.ndarray | None:
        """Return a peak-aligned synthetic waveform in µV, or None if sources are insufficient."""
        from .validation import synthetic_waveform

        return synthetic_waveform(
            self, stim_electrode, cfg, listening_electrode, multiplier, min_waveforms,
            polarity, held_out_trial, amplitude_uv, bandpass_hz,
        )

    def cross_validate(
        self, *, multiplier: float = 4.0, subset=None, stim_electrodes=None,
        listening_electrodes=None, positions_ms=(1, 2, 3, 4, 5), tolerance_ms: float = 0.2,
        min_waveforms: int = 5, polarity: str = "below", amplitude_uv: float | None = None,
        inject_at_control_crossings: bool = False,
        bandpass_hz: tuple[float, float] | None = SPIKE_BAND_HZ,
    ) -> tuple[str, "pd.DataFrame"]:
        """Benchmark synthetic recovery and add per-trial results to recording.summary.

        Set `inject_at_control_crossings=True` to inject at all latencies with
        a template, including those with a crossing in the uninjected trace.
        Control crossings are recorded in both modes. Return the column prefix
        and the result rows for this run. With `bandpass_hz`, filter both
        corrected traces and sham noise calibration before detection.
        """
        from .validation import cross_validate

        return cross_validate(
            self, multiplier, subset, stim_electrodes, listening_electrodes, positions_ms,
            tolerance_ms, min_waveforms, polarity, amplitude_uv, inject_at_control_crossings, bandpass_hz,
        )

    @staticmethod
    def _signed_currents(labels: list[str]) -> dict[int, float]:
        currents = {}
        for cfg, label in enumerate(labels):
            match = re.match(r"(negative|positive)-first\s+(\d+(?:\.\d+)?)\s*[uµμ]a\b", label.strip(), re.I)
            if match:
                sign = -1 if match[1].lower() == "negative" else 1
                currents[cfg] = sign * float(match[2])
        levels = set(currents.values())
        if len(currents) != 4 or len(levels) != 4 or levels != {-value for value in levels} or 0 in levels:
            raise ValueError("four_pulse requires two matched current amplitudes with both polarity labels")
        return currents

    def _correct_electrode(self, electrode, group, arms, weak, currents, usable):
        pre = self.recording.recording()["pre"]
        read = self.recording._cached_or_read_arm
        if self.mode == "eraasr":
            return {key: self._eraasr(read(key), electrode, key, usable).traces for key in group.values()}

        def template(raw, reduce):
            traces = raw.astype(np.float32)
            if pre:
                traces -= np.median(traces[:, :pre], axis=1, keepdims=True)
            return reduce(traces[:, pre:], axis=0)

        if self.mode == "four_pulse":
            signed = np.array(list(currents.values()), dtype=np.float32)
            # Balanced signed currents make the OLS slope orthogonal to the intercept.
            means = np.stack([template(read(arms[electrode, cfg]), np.mean) for cfg in currents])
            slope = np.tensordot(signed, means, axes=1) / np.dot(signed, signed)

        result = {}
        for cfg, key in group.items():
            traces = read(key).astype(np.float32)
            if self.mode == "median":
                traces[:, pre:] -= template(traces, np.median)
            elif self.mode == "weak_pulse":
                pair = weak[cfg]
                traces[:, pre:] -= pair["ratio"] * template(read(arms[electrode, pair["g"]]), np.median)
            elif self.mode == "four_pulse":
                traces[:, pre:] -= currents[cfg] * slope
            else:
                self._polynomial(traces)
            result[key] = traces
        return result

    def _polynomial(self, traces):
        from spikelab.spike_sorting.stim_sorting.artifact_removal import remove_stim_artifacts

        entry = self.recording.recording()
        fs = entry["fs"]
        stim_ms = np.array([entry["pre"] * 1000 / fs])
        for trial in traces:
            cleaned, blanked = remove_stim_artifacts(
                trial.T, stim_ms, fs, method="polynomial", copy=False,
                artifact_window_ms=self.artifact_window_ms, poly_order=self.poly_order,
                saturation_threshold=np.iinfo(np.int16).max,
            )
            trial[:] = cleaned.T
            trial[blanked.T] = np.nan
