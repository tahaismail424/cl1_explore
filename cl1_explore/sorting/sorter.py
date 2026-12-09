"""Detect peaks in CL1 clips and cluster their waveforms with Wave_clus."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from ..artifact_removal import ArtifactRemover, normalize_mode
from ..io.recording import (
    CL1Recording,
    EVENT_SEPARATION_MS,
    EVENT_THRESHOLD_SIGMAS,
    UV_PER_COUNT,
    WAVEFORM_HALF_WIDTH_MS,
    _baseline_statistics,
    _threshold_event_times,
)
from .waveclus import MIN_SNIPPETS, run_waveclus

Condition = int | str


class Sorter:
    """Pool trials by cfg (or sham) and sort each listening electrode independently.

    ``subset=None`` selects all available configurations and sham. Unit IDs are
    local to the configuration and listening electrode. Workers run separate
    Wave_clus jobs. Extra keywords are forwarded to the SpikeInterface wrapper.
    """

    def __init__(
        self,
        recording: CL1Recording,
        *,
        n_workers: int = 1,
        artifact_removal: str | ArtifactRemover | None = None,
        subset: Sequence[Condition] | str | None = None,
        threshold_multiplier: float = EVENT_THRESHOLD_SIGMAS,
        polarity: str = "below",
        event_window_ms: tuple[float, float] | None = None,
        waveclus_path: str | Path | None = None,
        docker_image: bool | str = False,
        **waveclus_kwargs,
    ):
        if isinstance(n_workers, bool) or not isinstance(n_workers, Integral) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")
        self.remover = artifact_removal if isinstance(artifact_removal, ArtifactRemover) else None
        if self.remover is not None and self.remover.recording is not recording:
            raise ValueError("ArtifactRemover must belong to the recording being sorted")
        if polarity not in {"below", "above", "both"}:
            raise ValueError("polarity must be 'below', 'above', or 'both'")
        multiplier = float(threshold_multiplier)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("threshold_multiplier must be finite and positive")
        if event_window_ms is not None:
            lower, upper = map(float, event_window_ms)
            if not (np.isfinite(lower) and np.isfinite(upper) and lower <= upper):
                raise ValueError("event_window_ms must contain finite, ordered bounds")
            event_window_ms = (lower, upper)

        self.recording = recording
        self.n_workers = int(n_workers)
        if self.remover is not None:
            self.artifact_removal = self.remover.mode
        elif artifact_removal == "mena":
            self.artifact_removal = "mena"
        else:
            self.artifact_removal = normalize_mode(artifact_removal)
        self.threshold_multiplier = multiplier
        self.polarity = polarity
        self.event_window_ms = event_window_ms
        self.waveclus_path = Path(waveclus_path).expanduser() if waveclus_path is not None else None
        self.docker_image = docker_image
        self.waveclus_kwargs = waveclus_kwargs
        self._conditions = self._select_conditions(subset)

    def _select_conditions(self, subset: Sequence[Condition] | str | None) -> dict[Condition, list[int | None]]:
        conditions: dict[Condition, list[int | None]] = {}
        for key in self.recording.list_arms():
            if key == "sham":
                conditions["sham"] = [None]
            else:
                electrode, cfg = map(int, key.split("_"))
                conditions.setdefault(cfg, []).append(electrode)
        if subset is None:
            return conditions
        requested = [subset] if isinstance(subset, str) else subset
        selected = {}
        for condition in requested:
            if isinstance(condition, bool) or not isinstance(condition, (str, Integral)) or condition not in conditions:
                raise ValueError(f"Unknown sorting condition {condition!r}. Available: {list(conditions)}")
            selected[condition] = conditions[condition]
        return selected

    def sort(self) -> dict[Condition, dict[int, pd.DataFrame]]:
        """Return this run's results and add them to ``recording.sorting_results``."""
        stimulated = [cfg for cfg in self._conditions if cfg != "sham"]
        if stimulated and self.artifact_removal == "mena":
            raise NotImplementedError("Mena artifact removal is pending")
        if stimulated and self.remover is not None:
            self.remover.apply(subset=stimulated)
        if self.artifact_removal:
            for cfg in stimulated:
                for electrode in self._conditions[cfg]:
                    self.recording._arm_for_mode(f"{electrode}_{cfg}", self.artifact_removal)
        output: dict[Condition, dict[int, pd.DataFrame]] = {}
        if not self._conditions:
            return output
        baseline_offsets, noise = _baseline_statistics(self.recording._load_baseline())
        offsets_by_arm = {}
        start = 0
        for key, repeats in self.recording.list_arms().items():
            offsets_by_arm[key] = baseline_offsets[start:start + repeats]
            start += repeats
        # MATLAB already runs out of process, so the workers can share the input arrays.
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            for condition, stimulating_electrodes in self._conditions.items():
                clips, provenance, offsets = self._load_condition(
                    condition, stimulating_electrodes, offsets_by_arm
                )
                mode = None if condition == "sham" else self.artifact_removal
                sort_channel = partial(self._sort_channel, clips, provenance, offsets, noise, mode)
                output[condition] = dict(enumerate(executor.map(sort_channel, range(clips.shape[2]))))
                del sort_channel, clips
        for condition, tables in output.items():
            if condition == "sham" or self.artifact_removal is None:
                self.recording.sorting_results[condition] = tables
            else:
                self.recording.corrected_sorting_results.setdefault(self.artifact_removal, {})[condition] = tables
        return output

    def _load_condition(self, condition, stimulating_electrodes, offsets_by_arm):
        clips = []
        provenance = []
        offsets = []
        for electrode in stimulating_electrodes:
            key = "sham" if electrode is None else f"{electrode}_{condition}"
            arm = self.recording._arm_for_mode(key, self.artifact_removal)
            clips.append(arm)
            provenance.extend((electrode, trial) for trial in range(len(arm)))
            offsets.append(offsets_by_arm[key])
        combined = clips[0] if len(clips) == 1 else np.concatenate(clips)
        return combined, provenance, np.concatenate(offsets)

    def _sort_channel(self, clips, provenance, offsets, noise, mode, electrode: int) -> pd.DataFrame:
        fs = self.recording.recording()["fs"]
        times_ms = self.recording.time_ms()
        channel = slice(electrode, electrode + 1)
        candidates = _threshold_event_times(
            clips[:, :, channel], offsets[:, channel], noise[channel], times_ms,
            int(EVENT_SEPARATION_MS * fs / 1000),
            multiplier=self.threshold_multiplier, polarity=self.polarity, window=self.event_window_ms,
        )
        radius = max(1, round(WAVEFORM_HALF_WIDTH_MS * fs / 1000))
        waveforms = []
        rows = []
        for clip_index, peak_times in enumerate(candidates):
            stim_electrode, repeat = provenance[clip_index]
            for peak in np.searchsorted(times_ms, peak_times):
                if radius <= peak < clips.shape[1] - radius:
                    samples = slice(peak - radius, peak + radius + 1)
                    waveform = clips[clip_index, samples, electrode] - offsets[clip_index, electrode]
                    if not np.isfinite(waveform).all():
                        continue
                    waveforms.append(waveform)
                    # A unique frame for each snippet. Original times remain local to the trial.
                    rows.append((stim_electrode, repeat, int(peak), times_ms[peak], clip_index * clips.shape[1] + peak))
        events = pd.DataFrame(rows, columns=["stim_electrode", "trial", "sample", "time_ms", "snippet_frame"])
        events = events.astype({"stim_electrode": "Int64", "trial": int, "sample": int, "snippet_frame": int, "time_ms": float})
        events["unit_id"] = pd.Series(pd.NA, index=events.index, dtype="Int64")
        if len(events) >= MIN_SNIPPETS:
            labels = run_waveclus(
                np.asarray(waveforms, dtype=np.float32) * UV_PER_COUNT,
                events["snippet_frame"].to_numpy(), fs, radius, self.waveclus_path, self.waveclus_kwargs,
                docker_image=self.docker_image,
            )
            events["unit_id"] = events["snippet_frame"].map(labels).astype("Int64")
        events.attrs.update(
            sorter="waveclus_snippets", waveclus_kwargs=self.waveclus_kwargs.copy(),
            artifact_removal=mode or "none", polarity=self.polarity,
            threshold_multiplier=self.threshold_multiplier, event_window_ms=self.event_window_ms,
            baseline_noise_uv=float(noise[electrode]) * UV_PER_COUNT,
        )
        return events
