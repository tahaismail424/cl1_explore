"""Trial-level and binomial inputs for the dose–response models."""
import re

import numpy as np
import pandas as pd

from ..sorting import ARTIFACT_BLANK_MS, SortingAnalysis

GROUP = ["recording", "stim_electrode", "listen_electrode", "cfg", "current_ua",
         "phase_order", "is_sham", "method", "start_ms", "stop_ms"]


def build_response_trials(recording, *, artifact_removal="eraasr", window_ms=(5, 20), blank_ms=ARTIFACT_BLANK_MS):
    analysis = SortingAnalysis(recording, artifact_removal=artifact_removal, blank_ms=blank_ms)
    start, stop = window_ms
    frames = []
    for stim, cfg, n in [(None, None, analysis.sham_n), *analysis.arms]:
        current, phase = np.nan, None
        if stim is not None:
            label = recording.recording()["cfg"][cfg].lower()
            current = float(re.search(r"(\d+(?:\.\d+)?)\s*[uµμ]a\b", label)[1])
            phase = next((p for p in ("negative-first", "positive-first") if p in label), None)
        arm = []
        for ch in analysis.channels:
            lo, hi = analysis._bins(ch, window_ms)
            if len(lo) != 1 or lo[0] != start or hi[0] != stop:
                raise ValueError("The response window must lie inside the sortable interval")
            usable = analysis._eligible(stim, cfg, ch, lo, hi)[:, 0]
            events = analysis._events(stim, cfg, ch)
            hits = events[events.unit_id.gt(0) & events.time_ms.between(start, stop, inclusive="left")]
            trials = hits.trial.to_numpy(dtype=int)
            counts = np.bincount(trials, minlength=n)
            first = np.full(n, np.inf)
            np.minimum.at(first, trials, hits.time_ms.to_numpy())
            first[~usable | np.isinf(first)] = np.nan
            spikes = pd.array(counts, dtype="Int32")
            spikes[~usable] = pd.NA
            arm.append(pd.DataFrame(dict(listen_electrode=ch, trial=np.arange(n), usable=usable,
                                         spike_count=spikes, response=spikes > 0, first_spike_latency_ms=first)))
        frames.append(pd.concat(arm).assign(recording=recording.recording_id, stim_electrode=stim,
                         cfg=cfg, current_ua=current, phase_order=phase, is_sham=stim is None,
                         method=artifact_removal, start_ms=start, stop_ms=stop))
    return pd.concat(frames, ignore_index=True).astype({"cfg":"Int64","stim_electrode":"Int64"})


def aggregate_counts(trials):
    """Retain zero-exposure cells for auditing. Each sham trial has one row per listener."""
    if trials.duplicated(["recording", "cfg", "stim_electrode", "trial", "listen_electrode",
                          "method", "start_ms", "stop_ms"]).any():
        raise ValueError("Duplicate trial/channel observations")
    counts = trials.groupby(GROUP, dropna=False, observed=True).agg(
        hits=("response", "sum"), usable_trials=("response", "count"), total_trials=("trial", "size")
    ).reset_index()
    counts["excluded"] = counts.total_trials - counts.usable_trials
    return counts
