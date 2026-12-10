"""Post-sort statistics on trial-aligned CL1 clips. Times are in milliseconds."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact

from ..filters import SpikeBandpass
from ..io.recording import UV_PER_COUNT, WAVEFORM_HALF_WIDTH_MS
from .waveclus import MIN_SNIPPETS

WINDOWS = (1, 5, 10, 20, 40, 60)
ARM = ["stim_electrode", "cfg", "electrode"]
WINDOW = ["start_ms", "stop_ms"]
# A stimulus-locked hardware event at ~3.9 ms (rising from ~3 ms, gone by ~4.15 ms) is present in every
# stimulated trial of every block, on every electrode, after any correction, and never in sham.
# Spike-time analyses drop detections in this left-closed, right-open window, in sham and stimulated alike.
ARTIFACT_BLANK_MS = (3.0, 4.2)


def blank_events(frame, blank_ms):
    """Drop detections inside [start, stop) ms, keeping the table's attrs."""
    if blank_ms is None:
        return frame
    start, stop = blank_ms
    kept = frame.loc[~frame.time_ms.between(start, stop, inclusive="left").to_numpy()]
    kept.attrs = {**frame.attrs, "blank_ms": tuple(blank_ms)}
    return kept


@lru_cache(maxsize=32768)
def _enrichment(hits, total, sham_hits, sham_total):
    return fisher_exact([[hits, total - hits], [sham_hits, sham_total - sham_hits]],
                        alternative="greater").pvalue


class SortingAnalysis:
    """Analyze one saved electrode-pooled sort, including its matched sham."""

    def __init__(self, recording, *, artifact_removal, blank_ms=None):
        """blank_ms drops detections in [start, stop) ms everywhere, e.g. ARTIFACT_BLANK_MS."""
        self.recording = recording
        self.mode = artifact_removal
        self.blank_ms = None if blank_ms is None else tuple(map(float, blank_ms))
        self.tables = {cfg: {ch: blank_events(frame, self.blank_ms) for ch, frame in channels.items()}
                       for cfg, channels in recording.corrected_sorting_results.get(artifact_removal, {}).items()}
        if not self.tables.get("sham"):
            raise ValueError(f"Missing pooled sham and stimulated sorting results for {artifact_removal}")
        self.channels = sorted(self.tables["sham"])
        self.arms = []
        for key, n in recording.list_arms().items():
            if key == "sham":
                continue
            stim, cfg = map(int, key.split("_"))
            if cfg in self.tables:
                self.arms.append((stim, cfg, n))
        if not self.arms:
            raise ValueError("Part 2 requires at least one sorted stimulated arm")
        self.times = recording.time_ms()
        self.fs = recording.recording()["fs"]
        self.radius = max(1, round(WAVEFORM_HALF_WIDTH_MS * self.fs / 1000))
        self.sham_n = recording.list_arms()["sham"]
        self._groups = {}
        for cfg, channels in self.tables.items():
            if set(channels) != set(self.channels):
                raise ValueError("Incomplete listening-electrode coverage across conditions")
            for ch, frame in channels.items():
                sham = self.tables["sham"][ch].attrs
                if (frame.attrs.get("group_by") != "electrode" or not sham.get("unit_scope")
                        or frame.attrs.get("unit_scope") != sham["unit_scope"]):
                    raise ValueError("Stimulated and sham unit IDs require a shared pooled unit_scope")

    def _events(self, stim, cfg, ch):
        frame = self.tables["sham" if stim is None else cfg][ch]
        if stim is None:
            return frame
        key = (cfg, ch)
        if key not in self._groups:
            self._groups[key] = frame.groupby("stim_electrode").indices
        return frame.take(self._groups[key].get(stim, []))

    def _trace(self, stim, cfg, ch):
        arm = "sham" if stim is None else f"{stim}_{cfg}"
        return self.recording._arm_for_mode(arm, self.mode)[:, :, ch]

    def _filtered(self, voltage, ch):
        band = self.tables["sham"][ch].attrs["bandpass_hz"]
        if band is not None:
            return SpikeBandpass(self.fs, band).apply(voltage)
        pre = self.recording.recording()["pre"]
        if pre:
            return voltage - np.median(voltage[:, :pre], axis=1, keepdims=True)
        return voltage

    def _bins(self, ch, edges):
        edges = np.asarray(edges, dtype=float)
        if len(edges) < 2 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
            raise ValueError("Bin edges must be increasing and finite")
        bounds = self.tables["sham"][ch].attrs["event_window_ms"]
        samples = np.arange(self.radius, len(self.times) - self.radius)
        if bounds:
            samples = samples[(self.times[samples] >= bounds[0]) & (self.times[samples] <= bounds[1])]
        if not len(samples):
            raise ValueError("No sortable samples")
        # Left-closed, right-open intervals. Report the actual end after the last eligible sample.
        lo = np.maximum(edges[:-1], self.times[samples[0]])
        hi = np.minimum(edges[1:], self.times[samples[-1]] + 1000 / self.fs)
        keep = np.searchsorted(self.times, hi) > np.searchsorted(self.times, lo)
        return lo[keep], hi[keep]

    def _eligible(self, stim, cfg, ch, lo, hi):
        voltage = self._trace(stim, cfg, ch)
        valid = np.full((len(voltage), len(lo)), True)
        noise = self.tables["sham"][ch].attrs["baseline_noise_uv"]
        if not np.isfinite(noise) or noise <= 0:
            return np.zeros_like(valid)
        if not np.issubdtype(voltage.dtype, np.integer) and not np.isfinite(voltage).all():
            finite = np.isfinite(self._filtered(voltage, ch))
            for j, (left, right) in enumerate(zip(lo, hi)):
                a, b = np.searchsorted(self.times, [left, right])
                valid[:, j] = finite[:, a-self.radius:b+self.radius].all(axis=1)
        return valid

    def _first(self, events, valid, lo, hi, unit=None):
        if not len(lo):
            return np.full(valid.shape, np.nan)
        keep = events.unit_id.gt(0) if unit is None else events.unit_id.eq(unit)
        rows = events.loc[keep, ["trial", "time_ms"]]
        times = rows.time_ms.to_numpy()
        idx = np.searchsorted(lo, times, side="right") - 1
        inside = (idx >= 0) & (times < hi[idx])
        first = np.full(valid.shape, np.inf)
        np.minimum.at(first, (rows.trial.to_numpy(dtype=int)[inside], idx[inside]), times[inside])
        first[~valid | np.isinf(first)] = np.nan
        return first

    def quality(self, electrodes=None):
        """Return (channel, unit) tables, each with sham, stimulated, and pooled rows."""
        channel_rows, unit_rows = [], []
        for ch in self.channels if electrodes is None else electrodes:
            chunks = []
            for stim, cfg, _ in [(None, None, self.sham_n), *self.arms]:
                events = self._events(stim, cfg, ch)
                rows = events[["trial", "sample", "time_ms", "unit_id"]].copy()
                rows["arm"] = "sham" if stim is None else f"{stim}_{cfg}"
                assigned = rows.unit_id.gt(0).fillna(False)
                rows["ptp_uv"] = rows["trough_uv"] = np.nan
                if assigned.any():
                    filtered = self._filtered(self._trace(stim, cfg, ch), ch)
                    selected = rows[assigned]
                    samples = selected["sample"].to_numpy()[:, None] + np.arange(-self.radius, self.radius + 1)
                    snippets = filtered[selected.trial.to_numpy()[:, None], samples] * UV_PER_COUNT
                    rows.loc[assigned, "ptp_uv"] = np.ptp(snippets, axis=1)
                    rows.loc[assigned, "trough_uv"] = -snippets.min(axis=1)
                chunks.append(rows)
            all_rows = pd.concat(chunks, ignore_index=True)
            noise = self.tables["sham"][ch].attrs["baseline_noise_uv"]
            for source, rows in [("pooled", all_rows), ("sham", all_rows[all_rows.arm.eq("sham")]),
                                 ("stimulated", all_rows[all_rows.arm.ne("sham")])]:
                assigned = rows[rows.unit_id.gt(0)]
                base = dict(recording=self.recording.recording_id, method=self.mode, electrode=ch, source=source)
                channel_rows.append(dict(**base, submitted=len(rows), assigned=len(assigned),
                                         unassigned=len(rows)-len(assigned), units=assigned.unit_id.nunique(),
                                         assigned_pct=100*len(assigned)/len(rows) if len(rows) else np.nan,
                                         too_few_to_sort=len(all_rows) < MIN_SNIPPETS))
                for unit, group in assigned.groupby("unit_id"):
                    trials = group.sort_values("sample").groupby(["arm", "trial"])
                    isi = trials["time_ms"].diff().dropna()
                    unit_rows.append(dict(**base, unit_id=unit, spikes=len(group), trials=trials.ngroups,
                                          median_ptp_uv=group.ptp_uv.median(),
                                          trough_noise_ratio=group.trough_uv.median()/noise if noise > 0 else np.nan,
                                          isi_intervals=len(isi), isi_violations=int((isi < 2).sum()),
                                          isi_violation_fraction=(isi < 2).mean()))
        unit_columns = ["recording", "method", "electrode", "source", "unit_id", "spikes", "trials",
                        "median_ptp_uv", "trough_noise_ratio", "isi_intervals", "isi_violations",
                        "isi_violation_fraction"]
        return pd.DataFrame(channel_rows), pd.DataFrame(unit_rows, columns=unit_columns)

    def psth(self, electrodes=None, *, edges=tuple(range(1, 61)), pooled=False):
        """Per-bin trial occupancy for any assigned unit. Pooled stim weights arms equally."""
        rows = []
        for ch in self.channels if electrodes is None else electrodes:
            lo, hi = self._bins(ch, edges)
            for stim, cfg, _ in [(None, None, self.sham_n), *self.arms]:
                valid = self._eligible(stim, cfg, ch, lo, hi)
                hits = np.isfinite(self._first(self._events(stim, cfg, ch), valid, lo, hi)).sum(axis=0)
                rows.append(pd.DataFrame(dict(electrode=ch, stim_electrode=stim, cfg=cfg,
                    source="sham" if stim is None else "stimulated", start_ms=lo, stop_ms=hi,
                    hits=hits, eligible=valid.sum(axis=0))))
        table = pd.concat(rows, ignore_index=True)
        table["probability"] = table.hits / table.eligible.replace(0, np.nan)
        if pooled:
            table = table.groupby(["electrode", "source", *WINDOW], as_index=False).probability.mean()
        return table.assign(method=self.mode, recording=self.recording.recording_id)

    def _units(self, electrode):
        units = set()
        for channels in self.tables.values():
            ids = channels[electrode].unit_id
            units.update(ids[ids.gt(0)].astype(int).unique())
        return sorted(units)

    def _trial_table(self, stim, cfg, ch, units, lo, hi, valid, first):
        # Shape is unit × trial × window; include repeats with no assigned spike.
        latency = np.asarray(first).reshape(len(units), *valid.shape)
        unit, trial, window = np.indices(latency.shape)
        eligible = valid[trial, window].ravel()
        responded = pd.array(np.isfinite(latency).ravel(), dtype="boolean")
        responded[~eligible] = pd.NA
        return pd.DataFrame(dict(
            stim_electrode=stim, cfg=cfg, electrode=ch,
            method=pd.Categorical.from_codes(np.zeros(latency.size, dtype=np.int8), [self.mode]),
            recording=pd.Categorical.from_codes(np.zeros(latency.size, dtype=np.int8), [self.recording.recording_id]),
            unit_id=np.asarray(units, dtype=int)[unit.ravel()], start_ms=lo[window.ravel()],
            stop_ms=hi[window.ravel()], trial=trial.ravel(), eligible=eligible,
            responded=responded, first_latency_ms=latency.ravel(),
        ))

    def trial_responses(self, stim, cfg, electrode):
        """First-spike times and binary responses for one arm, including silent repeats."""
        lo, hi = self._bins(electrode, WINDOWS)
        events = self._events(stim, cfg, electrode)
        valid = self._eligible(stim, cfg, electrode, lo, hi)
        units = self._units(electrode)
        first = [self._first(events, valid, lo, hi, unit) for unit in units]
        return self._trial_table(stim, cfg, electrode, units, lo, hi, valid, first)

    def evoked_responses(self, *, include_trials=False, reviewed=None, electrodes=None):
        """Arm/unit/window enrichment. Subset runs are descriptive and have no q-values.

        reviewed maps (stim, cfg, channel, unit, window_start_ms) to True only after
        waveform and artifact-control review. Missing entries remain unresolved.
        """
        rows, trials = [], []
        selected = self.channels if electrodes is None else list(electrodes)
        for ch in selected:
            lo, hi = self._bins(ch, WINDOWS)
            sham = self._events(None, None, ch)
            sv = self._eligible(None, None, ch, lo, hi)
            units = self._units(ch)
            if not units:
                continue
            sh = {u: np.isfinite(self._first(sham, sv, lo, hi, u)).sum(axis=0) for u in units}
            for stim, cfg, _ in self.arms:
                events = self._events(stim, cfg, ch)
                valid = self._eligible(stim, cfg, ch, lo, hi)
                first_by_unit = []
                for unit in units:
                    first = self._first(events, valid, lo, hi, unit)
                    if include_trials:
                        first_by_unit.append(first)
                    for j, (left, right) in enumerate(zip(lo, hi)):
                        key = dict(stim_electrode=stim, cfg=cfg, electrode=ch, unit_id=unit,
                                   start_ms=left, stop_ms=right)
                        latency = first[:, j]
                        observed = latency[np.isfinite(latency)]
                        k, n = len(observed), int(valid[:, j].sum())
                        sk, sn = int(sh[unit][j]), int(sv[:, j].sum())
                        rows.append(dict(**key, hits=k, eligible=n, sham_hits=sk, sham_eligible=sn,
                            probability=k/n if n else np.nan, sham_probability=sk/sn if sn else np.nan,
                            mean_latency_ms=observed.mean() if k else np.nan,
                            jitter_ms=observed.std(ddof=1) if k >= 2 else np.nan,
                            p_value=_enrichment(k,n,sk,sn) if n and sn else np.nan))
                if include_trials:
                    trials.append(self._trial_table(stim, cfg, ch, units, lo, hi, valid, first_by_unit))
        result = pd.DataFrame(rows, columns=[*ARM,"unit_id",*WINDOW,"hits","eligible","sham_hits",
            "sham_eligible","probability","sham_probability","mean_latency_ms","jitter_ms","p_value"])
        result["excess_probability"] = result.probability - result.sham_probability
        result["q_value"] = np.nan
        testable = result.p_value.notna()
        if set(selected) == set(self.channels) and testable.any():
            result.loc[testable, "q_value"] = false_discovery_control(result.loc[testable, "p_value"])
        result["supported"] = (result.q_value.le(.05) & result.excess_probability.gt(0)).astype("boolean")
        result.loc[result.q_value.isna(), "supported"] = pd.NA
        result["classification"] = "unresolved"
        for i, r in result[result.supported & result.hits.ge(5)].iterrows():
            if (reviewed or {}).get(tuple(r[k] for k in [*ARM, "unit_id", "start_ms"])):
                if r.mean_latency_ms <= 10 and r.jitter_ms <= .5:
                    result.at[i,"classification"] = "direct-like"
                elif r.mean_latency_ms > 5 and r.jitter_ms >= 1:
                    result.at[i,"classification"] = "relay-like"
        result["method"] = self.mode
        result["recording"] = self.recording.recording_id
        if include_trials:
            return result, pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
        return result

    def compare_methods(self, other, electrodes=None, *, include_trials=False, arms=None, edges=WINDOWS):
        """Paired outcomes for both methods. Optionally return individual repeat IDs too.

        Restrict arms to (stim, cfg) pairs for focused waveform review.
        """
        if (self.recording.recording_id != other.recording.recording_id or self.arms != other.arms
                or self.channels != other.channels or not np.array_equal(self.times, other.times)):
            raise ValueError("Comparison needs matching recording, arms, channels, and times")
        rows, trial_rows = [], []
        selected = set(arms) if arms is not None else {(stim,cfg) for stim,cfg,_ in self.arms}
        if selected.difference((stim,cfg) for stim,cfg,_ in self.arms):
            raise ValueError("Unknown stimulated arm in method comparison")
        for ch in self.channels if electrodes is None else electrodes:
            for setting in ("event_window_ms","bandpass_hz","polarity","threshold_multiplier"):
                if self.tables["sham"][ch].attrs.get(setting) != other.tables["sham"][ch].attrs.get(setting):
                    raise ValueError(f"Sorting setting mismatch: {setting}")
            lo, hi = self._bins(ch, edges)
            for stim, cfg, _ in self.arms:
                if (stim,cfg) not in selected:
                    continue
                valid = self._eligible(stim,cfg,ch,lo,hi) & other._eligible(stim,cfg,ch,lo,hi)
                a, b = [np.isfinite(obj._first(obj._events(stim,cfg,ch), valid, lo, hi))
                        for obj in (self, other)]
                if include_trials:
                    repeats, bins = np.indices(valid.shape)
                    trial_rows.append(pd.DataFrame(dict(
                        recording=self.recording.recording_id, method=self.mode, other_method=other.mode,
                        electrode=ch, stim_electrode=stim, cfg=cfg, trial=repeats.ravel(),
                        start_ms=lo[bins.ravel()], stop_ms=hi[bins.ravel()],
                        eligible=valid.ravel(), first_hit=pd.array(a.ravel(),dtype="boolean"),
                        second_hit=pd.array(b.ravel(),dtype="boolean"),
                    )).assign(first_hit=lambda t: t.first_hit.where(t.eligible),
                              second_hit=lambda t: t.second_hit.where(t.eligible)))
                rows.append(pd.DataFrame(dict(electrode=ch, stim_electrode=stim, cfg=cfg,
                    start_ms=lo, stop_ms=hi, recording=self.recording.recording_id,
                    method=self.mode, other_method=other.mode,
                    eligible=valid.sum(0), both=(a & b).sum(0), first_only=(a & ~b).sum(0),
                    second_only=(b & ~a).sum(0), neither=(valid & ~a & ~b).sum(0))))
        summary = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if include_trials:
            return summary, pd.concat(trial_rows, ignore_index=True) if trial_rows else pd.DataFrame()
        return summary

    def plot_raster(self, stim, cfg, electrode, *, unit_id=None, benchmark=None):
        """Identical time axes for stimulated and matched sham trials; include silent repeats.

        benchmark accepts the per-listening-electrode CSV from the Part 1 notebook.
        """
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharex=True, layout="constrained")
        lo, hi = self._bins(electrode, np.arange(1, 61))
        for col, (site, condition, title) in enumerate([(stim, cfg, f"Stim {stim}, cfg {cfg}"),
                                                        (None, None, "Sham")]):
            events = self._events(site, condition, electrode)
            selected = events[events.unit_id.gt(0) if unit_id is None else events.unit_id.eq(unit_id)]
            n = self.sham_n if site is None else self.recording.list_arms()[f"{site}_{cfg}"]
            axes[0,col].scatter(selected.time_ms, selected.trial, c=selected.unit_id.astype(int),
                                s=4, cmap="tab20", vmin=1, vmax=20)
            axes[0,col].set(title=title, ylim=(-.5, n-.5), ylabel="Repeat")
            valid = self._eligible(site,condition,electrode,lo,hi)
            first = self._first(events,valid,lo,hi,unit_id)
            den = valid.sum(0)
            rate = np.divide(100*np.isfinite(first).sum(0), den, where=den>0,
                             out=np.full(len(lo), np.nan))
            axes[1,col].bar(lo,rate,width=hi-lo,align="edge")
            axes[1,col].set(ylim=(0,100), xlabel="Time after pulse or sham alignment (ms)",
                            ylabel="Trials with spike (%)")
        title = f"{self.recording.recording_id} · {self.mode} · listening electrode {electrode}"
        if benchmark is not None:
            if self.recording.recording_id != "e1" or cfg not in {
                self.recording.find_config(2.5,p) for p in ("negative-first","positive-first")
            }:
                raise ValueError("Part 1 benchmark covers the e1 2.5 µA conditions")
            stats = pd.read_csv(benchmark, header=[0,1], index_col=[0,1,2])
            rates = stats.xs((self.mode,electrode), level=("method","electrode"))
            title += "\nPart 1 injection / uninjected detection (%)   " + "   ".join(
                f"{t} ms: {row['recovery','mean']:.0f}/{row['false_alarm','mean']:.0f}"
                for t,row in rates.iterrows())
        fig.suptitle(title)
        return fig

    def plot_psth(self, electrode, *, ax=None):
        """One listening electrode across all stimulated arms and the pooled sort's sham."""
        from matplotlib import pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        table = self.psth([electrode], pooled=True)
        for source, bins in table.groupby("source"):
            ax.stairs(100 * bins.probability, [*bins.start_ms, bins.stop_ms.iloc[-1]], label=source)
        ax.set(xlabel="Time from alignment (ms)", ylabel="Trials with spike (%)",
               title=f"{self.recording.recording_id} · {self.mode} · electrode {electrode}")
        ax.legend()
        return ax

    def plot_method_comparison(self, other, stim, cfg, electrode, *, ax=None):
        """Compare both corrections on the same eligible repeats at each 1 ms latency."""
        from matplotlib import pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        counts = self.compare_methods(other, [electrode], arms=[(stim, cfg)], edges=range(1, 61))
        edges = [*counts.start_ms, counts.stop_ms.iloc[-1]]
        for model, column in [(self, "first_only"), (other, "second_only")]:
            rate = (counts.both + counts[column]) / counts.eligible.replace(0, np.nan)
            line = ax.stairs(100 * rate, edges, label=model.mode)
            lo, hi = model._bins(electrode, edges)
            sham_valid = model._eligible(None, None, electrode, lo, hi)
            hits = model._first(model._events(None, None, electrode), sham_valid, lo, hi)
            n = sham_valid.sum(axis=0)
            sham_rate = np.divide(np.isfinite(hits).sum(axis=0), n, where=n>0,
                                  out=np.full(len(n), np.nan))
            ax.stairs(100 * sham_rate, edges, linestyle="--", color=line.get_edgecolor(),
                      label=f"{model.mode} sham")
        ax.set(xlabel="Time from alignment (ms)", ylabel="Trials with spike (%)",
               title=f"{self.recording.recording_id} · stim {stim} → {electrode} · cfg {cfg}")
        ax.legend()
        return ax

    def plot_overview(self, electrodes=None):
        """Equal-arm stimulus, sham, and excess occupancy on a common time grid."""
        from matplotlib import pyplot as plt

        data = self.psth(electrodes, pooled=True)
        matrices = [data[data.source.eq(s)].pivot(index="electrode",columns="start_ms",values="probability")
                    for s in ("stimulated","sham")]
        matrices.append(matrices[0]-matrices[1])
        fig, axes = plt.subplots(3,1,sharex=True,figsize=(10,8),layout="constrained")
        for i,(ax,table,title) in enumerate(zip(axes,matrices,("Stimulated","Sham","Stimulated minus sham"))):
            edges = [*table.columns, data.stop_ms.max()]
            im = ax.pcolormesh(edges,np.arange(len(table)+1)-.5,table*100,
                               cmap="RdBu_r" if i==2 else "viridis",vmin=-100 if i==2 else 0,vmax=100)
            ticks = np.arange(0,len(table),max(1,len(table)//8))
            ax.set(yticks=ticks,yticklabels=table.index[ticks],ylabel="Listening electrode",title=title)
            fig.colorbar(im,ax=ax,label="Percentage points" if i==2 else "% of trials")
        axes[-1].set_xlabel("Time from alignment (ms)")
        return fig

    def plot_latency(self, responses, stim, cfg):
        """One supported unit/window per marker, with unit labels on overlapping channels."""
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(layout="constrained")
        data = responses[responses.supported & responses.stim_electrode.eq(stim) & responses.cfg.eq(cfg)]
        markers = ax.scatter(data.mean_latency_ms,data.electrode,c=data.jitter_ms,cmap="viridis")
        for r in data.itertuples():
            ax.annotate(str(r.unit_id),(r.mean_latency_ms,r.electrode),xytext=(3,2),textcoords="offset points")
        fig.colorbar(markers,ax=ax,label="First-spike jitter (ms)")
        ax.set(xlabel="Mean first-spike latency (ms)",ylabel="Listening electrode",
               title=f"{self.recording.recording_id} · {self.mode} · stim {stim}, cfg {cfg}")
        return fig

    def plot_waveform_review(self, stim, cfg, electrode, *, other=None, trials=None, window=(1,10)):
        """Matched raw, template, residual, sham and control traces for artifact review."""
        from matplotlib import pyplot as plt

        models = [self] if other is None else [self,other]
        if any(m.recording.recording_id != self.recording.recording_id for m in models):
            raise ValueError("Review requires matching recordings")
        raw = self.recording._cached_or_read_arm(f"{stim}_{cfg}").astype(np.float32) * UV_PER_COUNT
        repeats = np.arange(len(raw)) if trials is None else np.atleast_1d(trials)
        shown = (self.times >= window[0]) & (self.times <= window[1])
        if not shown.any():
            raise ValueError("Window outside recording")
        sham = self.recording._cached_or_read_arm("sham").astype(np.float32) * UV_PER_COUNT
        controls = np.ptp(sham,axis=(0,1)) > 0
        controls[[stim,electrode]] = False
        series = [("Raw",raw[repeats,:,electrode])]
        if controls.any():
            series.append(("Median across other usable listening electrodes (raw)",
                           np.median(raw[repeats][:,:,controls],axis=2)))
        for model in models:
            corrected = model._trace(stim,cfg,electrode)[repeats] * UV_PER_COUNT
            if model.mode == "median":
                series.append(("Subtracted median template",raw[repeats,:,electrode]-corrected))
            series.extend([(f"{model.mode} corrected",corrected),
                           (f"{model.mode} corrected, sorter band",model._filtered(corrected,electrode))])
        series.append(("Sham, sorter band",self._filtered(sham[:,:,electrode],electrode)))
        fig, axes = plt.subplots(len(series),1,sharex=True,squeeze=False,figsize=(9,1.6*len(series)),
                                 layout="constrained")
        for ax,(label,v) in zip(axes[:,0],series):
            ax.plot(self.times[shown],v[:,shown].T,alpha=.24,lw=.7)
            ax.set(ylabel="µV",title=label)
        axes[-1,0].set_xlabel("Time from alignment (ms)")
        fig.suptitle(f"{self.recording.recording_id} · stim {stim} → {electrode} · cfg {cfg}")
        return fig

    def plot_unit_waveforms(self, stim, cfg, electrode, unit_id, *, window=(1, 60)):
        """Overlay one unit's peak-aligned snippets in the stimulated arm and its shared sham."""
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, layout="constrained")
        offsets = np.arange(-self.radius, self.radius + 1)
        relative_ms = offsets * (1000 / self.fs)
        for ax, site, label in zip(axes, (stim, None), ("Stimulated", "Sham")):
            events = self._events(site, cfg, electrode)
            keep = events.unit_id.eq(unit_id)
            if site is not None:
                keep &= events.time_ms.between(*window, inclusive="left")
            selected = events[keep]
            if len(selected):
                voltage = self._filtered(self._trace(site, cfg, electrode), electrode)
                samples = selected["sample"].to_numpy()[:, None] + offsets
                snippets = voltage[selected.trial.to_numpy()[:, None], samples] * UV_PER_COUNT
                ax.plot(relative_ms, snippets.T, color="tab:blue", lw=.6, alpha=.22)
                ax.plot(relative_ms, np.median(snippets, axis=0), color="black", lw=1.2)
            else:
                ax.text(.5, .5, "No assigned spikes", transform=ax.transAxes, ha="center")
            ax.set(xlabel="Time from peak (ms)", title=f"{label} · {len(selected)} spikes")
        axes[0].set_ylabel("Sorter-band voltage (µV)")
        fig.suptitle(f"{self.recording.recording_id} · {self.mode} · {stim} → {electrode} · cfg {cfg} · unit {unit_id}")
        return fig
