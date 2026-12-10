"""Run with python -m cl1_explore.models. Each fit is saved independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

from ..io import CL1Recording
from ..sorting import ARTIFACT_BLANK_MS
from .data import aggregate_counts, build_response_trials
from .fit import (DOSE_PARAMETERIZATION, POLARITY_PARAMETERIZATION, fit_dose_response, fit_polarity,
                  _design)
from .reports import DoseReport, trials_for_change

BLOCKS = ("e1", "cf", "hv1", "hv2")
THRESHOLD_LEVEL = .2  # report the current at which the evoked probability reaches 20%


def prepare(data_root, output):
    """Use finalized checkpoints only. Rebuild extracted tables if that checkpoint changes."""
    missing = []
    for block in BLOCKS:
        checkpoint = data_root/"processed"/"spike-sorting"/f"{block}-median-eraasr-sorted.pkl"
        marker = output/f"{block}-source.json"
        if not checkpoint.exists():
            missing.append(block)
            continue
        stat = checkpoint.stat()
        source = dict(path=str(checkpoint.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                      blank_ms=list(ARTIFACT_BLANK_MS))
        rec = None
        for start, stop in ((5,20),(1,5),(20,59)):
            stem = f"{block}-{start}-{stop}ms"
            trials_path = output/f"{stem}-trials.pkl.gz"
            counts_path = output/f"{stem}-counts.csv.gz"
            if (marker.exists() and json.loads(marker.read_text()) == source and trials_path.exists()
                    and counts_path.exists()):
                continue
            if rec is None:
                rec = CL1Recording.load(checkpoint, data_root=data_root)
            expected = {"sham", *(int(k.split("_")[1]) for k in rec.list_arms() if k != "sham")}
            tables = rec.corrected_sorting_results.get("eraasr", {})
            if set(tables) != expected or any(set(ch) != set(range(64)) for ch in tables.values()):
                missing.append(block)
                break
            trials = build_response_trials(rec, window_ms=(start,stop))
            temp = trials_path.with_suffix(".tmp")
            trials.to_pickle(temp, compression="gzip")
            temp.replace(trials_path)
            temp = counts_path.with_suffix(".tmp")
            aggregate_counts(trials).to_csv(temp,index=False,compression="gzip")
            temp.replace(counts_path)
        else:
            marker.write_text(json.dumps(source))
        del rec
    return missing


PARAMETERIZATION = {"fit_dose_response": DOSE_PARAMETERIZATION, "fit_polarity": POLARITY_PARAMETERIZATION}


def _counts(out, blocks, start, stop):
    return pd.concat([pd.read_csv(out/f"{b}-{start}-{stop}ms-counts.csv.gz") for b in blocks],
                     ignore_index=True)


def _signature(counts):
    import hashlib
    return hashlib.sha256(counts.to_csv(index=False).encode()).hexdigest()


def _needs_fit(out, name, blocks, start, stop, fn):
    """Reuse saved draws only for the same counts and model version."""
    path = out/f"{name}.nc"
    if not path.exists():
        return True
    with xr.open_datatree(path,engine="h5netcdf") as fit:
        return (fit.attrs.get("counts_sha256") != _signature(_counts(out, blocks, start, stop))
                or fit.attrs.get("parameterization") != PARAMETERIZATION[fn.__name__])


def _fit_job(out, name, blocks, start, stop, fn, settings):
    fit = fn(_counts(out, blocks, start, stop), **settings)
    path = out/f"{name}.nc"
    tmp = path.with_suffix(".tmp")
    fit.to_netcdf(tmp,engine="h5netcdf")
    tmp.replace(path)
    return name


def diagnostics(fit):
    import arviz_stats as azs
    stats = azs.summary(fit, kind="diagnostics", round_to="none")
    result = dict(max_rhat=float(stats.r_hat.max()), min_bulk_ess=float(stats.ess_bulk.min()),
                  min_tail_ess=float(stats.ess_tail.min()),
                  divergences=int(fit.sample_stats.diverging.sum()))
    result["passed"] = bool(result["max_rhat"] <= 1.01 and result["min_bulk_ess"] >= 400
                            and result["min_tail_ess"] >= 400 and result["divergences"] == 0
                            and stats[["r_hat","ess_bulk","ess_tail"]].notna().all().all())
    return result


def calibration(report, counts, seed=421):
    """Observed and posterior-predictive hit fractions by block, dose, and known phase."""
    phase_fit = report.fit.attrs["model"] == "polarity"
    observed = _design(counts,phase_fit)
    cols = ["recording","current_ua"] + (["phase_order"] if phase_fit else [])
    rng = np.random.default_rng(seed)
    ix = rng.choice(report.p.sizes["sample"], min(400,report.p.sizes["sample"]), replace=False)
    rows = []
    for key, group in observed.groupby(cols):
        simulated = np.zeros(len(ix))
        for row in group.itertuples():
            p = report.predict(row.stim_electrode,row.listen_electrode,row.current_ua,row.recording,
                               phase_order=getattr(row,"phase_order",None))[ix]
            simulated += rng.binomial(row.usable_trials,p)
        n = group.usable_trials.sum()
        lo,med,hi = np.quantile(simulated/n,[.025,.5,.975])
        rows.append(dict(zip(cols,key),hits=group.hits.sum(),usable_trials=n,
                         observed=group.hits.sum()/n,predictive_lower=lo,predictive_median=med,
                         predictive_upper=hi))
    return pd.DataFrame(rows)


def report_fit(fit, counts, output, name):
    report = DoseReport(fit)
    diag = diagnostics(fit)
    (output/f"{name}-diagnostics.json").write_text(json.dumps(diag,indent=2))
    def save(table, label):
        table.assign(diagnostics_passed=diag["passed"]).to_csv(output/f"{name}-{label}.csv",index=False)

    rates = calibration(report,counts)
    sham = counts[counts.is_sham].groupby("recording")[["hits","usable_trials"]].sum()
    rates["sham_observed"] = rates.recording.map(sham.hits/sham.usable_trials)
    save(rates,"calibration")
    fig, ax = plt.subplots(layout="constrained")
    for key,g in rates.groupby(["recording"] + (["phase_order"] if "phase_order" in rates else [])):
        line, = ax.plot(g.current_ua,g.predictive_median,label=" ".join(key))
        ax.scatter(g.current_ua,g.observed,color=line.get_color())
        ax.fill_between(g.current_ua,g.predictive_lower,g.predictive_upper,color=line.get_color(),alpha=.2)
        ax.plot(g.current_ua,g.sham_observed,ls=":",color=line.get_color())
    ax.set(xlabel="Current (µA)",ylabel="Trial response probability",ylim=(0,1))
    ax.legend()
    fig.savefig(output/f"{name}-calibration.png",dpi=150)
    plt.close(fig)
    if fit.attrs["model"] == "polarity":
        effects = report.polarity_contrasts(counts)
        save(effects,"contrasts")
        fig, ax = plt.subplots(layout="constrained")
        means = effects[effects.scope.eq("equal_pair_mean")]
        ax.axhline(0,color="0.5")
        ax.vlines(means.current_ua,means.lower_pp,means.upper_pp)
        ax.scatter(means.current_ua,means.median_pp)
        ax.set(xlabel="Current (µA)",ylabel="Negative-first minus positive-first (pp)",xticks=[.5,2.5])
        fig.savefig(output/f"{name}-phase.png",dpi=150)
        plt.close(fig)
        return
    thresholds = report.thresholds(level=THRESHOLD_LEVEL)
    found = report.dose_discoveries()
    save(found,"discoveries")
    thresholds = thresholds.merge(found[["stim_electrode","listen_electrode","discovered"]],how="left")
    all_pairs = counts.loc[~counts.is_sham,["stim_electrode","listen_electrode"]].drop_duplicates()
    all_pairs = all_pairs[all_pairs.stim_electrode.ne(all_pairs.listen_electrode)]
    save(all_pairs.merge(thresholds,how="left"),"thresholds")
    fig,ax = plt.subplots(layout="constrained")
    t = thresholds.sort_values("median_ua")
    x = np.arange(len(t))
    ax.fill_between(x,t.lower_ua.clip(.5,9),t.upper_ua.clip(.5,9),alpha=.25)
    ax.plot(x,t.median_ua.clip(.5,9))
    for censored,marker,edge in [(-np.inf,"v",.5),(np.inf,"^",9)]:
        mask = t.median_ua.eq(censored)
        ax.scatter(x[mask],np.full(mask.sum(),edge),marker=marker,s=4)
    ax.set(xlabel="Electrode pairs ordered by posterior median",ylabel=f"{THRESHOLD_LEVEL:.0%} evoked threshold (µA, e1 reference)")
    fig.savefig(output/f"{name}-thresholds.png",dpi=150)
    plt.close(fig)
    if "hv2" in report.blocks:
        save(report.sham_discoveries(counts),"sham-discoveries")
    if (51,29) in report._pair_set and "hv2" in report.blocks:
        save(pd.DataFrame([report.trial_plan(51,29,8,"hv2",change=c) for c in [.20,-.20]])
             .assign(stim_electrode=51,listen_electrode=29,current_ua=8,block="hv2"),"trial-plan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("fdata"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--sensitivity",action="store_true")
    parser.add_argument("--jobs",type=int,default=3,help="fits sampled in parallel processes")
    parser.add_argument("--draws",type=int,default=1000)
    parser.add_argument("--tune",type=int,default=1000)
    args = parser.parse_args()
    out = args.output or args.data_root/"processed"/"part3"
    out.mkdir(exist_ok=True,parents=True)
    planning = [trials_for_change(p,change=.20,usable_fraction=u)
                for p in (.1,.3,.5,.7) for u in (1.,.90)]
    pd.DataFrame(planning).to_csv(out/"next-experiment-trial-counts.csv",index=False)
    missing = prepare(args.data_root,out)
    if missing:
        print("Waiting for complete ERAASR sorts in " + ", ".join(missing),flush=True)
    if args.prepare_only or "e1" in missing:
        return
    jobs = [("polarity-5-20ms",("e1",),5,20,fit_polarity)]
    if not missing:
        jobs.insert(0,("dose-all-5-20ms",BLOCKS,5,20,fit_dose_response))
        if args.sensitivity:
            jobs.extend([("dose-no-cf-5-20ms",("e1","hv1","hv2"),5,20,fit_dose_response),
                         ("dose-all-1-5ms",BLOCKS,1,5,fit_dose_response),
                         ("dose-all-20-59ms",BLOCKS,20,59,fit_dose_response)])
    pending = [job for job in jobs if _needs_fit(out, *job)]
    if pending:
        from concurrent.futures import ProcessPoolExecutor
        print("Fitting " + ", ".join(name for name, *_ in pending), flush=True)
        with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(pending)))) as pool:
            settings = [dict(draws=args.draws, tune=args.tune)]*len(pending)
            for name in pool.map(_fit_job, [out]*len(pending), *zip(*pending), settings):
                print(f"Saved {name}", flush=True)
    for name,blocks,start,stop,fn in jobs:
        counts = _counts(out, blocks, start, stop)
        with xr.open_datatree(out/f"{name}.nc",engine="h5netcdf") as fit:
            report_fit(fit,counts,out,name)
    if args.sensitivity and not missing:
        pair = ["stim_electrode", "listen_electrode"]
        primary = pd.read_csv(out/"dose-all-5-20ms-discoveries.csv").set_index(pair)
        changes = []
        for name in ("dose-no-cf-5-20ms", "dose-all-1-5ms", "dose-all-20-59ms"):
            alt = pd.read_csv(out/f"{name}-discoveries.csv").set_index(pair)
            check = primary[["slope_median", "discovered", "diagnostics_passed"]].join(
                alt[["slope_median", "discovered", "diagnostics_passed"]], lsuffix="_primary",
                rsuffix="_sensitivity", how="outer")
            check["sensitivity"] = name
            changes.append(check)
        pd.concat(changes).to_csv(out/"sensitivity-comparison.csv")
    print(trials_for_change(.5),flush=True)
