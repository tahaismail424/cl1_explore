import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cl1_explore import CL1Recording
from cl1_explore.models import (DoseReport, aggregate_counts, build_response_trials, discoveries,
                                fit_dose_response, fit_polarity, threshold_draws, trials_for_change)


def test_trial_labels_and_shared_sham(tmp_path):
    arms = {"59_0":{"n":3}, "1_0":{"n":3}, "sham":{"n":2}}
    entry = dict(id="cf", cfg=["59 reference, 2.5 uA"], T=65, fs=1000, pre=5, arms=arms)
    (tmp_path/"index.json").write_text(json.dumps({"recordings":[entry]}))
    r = CL1Recording("cf",tmp_path)
    r._cache = {k:np.zeros((v["n"],65,1),dtype="int16") for k,v in arms.items()}
    r.corrected_arms["eraasr"] = {k:v.astype(float) for k,v in r._cache.items() if k!="sham"}
    r.corrected_arms["eraasr"]["59_0"][2,12,0] = np.nan
    tables = {}
    for condition, rows in [(0,[(59,0,5,1),(59,0,7,2),(59,1,20,1),(1,0,10,0)]),
                            ("sham",[(None,0,8,1)])]:
        frame = pd.DataFrame(rows,columns=["stim_electrode","trial","time_ms","unit_id"])
        frame.attrs.update(group_by="electrode",unit_scope="one",event_window_ms=(1,60),
                           bandpass_hz=None,baseline_noise_uv=1)
        tables[condition] = {0:frame}
    r.corrected_sorting_results["eraasr"] = tables
    t = build_response_trials(r)
    assert len(t)==8 and t.is_sham.sum()==2 and t.phase_order.isna().all()
    st = t[t.stim_electrode.eq(59)]
    assert st.current_ua.eq(2.5).all()
    assert st.spike_count.tolist()==[2,0,pd.NA]
    assert st.first_spike_latency_ms.iloc[0]==5
    a = aggregate_counts(t)
    assert a.usable_trials.sum()==7 and a.hits.sum()==2
    with pytest.raises(ValueError,match="Duplicate"):
        aggregate_counts(pd.concat([t,t]))


def test_thresholds_discoveries_and_power():
    t = threshold_draws([0,2,-4,0,-2],[1,1,1,-1,0])
    np.testing.assert_equal(t,[1,-np.inf,np.inf,-np.inf,np.inf])
    np.testing.assert_equal(discoveries([.11,.01,.04,np.nan]),[False,True,True,False])
    assert trials_for_change(.5)["usable_per_group"]==93
    assert trials_for_change(.5,usable_fraction=.9)["recorded_per_group"]==104
    with pytest.raises(ValueError):
        trials_for_change(.9)


def test_synthetic_model_recovery_and_saved_reports(tmp_path):
    import xarray as xr
    from cl1_explore.models.workflow import calibration, diagnostics
    rows = []
    for stim in [1,2]:
        for listen in [3,4]:
            for block, doses in [("e1",[.5,2.5]),("hv2",[7,8,9])]:
                for current in doses:
                    for phase in (["negative-first","positive-first"] if block=="e1" else [None]):
                        eta = -1 + .07*stim + .1*listen + np.log(current) + .25*(block=="hv2")
                        eta += .5*((phase=="negative-first")-(phase=="positive-first"))
                        rows.append((block,stim,listen,current,phase,False,round(300*expit(eta)),300))
    for ch in (3,4):
        rows.append(("hv2",None,ch,None,None,True,2,80))
    counts = pd.DataFrame(rows,columns=["recording","stim_electrode","listen_electrode","current_ua",
                                        "phase_order","is_sham","hits","usable_trials"])
    counts = counts.assign(start_ms=5,stop_ms=20,method="eraasr")
    settings = dict(draws=60,tune=80,chains=2,cores=1,seed=42,sampler="pymc")
    fit = fit_dose_response(counts,**settings)
    path = tmp_path/"dose.nc"
    fit.to_netcdf(path,engine="h5netcdf")
    with xr.open_datatree(path,engine="h5netcdf") as restored:
        report = DoseReport(restored)
        assert np.median(report.p.slope)>0
        assert report.p.z_slope.sizes["pair"]==4 and "logit_baseline" in report.p
        b = report.baseline("hv2",3)
        assert np.all((b > 0) & (b < 1)) and np.median(b) < .2
        p = report.predict(1,3,8,"hv2")
        assert np.all(p >= b)  # the evoked part only adds to the spontaneous baseline
        assert len(report.thresholds())==4
        found = report.dose_discoveries()
        assert len(found)==4 and found.discovered.all() and (found.slope_median>0).all()
        assert report.sham_discoveries(counts).discovered.all()
        assert set(calibration(report,counts).recording)=={"e1","hv2"}
        assert "passed" in diagnostics(restored)
    phase = DoseReport(fit_polarity(counts,**settings)).polarity_contrasts(counts)
    assert (phase.median_pp>0).all()
    assert phase.scope.eq("equal_pair_mean").sum()==2
