import copy
import json

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

import cl1_explore as cle


@pytest.fixture
def record(tmp_path):
    # Tiny in-memory export with two stimulated arms, 20 repeats each, and 40 sham.
    n = {"1_0": 20, "2_0": 20, "sham": 40}
    entry = dict(id="e1", fs=1000, pre=5, T=65, arms={k: {"n": v} for k, v in n.items()})
    (tmp_path / "index.json").write_text(json.dumps({"recordings": [entry]}))
    rec = cle.CL1Recording("e1", tmp_path)
    rec._cache = {k: np.zeros((v, 65, 2), dtype=np.int16) for k, v in n.items()}
    rec.corrected_arms["median"] = {k: raw.astype(float) for k, raw in rec._cache.items() if k != "sham"}
    portions = {}
    for cond in (0, "sham"):
        portions[cond] = {}
        for ch in range(2):
            rows = []
            if ch == 0 and cond == 0:
                for trial in range(20):
                    rows.extend([(1, trial, 2., 1), (1, trial, 3., 1)])
                    if trial%2 == 0:
                        rows.extend([(1, trial, 15., 2), (2, trial, 15., 2)])
                rows.extend([(1, 0, 40., None), (2, 0, 45., 0)])
            if ch == 0 and cond == "sham":
                rows = [(None, trial, 15., 2) for trial in range(20)]
            frame = pd.DataFrame(rows, columns=["stim_electrode","trial","time_ms","unit_id"]).astype(
                {"trial":int, "time_ms":float, "unit_id":"Int64"})
            frame["sample"] = frame.time_ms.astype(int) + 5
            frame.attrs.update(group_by="electrode", unit_scope=f"fit:{ch}", event_window_ms=(1,60),
                               bandpass_hz=None, baseline_noise_uv=1., polarity="below", threshold_multiplier=4)
            portions[cond][ch] = frame
    rec.corrected_sorting_results["median"] = portions
    return rec


def test_quality_counts_rejections_and_only_within_trial_isis(record):
    a = cle.SortingAnalysis(record,artifact_removal="median")
    channels, units = a.quality()
    pooled = channels.query("electrode == 0 and source == 'pooled'").iloc[0]
    assert (pooled.submitted, pooled.assigned, pooled.unassigned) == (82,80,2)
    assert channels.query("electrode == 1").too_few_to_sort.all()
    u = units.query("unit_id == 1 and source == 'pooled'").iloc[0]
    assert (u.spikes,u.trials,u.isi_intervals,u.isi_violation_fraction) == (40,20,20,1)
    assert np.isnan(units.query("unit_id == 2").isi_violation_fraction).all()


def test_response_windows_and_descriptive_subset(record):
    a = cle.SortingAnalysis(record,artifact_removal="median")
    responses, trials = a.evoked_responses(include_trials=True,reviewed={(1,0,0,1,1):True})
    early = responses.query("unit_id == 1 and start_ms == 1")
    hit = early[early.stim_electrode.eq(1)].iloc[0]
    assert (hit.hits, hit.eligible, hit.sham_hits, hit.sham_eligible) == (20,20,0,40)
    assert (hit.mean_latency_ms,hit.jitter_ms,hit.classification) == (2.,0.,"direct-like")
    assert not early[early.stim_electrode.eq(2)].supported.any()
    assert not responses.query("unit_id == 2").supported.any()
    assert len(trials.query("unit_id == 1 and start_ms == 1")) == 40
    assert a.evoked_responses(electrodes=[0]).q_value.isna().all()
    assert a.evoked_responses().classification.eq("unresolved").all()


def test_occupancy_missing_snippet_and_matched_methods(record):
    record.corrected_arms["median"]["1_0"][0,8,0] = np.nan
    a = cle.SortingAnalysis(record,artifact_removal="median")
    rates = a.psth([0], edges=[1,5])
    row = rates[rates.stim_electrode.eq(1)].iloc[0]
    assert row.eligible == row.hits == 19
    assert rates.query("source == 'sham'").eligible.item() == 40
    assert a.psth([0],edges=[1,5],pooled=True).query("source == 'stimulated'").probability.item() == .5
    record.corrected_sorting_results["eraasr"] = copy.deepcopy(a.tables)
    record.corrected_sorting_results["eraasr"][0][0]["unit_id"] *= 10
    record.corrected_arms["eraasr"] = record.corrected_arms["median"]
    other = cle.SortingAnalysis(record,artifact_removal="eraasr")
    paired = a.compare_methods(other)
    ax = a.plot_method_comparison(other, 1, 0, 0)
    assert len(ax.patches) == 4
    plt.close(ax.figure)
    assert paired.first_only.sum() == paired.second_only.sum() == 0
    assert (paired.both + paired.neither == paired.eligible).all()


def test_scope_validation_and_plots(record):
    a = cle.SortingAnalysis(record,artifact_removal="median")
    for fig in (a.plot_unit_waveforms(1,0,0,1), a.plot_psth(0).figure, a.plot_raster(1,0,0),a.plot_overview(),a.plot_latency(a.evoked_responses(),1,0),
                a.plot_waveform_review(1,0,0)):
        assert fig.axes
        plt.close(fig)
    record.corrected_sorting_results["median"][0][0].attrs["unit_scope"] = "different"
    with pytest.raises(ValueError,match="unit_scope"):
        cle.SortingAnalysis(record,artifact_removal="median")


def test_relay_jitter_window_boundaries_and_clip_end(record):
    table = record.corrected_sorting_results["median"][0][0]
    idx = table.unit_id.eq(1) & table.time_ms.eq(2)
    table.loc[idx, "time_ms"] = np.where(table.loc[idx, "trial"] % 2, 5., 9.)
    table.loc[idx, "sample"] = table.loc[idx, "time_ms"].astype(int) + 5
    analysis = cle.SortingAnalysis(record, artifact_removal="median")
    results = analysis.evoked_responses(reviewed={(1,0,0,1,5): True})
    peak = results.query("unit_id == 1 and stim_electrode == 1 and start_ms == 5").iloc[0]
    assert peak.hits == 20
    assert peak.mean_latency_ms == 7
    assert peak.jitter_ms == pytest.approx(np.std([5,9]*10,ddof=1))
    assert peak.classification == "relay-like"
    assert results.stop_ms.max() == 59


def test_method_disagreement_returns_repeat_ids_and_excludes_gaps(record):
    a = cle.SortingAnalysis(record, artifact_removal="median")
    record.corrected_sorting_results["eraasr"] = copy.deepcopy(a.tables)
    record.corrected_arms["eraasr"] = copy.deepcopy(record.corrected_arms["median"])
    table = record.corrected_sorting_results["eraasr"][0][0]
    table.loc[table.trial.eq(4) & table.unit_id.eq(1), "unit_id"] = pd.NA
    record.corrected_arms["eraasr"]["1_0"][0,7,0] = np.nan
    other = cle.SortingAnalysis(record, artifact_removal="eraasr")
    counts, repeats = a.compare_methods(other, [0], arms=[(1,0)], include_trials=True)
    first = counts.query("start_ms == 1").iloc[0]
    assert (first.eligible, first.both, first.first_only) == (19,18,1)
    assert repeats.query("start_ms == 1 and first_hit and not second_hit").trial.tolist() == [4]
    assert repeats.query("start_ms == 1 and trial == 0").first_hit.isna().all()


def test_flat_channel_has_no_detection_exposure(record):
    for channels in record.corrected_sorting_results["median"].values():
        channels[1].attrs["baseline_noise_uv"] = 0
    rates = cle.SortingAnalysis(record, artifact_removal="median").psth([1])
    assert rates.eligible.sum() == 0
    assert rates.probability.isna().all()


def test_blanking_drops_only_detections_inside_the_window(record):
    # Stim arm 1 has unit-1 spikes at 2 and 3 ms in every trial; blanking [3, 4.2) keeps only the 2 ms ones.
    saved = len(record.corrected_sorting_results["median"][0][0])
    full = cle.SortingAnalysis(record, artifact_removal="median").psth([0], edges=(1, 2, 3, 4, 5))
    blanked = cle.SortingAnalysis(record, artifact_removal="median",
                                  blank_ms=cle.sorting.ARTIFACT_BLANK_MS).psth([0], edges=(1, 2, 3, 4, 5))
    stim = lambda t: t[t.stim_electrode.eq(1)].set_index("start_ms").hits
    assert stim(full)[3.0] == 20 and stim(blanked)[3.0] == 0
    assert stim(full)[2.0] == stim(blanked)[2.0] == 20
    # The saved tables themselves are untouched.
    assert len(record.corrected_sorting_results["median"][0][0]) == saved
