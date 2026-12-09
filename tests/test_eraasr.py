import json

import numpy as np
import pytest

import cl1_explore as cle
from cl1_explore.artifact_removal.eraasr import _channel_weights, clean_arm


def _signals():
    raw = np.broadcast_to(np.arange(4)[:, None, None] + [10, 20, 30, 40], (4, 24, 4)).copy()
    artifact = np.array([-300, -150, 50, 0])
    raw[:, 4:8, :] += artifact[None, :, None] * [3, 1, 2, 0]
    return raw


def _clean(raw, *, trial_rank=2, targets=(0,), keep_projections=False, exclusions=None):
    return clean_arm(
        raw, pre=4, fs=1000, stim_electrode=3, channel_rank=4, trial_rank=trial_rank,
        window_ms=(0, 12), exclusions=exclusions or {}, usable_channels=np.ones(4, dtype=bool),
        targets=np.array(targets), keep_projections=keep_projections,
    )


@pytest.mark.parametrize("clipped", [False, True])
def test_channel_pcr_matches_svd_and_direct_least_squares(clipped):
    rng = np.random.default_rng(8)
    predictors = rng.normal(size=(80, 4))
    target = predictors @ np.array([0.5, -2, 0.1, 1])
    training = np.column_stack((target, predictors))
    keep = np.arange(1, 5)
    valid = np.ones(len(training), dtype=bool)
    if clipped:
        valid[[1, 26]] = False
    _, _, axes = np.linalg.svd(predictors - predictors.mean(axis=0), full_matrices=False)
    basis = axes[:2].T
    scores = predictors @ basis
    expected = scores @ np.linalg.lstsq(scores[valid], target[valid], rcond=None)[0]
    weights = _channel_weights(training, training.T @ training, training.sum(axis=0), 0, keep, valid, 2)
    np.testing.assert_allclose(predictors @ weights, expected, atol=1e-10)


def test_channel_only_keeps_target_only_event_and_does_not_fit_held_out_voltage():
    raw = _signals()
    raw[0, 9, 0] -= 120
    raw[:, 10, 3] -= 400  # Stim electrode is unavailable as a predictor.
    corrected = _clean(raw, trial_rank=0).traces[..., 0]
    np.testing.assert_array_equal(corrected[:, :4], raw[:, :4, 0])
    np.testing.assert_array_equal(corrected[:, 16:], raw[:, 16:, 0])
    np.testing.assert_allclose(corrected[0, 4:8], 10, atol=1e-5)
    assert corrected[0, 9] == pytest.approx(-110)
    changed = raw.copy()
    changed[0, 5, 0] -= 600
    alternate = _clean(changed, trial_rank=0).traces[..., 0]
    expected = np.zeros(24)
    expected[5] = -600
    np.testing.assert_allclose(alternate[0] - corrected[0], expected, atol=1e-5)


def test_channel_neighborhood_exclusion_applies_before_pca():
    raw = _signals()
    raw[:, 9, :2] += [-120, -60]
    using_neighbor = _clean(raw, trial_rank=0).traces[0, 9, 0]
    omitting_neighbor = _clean(raw, trial_rank=0, exclusions={0: (1,)}).traces[0, 9, 0]
    assert using_neighbor == pytest.approx(10)
    assert omitting_neighbor == pytest.approx(-110)


@pytest.mark.filterwarnings("ignore:ERAASR arm .* skipped .* fits:RuntimeWarning")
def test_temporal_stage_attenuates_time_locked_activity_and_projects_isolated_injections():
    raw = _signals()
    raw[:, 9, 0] -= 120
    spatial = _clean(raw, trial_rank=0, targets=(0, 1)).traces
    fitted = _clean(raw, targets=(0, 1), keep_projections=True)
    assert abs(fitted.traces[0, 9, 0] - 10) < abs(spatial[0, 9, 0] - 10) / 3

    window = slice(8, 11)
    additions = np.array([[[0, 0], [-20, -70], [0, 0]]], dtype=np.float32)
    injected = fitted.injected(fitted.traces, np.array([0]), np.array([0, 1]),
                               np.array([[True, True]]), window, additions)
    for channel in (0, 1):
        isolated = raw.copy()
        isolated[0, window, channel] += additions[0, :, channel].astype(int)
        expected = _clean(isolated, targets=(channel,)).traces[0, :, 0]
        np.testing.assert_allclose(injected[0, :, channel], expected, atol=1e-5)


def test_rail_mask_and_rank_deficiency_remain_explicit():
    raw = _signals()
    raw[0, 5, 0] = -32768
    raw[0, 6, 1] = 32767
    result = _clean(raw, trial_rank=0).traces[..., 0]
    assert np.isnan(result[0, 5:7]).all()
    assert np.isfinite(result[1:]).all()

    raw[:, 4:16] = raw[:, :1]
    with pytest.warns(RuntimeWarning, match="insufficient usable data or rank"):
        corrected = _clean(raw).traces
    np.testing.assert_array_equal(corrected[..., 0], raw[..., 0])


@pytest.mark.filterwarnings("ignore:ERAASR arm .* skipped .* fits:RuntimeWarning")
def test_eraasr_recording_interfaces(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt

    raw = np.zeros((4, 1700, 64), dtype="<i2")
    raw[:, :125:2, :3] = 2
    raw[:, 1:125:2, :3] = -2
    raw[:, 124, :3] = 0
    sham = raw.copy()
    sham[:, 430, 0] = -100
    raw[:, 130:135, :3] += np.array([-400, -300, -200, -100, -40])[None, :, None] * [2, 1, 3]
    raw[:, 650:655, :3] += np.array([40, 100, 200, 300, 400])[None, :, None] * [2, 1, 3]
    raw[0, 270, 0] -= 130
    raw.tofile(tmp_path / "stim.bin")
    sham.tofile(tmp_path / "sham.bin")
    entry = {
        "id": "e1", "T": raw.shape[1], "pre": 125, "fs": 25000,
        "arms": {"51_0": {"file": "stim.bin", "n": 4}, "sham": {"file": "sham.bin", "n": 4}},
    }
    (tmp_path / "index.json").write_text(json.dumps({"recordings": [entry]}))
    rec = cle.CL1Recording("e1", tmp_path)
    cle.ArtifactRemover(rec, mode="eraasr", eraasr_window_ms=(0, 10)).apply()
    short = rec.load_arm(51, microvolts=False, artifact_removal="eraasr")
    np.testing.assert_array_equal(short[:, 375:], raw[:, 375:])
    remover = cle.ArtifactRemover(rec, mode="eraasr")
    remover.apply()
    assert set(rec.corrected_arms["eraasr"]) == {"51_0"}
    cleaned = rec.load_arm(51, microvolts=False, artifact_removal="eraasr")
    np.testing.assert_array_equal(cleaned[:, :125], raw[:, :125])
    np.testing.assert_array_equal(cleaned[:, 1625:], raw[:, 1625:])
    assert np.max(abs(cleaned[:, 650:655, :3])) < 10
    np.testing.assert_array_equal(rec.load_arm(sham=True, microvolts=False, artifact_removal="eraasr"), sham)
    assert np.max(abs(cleaned[:, 130:135, :3])) < 10
    ax = rec.plot_trials(0, stim_electrode=51, artifact_removal="eraasr")
    try:
        assert len(ax.collections[0].get_segments()) == 4
    finally:
        plt.close(ax.figure)

    monkeypatch.setattr("cl1_explore.sorting.sorter.MIN_SNIPPETS", 1)
    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda waveforms, frames, *a, **k: dict.fromkeys(frames, 1))
    sorted_rows = cle.Sorter(rec, artifact_removal="eraasr", subset=[0], bandpass_hz=None).sort()[0][0]
    assert sorted_rows["sample"].tolist() == [270]
    for trial_rank in (2, 0):
        model = cle.ArtifactRemover(rec, mode="eraasr", eraasr_trial_rank=trial_rank)
        prefix, rows = model.cross_validate(subset=[0], listening_electrodes=[0], min_waveforms=3, amplitude_uv=30, bandpass_hz=None)
        assert len(rows) == 4 and rows["synthetic_detection_rate"].eq(1).all()
        assert rec.summary.attrs["artifact_cross_validation"][prefix]["eraasr_trial_rank"] == trial_rank
        model.cross_validate(subset=[0], listening_electrodes=[0], min_waveforms=3, amplitude_uv=30, bandpass_hz=None)
        assert rec.summary[f"{prefix}_synthetic_detection_rate"].notna().sum() == 4
    assert {"cv_eraasr_4.0x", "cv_eraasr_channel_only_4.0x"} <= rec.summary.attrs["artifact_cross_validation"].keys()

    restored = cle.CL1Recording.load(rec.save(tmp_path / "eraasr.snapshot"))
    np.testing.assert_array_equal(restored.load_arm(51, microvolts=False, artifact_removal="eraasr"), cleaned)
    assert restored.artifact_parameters["eraasr"]["eraasr_channel_rank"] == 4
    assert restored.artifact_parameters["eraasr"]["eraasr_window_ms"] == (0.0, 60.0)
