import json

import numpy as np
import pytest

import cl1_explore as cle
from cl1_explore.io.recording import UV_PER_COUNT


@pytest.fixture
def pulses(tmp_path):
    arms = {}
    for key, signed in [("51_0", -2.5), ("51_1", -0.5), ("51_2", 2.5), ("51_3", 0.5), ("sham", 0)]:
        values = np.broadcast_to(np.array([10, 20, 30], dtype="<i2")[:, None, None], (3, 400, 64)).copy()
        values[:, :50:2, 0] -= 1
        values[:, 1:50:2, 0] += 1
        values[:, 75:95, 0] += int(signed * 40)
        if key == "sham":
            values[:, 110, 0] -= 30
        else:
            values[0, 110, 0] -= 30
        filename = f"{key}.bin"
        values.tofile(tmp_path / filename)
        arms[key] = {"file": filename, "n": len(values)}
    entry = {
        "id": "e1", "T": 400, "pre": 50, "fs": 25000, "arms": arms,
        "cfg": ["Negative-first 2.5 uA", "Negative-first 0.5 uA", "Positive-first 2.5 uA", "Positive-first 0.5 uA"],
        "weak": {"0": {"g": 1, "ratio": 5}, "2": {"g": 3, "ratio": 5}},
    }
    (tmp_path / "index.json").write_text(json.dumps({"recordings": [entry]}))
    return cle.CL1Recording("e1", tmp_path)


@pytest.mark.parametrize("mode, configs", [("median", [0, 1, 2, 3]), ("weak pulse", [0, 2]), ("four pulse", [0, 1, 2, 3])])
def test_templates_remove_signed_artifact_and_keep_trial_specific_spike(pulses, mode, configs):
    remover = cle.ArtifactRemover(pulses, mode=mode, n_jobs=2)
    with pytest.raises(ValueError, match="Run ArtifactRemover"):
        pulses.load_arm(51, artifact_removal=mode)
    assert remover.apply() is pulses
    assert set(pulses.corrected_arms[remover.mode]) == {f"51_{cfg}" for cfg in configs}
    for cfg in configs:
        raw = pulses.load_arm(51, cfg, microvolts=False)
        corrected = pulses.load_arm(51, cfg, microvolts=False, artifact_removal=mode)
        assert corrected.dtype == np.float32
        np.testing.assert_array_equal(corrected[:, :50], raw[:, :50])
        np.testing.assert_allclose(corrected[:, 80, 0], [10, 20, 30])
        np.testing.assert_allclose(corrected[:, 110, 0], [-20, 20, 30])
        np.testing.assert_allclose(pulses.load_arm(51, cfg, artifact_removal=mode), corrected * UV_PER_COUNT)
        corrected[:] = 0
        assert pulses.load_arm(51, cfg, microvolts=False, artifact_removal=mode)[0, 80, 0] == 10
    np.testing.assert_array_equal(pulses.load_arm(sham=True, artifact_removal=mode), pulses.load_arm(sham=True))


def test_weak_and_four_pulse_require_matching_metadata(pulses):
    with pytest.raises(ValueError, match="No eligible arms"):
        cle.ArtifactRemover(pulses, mode="weak_pulse").apply(subset=[1])
    pulses.recording()["cfg"][2] = "2.5 uA"
    with pytest.raises(ValueError, match="both polarity labels"):
        cle.ArtifactRemover(pulses, mode="four_pulse").apply()
    pulses.recording().pop("weak")
    with pytest.raises(ValueError, match="No eligible arms"):
        cle.ArtifactRemover(pulses, mode="weak_pulse").apply()


def test_polynomial_matches_spikelab_and_keeps_blanked_samples_missing(pulses):
    from spikelab.spike_sorting.stim_sorting.artifact_removal import remove_stim_artifacts

    raw = pulses.load_arm(51, microvolts=False, from_cache=False)
    raw[0, 50:55, 0] = -32768
    raw.tofile(pulses.data_root / "51_0.bin")
    remover = cle.ArtifactRemover(pulses, mode="SpikeLab polynomial", artifact_window_ms=2)
    remover.apply(subset=[0])
    corrected = pulses.load_arm(51, microvolts=False, artifact_removal="polynomial")
    for original, actual in zip(raw, corrected):
        expected, blanked = remove_stim_artifacts(
            original.T.astype(np.float32), np.array([2.0]), 25000,
            artifact_window_ms=2, saturation_threshold=32767,
        )
        assert np.array_equal(np.isnan(actual), blanked.T)
        np.testing.assert_allclose(actual[~blanked.T], expected.T[~blanked.T])
    assert np.isnan(corrected[0, 50:55, 0]).all()
    cle.ArtifactRemover(pulses, mode="polynomial", artifact_window_ms=3).apply(subset=[2])
    assert set(pulses.corrected_arms["polynomial"]) == {"51_2"}


def test_corrected_data_drives_plots_and_sorting_and_survives_snapshot(pulses, monkeypatch):
    from matplotlib import pyplot as plt

    monkeypatch.setattr("cl1_explore.sorting.sorter.MIN_SNIPPETS", 1)

    def cluster(waveforms, frames, *args, **kwargs):
        assert not np.isnan(waveforms).any()
        return {frame: 1 for frame in frames}

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", cluster)
    with pytest.raises(ValueError, match="Run ArtifactRemover"):
        pulses.plot_trial(0, 0, stim_electrode=51, artifact_removal="median")
    with pytest.raises(ValueError, match="Run ArtifactRemover"):
        pulses.plot_spikes(0, 0, stim_electrode=51, artifact_removal="median", bandpass_hz=None)
    with pytest.raises(ValueError, match="Run ArtifactRemover"):
        pulses.plot_sorted_spikes(0, artifact_removal="median")

    raw = cle.Sorter(pulses, subset=[0], bandpass_hz=None).sort()[0][0]
    remover = cle.ArtifactRemover(pulses, mode="median")
    corrected = cle.Sorter(pulses, subset=[0, "sham"], artifact_removal=remover, bandpass_hz=None).sort()[0][0]
    assert len(raw) > len(corrected)
    assert corrected["sample"].tolist() == [110]
    assert pulses.sorting_results[0][0] is raw
    assert pulses.sorting_results["sham"][0].attrs["artifact_removal"] == "none"
    assert pulses.corrected_sorting_results["median"][0][0] is corrected

    trace = pulses.plot_trial(0, 0, stim_electrode=51, artifact_removal="median")
    peaks = pulses.plot_spikes(0, 0, stim_electrode=51, artifact_removal="median", bandpass_hz=None)
    units = pulses.plot_sorted_spikes(0, artifact_removal="median")
    try:
        np.testing.assert_allclose(trace.lines[0].get_ydata()[80], 10 * UV_PER_COUNT)
        assert len(peaks.lines) == 1
        assert len(units.axes) == 1
        np.testing.assert_allclose(units.axes[0].lines[0].get_ydata()[25], -30 * UV_PER_COUNT)
    finally:
        plt.close(trace.figure)
        plt.close(peaks.figure)
        plt.close(units)

    restored = cle.CL1Recording.load(pulses.save(pulses.data_root / "corrected.snapshot"))
    np.testing.assert_array_equal(restored.load_arm(51, artifact_removal="median"), pulses.load_arm(51, artifact_removal="median"))
    assert restored.corrected_sorting_results["median"][0][0]["sample"].tolist() == [110]
    remover.apply(subset=[0], overwrite=True)
    assert 0 not in pulses.corrected_sorting_results["median"]
    assert not any("corrected_median" in column for column in pulses.summary)


def test_sorter_excludes_a_waveform_that_overlaps_polynomial_blanking(pulses, monkeypatch):
    from spikelab.spike_sorting.stim_sorting import artifact_removal

    def blank(traces, *args, **kwargs):
        mask = np.zeros(traces.shape, dtype=bool)
        mask[0, 109] = True  # The candidate peak at sample 110 is still visible.
        return traces, mask

    monkeypatch.setattr(artifact_removal, "remove_stim_artifacts", blank)
    remover = cle.ArtifactRemover(pulses, mode="polynomial")
    events = cle.Sorter(pulses, subset=[0], artifact_removal=remover, bandpass_hz=None).sort()[0][0]
    assert 110 not in events["sample"].to_numpy()


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_leave_one_out_median_matches_independent_fits(n):
    from cl1_explore.artifact_removal.validation import _leave_one_out_median

    values = np.random.default_rng(4).integers(-2, 3, size=(n, 6, 3)).astype(np.float32)
    expected = np.stack([np.median(np.delete(values, i, axis=0), axis=0) for i in range(n)])
    np.testing.assert_array_equal(_leave_one_out_median(values), expected)


@pytest.mark.parametrize("mode", ["median", "weak_pulse", "four_pulse"])
def test_cross_validation_injects_at_unoccupied_positions_and_saves_rows(pulses, mode):
    remover = cle.ArtifactRemover(pulses, mode=mode, n_jobs=2)
    waveform = remover.synthetic_waveform(51, 0, 0, min_waveforms=3, amplitude_uv=10, bandpass_hz=None)
    assert waveform.shape == (51,)
    assert waveform[25] == pytest.approx(-10)

    prefix, rows = remover.cross_validate(
        subset=[0], stim_electrodes=[51], listening_electrodes=[0, 1],
        positions_ms=[2.4, 4], min_waveforms=3, amplitude_uv=10, bandpass_hz=None,
    )
    first = rows.query("trial == 0 and electrode == 0").iloc[0]
    assert first["template_source"] == "sham"
    assert first["excluded_positions_ms"] == (2.4,)
    assert first["control_crossing_positions_ms"] == (2.4,)
    assert first["attempted_positions_ms"] == (4.0,)
    assert first["detected_spikes_ms"] == ((4.0, 4.0),)
    assert first["synthetic_detection_rate"] == 1
    assert first["control_crossing_rate"] == 0.5
    silent = rows.query("electrode == 1").iloc[0]
    assert rows.query("electrode == 1")["template_source"].isna().all()
    assert np.isnan(silent["synthetic_detection_rate"])
    assert pulses.summary.at[0, f"{prefix}_excluded_positions_ms"] == (2.4,)
    assert pulses.summary.at[0, f"{prefix}_synthetic_detection_rate"] == 1
    assert not pulses.corrected_arms
    if mode == "median":
        restored = cle.CL1Recording.load(pulses.save(pulses.data_root / "validation.pkl"))
        assert restored.summary.at[0, f"{prefix}_detected_spikes_ms"] == ((4.0, 4.0),)
        assert restored.summary.attrs["artifact_cross_validation"][prefix]["amplitude_uv"] == 10

    prefix, injected = remover.cross_validate(
        subset=[0], stim_electrodes=[51], listening_electrodes=[0, 1],
        positions_ms=[2.4, 4], min_waveforms=3, amplitude_uv=10, bandpass_hz=None,
        inject_at_control_crossings=True,
    )
    first = injected.query("trial == 0 and electrode == 0").iloc[0]
    assert first["attempted_positions_ms"] == (2.4, 4.0)
    assert first["control_crossing_positions_ms"] == (2.4,)
    assert first["excluded_positions_ms"] == ()
    assert first["detected_spikes_ms"] == ((2.4, 2.4), (4.0, 4.0))
    assert first["control_crossing_rate"] == 0.5
    assert injected.query("electrode == 1")["attempted_positions_ms"].map(len).eq(0).all()
    assert pulses.summary.attrs["artifact_cross_validation"][prefix]["inject_at_control_crossings"]


def test_template_fallback_excludes_the_held_out_trial(pulses, monkeypatch):
    # Leave sham with measurable noise and no crossings. In the stimulated arm,
    # put two late candidate waveforms in just one repeat.
    sham = pulses.load_arm(sham=True, microvolts=False, from_cache=False)
    sham[:, 110, 0] = [10, 20, 30]
    sham.tofile(pulses.data_root / "sham.bin")
    raw = pulses.load_arm(51, microvolts=False, from_cache=False)
    raw[0, [240, 280], 0] -= 30
    raw.tofile(pulses.data_root / "51_0.bin")
    monkeypatch.setattr(cle.ArtifactRemover, "_polynomial", lambda self, traces: None)
    remover = cle.ArtifactRemover(pulses, mode="median")
    assert remover.synthetic_waveform(51, 0, 0, min_waveforms=2, held_out_trial=0) is None
    assert remover.synthetic_waveform(51, 0, 0, min_waveforms=2, held_out_trial=1)[25] < 0
    _, rows = remover.cross_validate(subset=[0], listening_electrodes=[0], min_waveforms=2)
    assert rows["template_source"].fillna("missing").tolist() == ["missing", "polynomial", "polynomial"]
    assert np.isnan(rows.iloc[0]["synthetic_detection_rate"])


def test_polynomial_refits_raw_injected_traces_without_template_folds(pulses, monkeypatch):
    calls = []

    def polynomial(self, traces):
        calls.append(traces.copy())
        traces[:, 75:95, 0] += 100

    monkeypatch.setattr(cle.ArtifactRemover, "_polynomial", polynomial)
    remover = cle.ArtifactRemover(pulses, mode="polynomial")
    prefix, rows = remover.cross_validate(subset=[0], listening_electrodes=[0], positions_ms=[4], min_waveforms=3)
    assert len(calls) == 2  # A single control and injected pass, each with all three trials.
    np.testing.assert_array_equal(calls[0][:, 80], calls[1][:, 80])
    np.testing.assert_allclose(calls[0][:, 150, 0] - calls[1][:, 150, 0], 30)
    assert rows["synthetic_detection_rate"].eq(1).all()
    assert pulses.summary.attrs["artifact_cross_validation"][prefix]["positions_ms"] == (4,)


def test_plot_trials_overlays_selected_repeats_and_averages_available_samples(pulses):
    from matplotlib import pyplot as plt

    with pytest.raises(ValueError, match="Run ArtifactRemover"):
        pulses.plot_trials(0, stim_electrode=51, artifact_removal="median")
    with pytest.raises(IndexError, match="trial"):
        pulses.plot_trials(0, stim_electrode=51, trials=[3])
    with pytest.raises(ValueError, match="unique"):
        pulses.plot_trials(0, stim_electrode=51, trials=[0, 0])

    cle.ArtifactRemover(pulses, mode="median").apply(subset=[0])
    corrected = pulses.corrected_arms["median"]["51_0"]
    corrected[0, 80, 0] = np.nan
    corrected[:, 81, 0] = np.nan
    fig, (raw_ax, corrected_ax, sham_ax) = plt.subplots(1, 3)
    try:
        assert pulses.plot_trials(0, stim_electrode=51, full_scale=True, ax=raw_ax) is raw_ax
        raw = pulses.load_arm(51)[:, :, 0]
        assert len(raw_ax.collections[0].get_segments()) == 3
        np.testing.assert_allclose(raw_ax.lines[0].get_ydata(), raw.mean(axis=0), atol=1e-5)
        np.testing.assert_array_equal(raw_ax.lines[0].get_xdata(), pulses.time_ms())

        pulses.plot_trials(0, stim_electrode=51, trials=[0, 2], artifact_removal="median", ax=corrected_ax)
        assert len(corrected_ax.collections[0].get_segments()) == 2
        mean = corrected_ax.lines[0].get_ydata()
        assert mean[80] == pytest.approx(30 * UV_PER_COUNT)
        assert np.isnan(mean[81])
        assert mean[110] == pytest.approx(5 * UV_PER_COUNT)

        pulses.plot_trials(0, sham=True, show_threshold=True, ax=sham_ax)
        assert len(sham_ax.lines) == 4
        assert sham_ax.lines[1].get_label() == "Sham alignment"
    finally:
        plt.close(fig)


def test_bandpass_validation_uses_filtered_noise_for_templates_and_detection(pulses, monkeypatch):
    from cl1_explore.artifact_removal import validation
    from cl1_explore.filters import SPIKE_BAND_HZ, SpikeBandpass
    from cl1_explore.io.recording import _baseline_statistics

    remover = cle.ArtifactRemover(pulses, mode="median")
    options = dict(subset=[0], listening_electrodes=[0], min_waveforms=3, amplitude_uv=10,
                   inject_at_control_crossings=True)
    broadband, original = remover.cross_validate(**options, bandpass_hz=None)
    sham = pulses.load_arm(sham=True, microvolts=False)[:, :, :1]
    filtered_sham = SpikeBandpass(25000).apply(sham, axis=1)
    _, noise = _baseline_statistics(filtered_sham[:, :50].copy())
    detect = validation._threshold_event_times
    template_calls = []

    def check_detector(traces, offsets, sigma, *args, **kwargs):
        if kwargs["window"] is None:
            np.testing.assert_allclose(traces, filtered_sham)
            np.testing.assert_allclose(sigma, noise)
            template_calls.append(1)
        return detect(traces, offsets, sigma, *args, **kwargs)

    monkeypatch.setattr(validation, "_threshold_event_times", check_detector)
    prefix, filtered = remover.cross_validate(**options)
    assert template_calls == [1]
    assert prefix != broadband
    assert f"{broadband}_synthetic_detection_rate" in pulses.summary
    settings = pulses.summary.attrs["artifact_cross_validation"][prefix]
    assert settings["bandpass_hz"] == settings["template_detection_bandpass_hz"] == SPIKE_BAND_HZ
    np.testing.assert_allclose(filtered["injected_amplitude_uv"], original["injected_amplitude_uv"])
    np.testing.assert_allclose(filtered["detection_threshold_uv"], noise[0] * 4 * UV_PER_COUNT)
    assert filtered["attempted_positions_ms"].map(len).eq(5).all()
    assert filtered["synthetic_detection_rate"].gt(0).all()


def test_corrected_spike_plot_uses_filtered_noise_with_an_old_broadband_summary(pulses):
    from matplotlib import pyplot as plt

    from cl1_explore.filters import SPIKE_BAND_HZ, SpikeBandpass
    from cl1_explore.io.recording import _baseline_statistics, _threshold_event_times

    pulses.calc_summary(bandpass_hz=None)
    cle.ArtifactRemover(pulses, mode="median").apply()
    bandpass = SpikeBandpass(25000)
    sham = pulses.load_arm(sham=True, microvolts=False)[:, :, :1]
    _, noise = _baseline_statistics(bandpass.apply(sham, axis=1)[:, :50].copy())
    corrected = pulses.load_arm(51, artifact_removal="median", microvolts=False)[:, :, :1]
    filtered = bandpass.apply(corrected, axis=1)
    expected = _threshold_event_times(filtered, np.zeros((3, 1)), noise, pulses.time_ms(), 12, window=None)
    ax = pulses.plot_spikes(None, 0, stim_electrode=51, artifact_removal="median")
    try:
        rows = pulses.summary.query("stim_electrode == 51 and cfg == 0 and electrode == 0")
        assert rows["threshold_event_times_ms_corrected_median_4.0x_both_full_clip_bp300.0-6000.0Hz"].tolist() == expected
    finally:
        plt.close(ax.figure)
    pulses.calc_summary()
    assert pulses.summary.attrs["bandpass_hz"] == SPIKE_BAND_HZ
    np.testing.assert_allclose(pulses.summary.loc[pulses.summary.electrode.eq(0), "baseline_noise_uv"], noise[0] * UV_PER_COUNT)
