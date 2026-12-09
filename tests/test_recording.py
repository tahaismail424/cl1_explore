import json

import numpy as np
import pandas as pd
import pytest

import cl1_explore as cle


@pytest.fixture
def example(tmp_path):
    directory = tmp_path / "e1"
    directory.mkdir()
    counts = np.arange(-384, 384, dtype="<i2").reshape(3, 4, 64)
    counts[:2].tofile(directory / "c51_g2.bin")
    counts[2:].tofile(directory / "sham.bin")
    entry = {
        "id": "e1",
        "T": 4,
        "pre": 1,
        "fs": 25000,
        "arms": {
            "51_2": {"file": "e1/c51_g2.bin", "n": 2},
            "sham": {"file": "e1/sham.bin", "n": 1},
        },
    }
    index = {
        "recordings": [
            entry,
            {"id": "cf", "arms": {"sham": {"file": "cf/missing.bin", "n": 1}}},
        ]
    }
    (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return cle.CL1Recording("e1", tmp_path), counts, index


def test_metadata_is_scoped_to_selected_recording(example):
    recording, _, index = example
    assert recording.index() == index
    assert recording.recording() == index["recordings"][0]
    assert recording.list_arms() == {"51_2": 2, "sham": 1}


def test_unknown_recording(example):
    recording, _, _ = example
    with pytest.raises(KeyError, match="hv1"):
        cle.CL1Recording("hv1", recording.data_root)


def test_load_arm_counts_and_voltage(example):
    recording, counts, _ = example
    raw = recording.load_arm(51, cfg=2, microvolts=False)
    voltage = recording.load_arm(51, cfg=2)
    assert raw.dtype == np.dtype("<i2")
    assert voltage.dtype == np.float32
    np.testing.assert_array_equal(raw, counts[:2])
    np.testing.assert_allclose(voltage, counts[:2] * 0.195)


def test_load_sham(example):
    recording, counts, _ = example
    np.testing.assert_array_equal(
        recording.load_arm(sham=True, microvolts=False), counts[2:]
    )


def test_invalid_arm_selection(example):
    recording, _, _ = example
    with pytest.raises(ValueError, match="stimulating electrode"):
        recording.load_arm()
    with pytest.raises(KeyError, match="51_0"):
        recording.load_arm(51)


def test_time_ms(example):
    recording, _, _ = example
    np.testing.assert_allclose(recording.time_ms(), [-0.04, 0, 0.04, 0.08])


def test_verify_ignores_other_recordings(example, capsys):
    recording, _, _ = example
    assert recording.verify()
    assert "2 files checked, 0 problems" in capsys.readouterr().out


def test_verify_reports_missing_and_wrong_size_files(example, capsys):
    recording, _, _ = example
    (recording.data_root / "e1/c51_g2.bin").unlink()
    (recording.data_root / "e1/sham.bin").write_bytes(b"\x00\x00")
    assert not recording.verify()
    output = capsys.readouterr().out
    assert "MISSING" in output
    assert "WRONG SIZE" in output
    assert "2 files checked, 2 problems" in output


@pytest.mark.parametrize(
    ("recording_id", "current_ua", "phase_order", "expected"),
    [
        ("e1", 2.5, "negative-first", 0),
        ("e1", 0.5, "negative-first", 1),
        ("e1", 2.5, "Positive-first", 2),
        ("e1", 0.5, "positive-first", 3),
        ("hv1", 3, None, 0),
        ("hv1", 4, None, 1),
        ("hv1", 5, None, 2),
        ("hv1", 6, None, 3),
        ("hv2", 7, None, 0),
        ("hv2", 8, None, 1),
        ("hv2", 9, None, 2),
        ("cf", 8, None, 0),
        ("cf", 3, None, 1),
        ("cf", 2.5, None, 2),
    ],
)
def test_find_config(recording_id, current_ua, phase_order, expected):
    recording = cle.CL1Recording(recording_id)
    assert recording.find_config(current_ua, phase_order) == expected


@pytest.mark.parametrize(
    ("recording_id", "current_ua", "phase_order", "message"),
    [
        ("e1", 2.5, None, "Multiple configurations"),
        ("e1", 2.5, "positive", "phase_order must be"),
        ("hv1", 3, "negative-first", "No configuration"),
        ("hv2", 10, None, "No configuration"),
        ("cf", 59, None, "No configuration"),
        ("cf", 200, None, "No configuration"),
    ],
)
def test_find_config_rejects_invalid_queries(recording_id, current_ua, phase_order, message):
    with pytest.raises(ValueError, match=message):
        cle.CL1Recording(recording_id).find_config(current_ua, phase_order)


def test_load_arm_caches_lazily(example):
    recording, counts, _ = example
    recording.load_arm(51, cfg=2)
    (recording.data_root / "e1/c51_g2.bin").unlink()
    (recording.data_root / "e1/sham.bin").unlink()

    raw = recording.load_arm(51, cfg=2, microvolts=False)
    np.testing.assert_array_equal(raw, counts[:2])
    raw[:] = 0
    np.testing.assert_array_equal(
        recording.load_arm(51, cfg=2, microvolts=False), counts[:2]
    )
    with pytest.raises(FileNotFoundError):
        recording.load_arm(sham=True)


def test_cache_data_loads_all_arms(example):
    recording, counts, _ = example
    recording.cache_data()
    (recording.data_root / "e1/c51_g2.bin").unlink()
    (recording.data_root / "e1/sham.bin").unlink()
    recording.cache_data()

    np.testing.assert_array_equal(
        recording.load_arm(51, cfg=2, microvolts=False), counts[:2]
    )
    np.testing.assert_array_equal(
        recording.load_arm(sham=True, microvolts=False), counts[2:]
    )


def test_disk_bypass_leaves_existing_cache_intact(example):
    recording, counts, _ = example
    original = recording.load_arm(51, cfg=2)
    updated = counts[:2] + 1
    updated.tofile(recording.data_root / "e1/c51_g2.bin")

    np.testing.assert_array_equal(
        recording.load_arm(51, cfg=2, microvolts=False, from_cache=False), updated
    )
    np.testing.assert_array_equal(recording.load_arm(51, cfg=2), original)


def test_disk_bypass_does_not_populate_cache(example):
    recording, _, _ = example
    recording.load_arm(sham=True, from_cache=False)
    (recording.data_root / "e1/sham.bin").unlink()
    with pytest.raises(FileNotFoundError):
        recording.load_arm(sham=True)


def test_calc_summary_voltage_stats_for_every_trial_and_listening_electrode(example):
    recording, counts, _ = example
    assert recording.summary is None

    recording.calc_summary()
    summary = recording.summary
    row_keys = ["sham", "stim_electrode", "electrode", "cfg", "trial"]
    assert list(summary.columns) == [
        *row_keys, "mean", "min_uv", "max_uv", "baseline_noise_uv",
        "num_threshold_events", "threshold_event_times_ms",
    ]
    assert len(summary) == 3 * 64
    assert not summary.duplicated(subset=row_keys).any()

    pulse = summary.loc[~summary["sham"]]
    assert pulse["stim_electrode"].eq(51).all()
    assert pulse["cfg"].eq(2).all()
    sham = summary.loc[summary["sham"]]
    assert sham["stim_electrode"].isna().all()
    assert sham["cfg"].isna().all()
    assert sham["trial"].eq(0).all()
    for column, reduce in [("mean", np.mean), ("min_uv", np.min), ("max_uv", np.max)]:
        pulse_values = pulse.pivot(index="trial", columns="electrode", values=column)
        assert list(pulse_values.index) == [0, 1]
        assert list(pulse_values.columns) == list(range(64))
        np.testing.assert_allclose(pulse_values, reduce(counts[:2], axis=1) * 0.195)
        np.testing.assert_allclose(
            sham.set_index("electrode")[column].sort_index(),
            reduce(counts[2], axis=0) * 0.195,
        )

    recording.calc_summary()
    assert recording.summary.equals(summary)


def test_calc_summary_pools_noise_and_records_threshold_peak_times(example):
    original, _, index = example
    entry = index["recordings"][0]
    entry.update(T=312, pre=126)
    counts = np.zeros((3, 312, 64), dtype="<i2")
    for repeat, (offset, spread) in enumerate([(20, 1), (-50, 2), (100, 3)]):
        counts[repeat, :, :2] = offset
        counts[repeat, :126:2, :2] -= [spread, 2 * spread]
        counts[repeat, 1:126:2, :2] += [spread, 2 * spread]

    # An excursion crossing 1 ms still peaks outside the window.
    counts[0, 150:153, 0] += [-40, -30, -32]
    counts[0, 159, 0] += 20
    counts[0, 176, 0] += 15
    counts[0, 184, 0] -= 13
    counts[0, 251, 0] += 13
    counts[0, 270, 0] -= 30
    counts[0, 176, 1] += 20
    counts[1, 151:153, 0] += [21, 18]
    counts[2, 226, 0] -= 25
    counts[2, 226, 2] -= 100
    counts[:2].tofile(original.data_root / "e1/c51_g2.bin")
    counts[2:].tofile(original.data_root / "e1/sham.bin")
    (original.data_root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    recording = cle.CL1Recording("e1", original.data_root)

    recording.calc_summary(bandpass_hz=None)
    summary = recording.summary.set_index(["sham", "trial", "electrode"])
    for electrode, spread in [(0, 2), (1, 4), (2, 0)]:
        np.testing.assert_allclose(
            summary.xs(electrode, level="electrode")["baseline_noise_uv"],
            spread * 0.195 / 0.6745,
        )

    expected_events = {
        (False, 0, 0): (2.0, 5.0),
        (False, 0, 1): (),
        (False, 1, 0): (1.0,),
        (True, 0, 0): (4.0,),
    }
    for row, times in expected_events.items():
        assert summary.at[row, "threshold_event_times_ms"] == times
        assert summary.at[row, "num_threshold_events"] == len(times)
    assert pd.isna(summary.at[(True, 0, 2), "num_threshold_events"])
    assert summary.at[(True, 0, 2), "threshold_event_times_ms"] == ()


def test_plot_trial_uses_raw_voltage_and_detector_thresholds(example):
    from matplotlib import pyplot as plt

    recording, counts, _ = example
    recording.recording()["pre"] = 3
    figure, axes = plt.subplots(1, 2)
    try:
        ax = recording.plot_trial(trial=1, listening_electrode=9, stim_electrode=51, cfg=2,
                                  ax=axes[0])
        assert ax is axes[0]
        assert recording.summary is None
        trace, alignment, positive, negative = ax.lines
        np.testing.assert_allclose(trace.get_ydata(), counts[1, :, 9] * 0.195)
        np.testing.assert_array_equal(trace.get_xdata(), recording.time_ms())
        np.testing.assert_array_equal(alignment.get_xdata(), [0, 0])
        baseline_uv = np.median(counts[1, :3, 9]) * 0.195
        threshold_uv = 4 * (64 * 0.195 / 0.6745)
        np.testing.assert_allclose(positive.get_ydata(), baseline_uv + threshold_uv)
        np.testing.assert_allclose(negative.get_ydata(), baseline_uv - threshold_uv)
        low, high = ax.get_ylim()
        assert low < baseline_uv - threshold_uv < baseline_uv + threshold_uv < high

        recording.calc_summary()
        ax = recording.plot_trial(trial=0, listening_electrode=9, sham=True, ax=axes[1])
        trace, alignment, positive, negative = ax.lines
        np.testing.assert_allclose(trace.get_ydata(), counts[2, :, 9] * 0.195)
        baseline_uv = np.median(counts[2, :3, 9]) * 0.195
        np.testing.assert_allclose(positive.get_ydata(), baseline_uv + threshold_uv)
        np.testing.assert_allclose(negative.get_ydata(), baseline_uv - threshold_uv)
        assert alignment.get_label() == "Sham alignment"
        with pytest.raises(IndexError, match="trial"):
            recording.plot_trial(trial=1, listening_electrode=9, sham=True)
        with pytest.raises(IndexError, match="listening_electrode"):
            recording.plot_trial(trial=0, listening_electrode=64, sham=True)
    finally:
        plt.close(figure)


def test_plot_trial_limits_stim_artifact_without_changing_trace(example):
    from matplotlib import pyplot as plt

    recording, counts, _ = example
    recording.recording()["fs"] = 200  # Sample times: -5, 0, 5, 10 ms.
    counts[0, :, 9] = [10, -25_000, 15_000, 15]
    counts[:2].tofile(recording.data_root / "e1/c51_g2.bin")
    figure, axes = plt.subplots(1, 3)
    try:
        zoomed = recording.plot_trial(0, 9, stim_electrode=51, cfg=2, ax=axes[0])
        full = recording.plot_trial(0, 9, stim_electrode=51, cfg=2, ax=axes[1], full_scale=True)
        sham = recording.plot_trial(0, 9, sham=True, ax=axes[2])

        trace = counts[0, :, 9] * 0.195
        np.testing.assert_allclose(zoomed.lines[0].get_ydata(), trace)
        low, high = zoomed.get_ylim()
        assert -10 < low < trace[0] < trace[-1] < high < 10
        low, high = full.get_ylim()
        assert low < trace.min() < trace.max() < high
        low, high = sham.get_ylim()
        sham_trace = sham.lines[0].get_ydata()
        assert low < sham_trace.min() < sham_trace.max() < high
    finally:
        plt.close(figure)


def test_plot_spikes_aligns_waveforms_and_stores_each_detection_setting(example):
    from matplotlib import pyplot as plt

    recording, _, _ = example
    recording.recording().update(T=190, pre=50)
    counts = np.full((3, 190, 64), 20, dtype="<i2")
    counts[:, :50:2, 0] -= 1
    counts[:, 1:50:2, 0] += 1
    counts[0, 74:77, 0] += [7, 8, 7]
    counts[0, 100, 0] -= 5
    counts[0, 125, 0] -= 12
    counts[0, -1, 0] += 9
    counts[1, :, 0] += 60
    counts[1, 150, 0] -= 18
    counts[:2].tofile(recording.data_root / "e1/c51_g2.bin")
    counts[2:].tofile(recording.data_root / "e1/sham.bin")

    figure, axes = plt.subplots(2, 4)
    default, early, below, above, sham, repeated, aggregate, cached = axes.ravel()
    pulse = dict(trial=0, listening_electrode=0, stim_electrode=51, cfg=2)
    try:
        assert recording.plot_spikes(bandpass_hz=None, **pulse, ax=default) is default
        recording.plot_spikes(bandpass_hz=None, **pulse, event_window_ms=(1, 5), ax=early)
        recording.plot_spikes(bandpass_hz=None, **pulse, threshold_multiplier=3.25, polarity="below", ax=below)
        recording.plot_spikes(bandpass_hz=None, **pulse, polarity="above", ax=above)
        recording.plot_spikes(bandpass_hz=None, trial=0, listening_electrode=0, sham=True, ax=sham)
        recording.plot_spikes(bandpass_hz=None, **pulse, threshold_multiplier=3.25, polarity="below", ax=repeated)

        assert len(default.lines) == 3
        assert len(early.lines) == len(below.lines) == len(above.lines) == len(repeated.lines) == 2
        assert len(sham.lines) == 0
        assert sham.texts[0].get_text() == "No threshold events"
        first = default.lines[0]
        np.testing.assert_allclose(first.get_xdata(), np.arange(-25, 26) / 25)
        np.testing.assert_allclose(first.get_ydata(), (counts[0, 50:101, 0] - 20) * 0.195)
        assert default.lines[-1].get_xdata()[-1] == 0  # Event at the end of the clip.

        summary = recording.summary
        assert summary.at[0, "threshold_event_times_ms"] == (1.0, 3.0)
        assert summary.at[0, "threshold_event_times_ms_4.0x_both_full_clip"] == (1.0, 3.0, 5.56)
        assert summary.at[0, "threshold_event_times_ms_3.25x_below_full_clip"] == (2.0, 3.0)
        assert summary.at[0, "threshold_event_times_ms_4.0x_above_full_clip"] == (1.0, 5.56)
        assert summary.at[128, "threshold_event_times_ms_4.0x_both_full_clip"] == ()
        assert pd.isna(summary.at[64, "threshold_event_times_ms_4.0x_both_full_clip"])
        assert len(summary.columns) == 14

        pooled = {**pulse, "trial": None, "threshold_multiplier": 3.25, "polarity": "below"}
        assert recording.plot_spikes(bandpass_hz=None, **pooled, ax=aggregate) is aggregate
        recording.plot_spikes(bandpass_hz=None, **pooled, ax=cached)
        segments = aggregate.collections[0].get_segments()
        assert len(segments) == len(cached.collections[0].get_segments()) == 3
        peak_voltages = [segment[segment[:, 0] == 0, 1].item() for segment in segments]
        np.testing.assert_allclose(peak_voltages, np.array([-5, -12, -18]) * 0.195)
        assert aggregate.get_ylim()[0] < min(peak_voltages)
        assert summary.at[0, "threshold_event_times_ms_3.25x_below_full_clip"] == (2.0, 3.0)
        assert summary.at[64, "threshold_event_times_ms_3.25x_below_full_clip"] == (4.0,)
        assert pd.isna(summary.at[128, "threshold_event_times_ms_3.25x_below_full_clip"])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("settings", [
    {"threshold_multiplier": 0},
    {"threshold_multiplier": np.inf},
    {"polarity": "negative"},
    {"event_window_ms": (5, 1)},
])
def test_plot_spikes_validates_detector_settings(example, settings):
    recording, _, _ = example
    with pytest.raises(ValueError):
        recording.plot_spikes(0, 0, sham=True, **settings)
