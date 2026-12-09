import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cl1_explore as cle
from cl1_explore.sorting.waveclus import COMPILED_IMAGE, run_waveclus


@pytest.fixture
def recording(tmp_path):
    arms = {}
    for key in ("51_0", "52_0", "51_1", "sham"):
        data = np.full((4, 600, 64), 50, dtype="<i2")
        data[:, :50:2, :2] -= 1
        data[:, 1:50:2, :2] += 1
        data[:, [100, 200, 300, 400, 500], :2] -= 15
        filename = f"{key}.bin"
        data.tofile(tmp_path / filename)
        arms[key] = {"file": filename, "n": len(data)}
    index = {"recordings": [{"id": "e1", "T": 600, "pre": 50, "fs": 25000, "arms": arms}]}
    (tmp_path / "index.json").write_text(json.dumps(index))
    return cle.CL1Recording("e1", tmp_path)


def test_sorting_groups_cfg_by_listening_electrode_and_preserves_trial_keys(recording, monkeypatch):
    calls = []

    def cluster(waveforms, frames, fs, nbefore, path, params, *, docker_image):
        assert waveforms.shape == (len(frames), 51)
        np.testing.assert_allclose(waveforms[:, nbefore], -15 * 0.195)
        assert (fs, nbefore, path, params) == (25000, 25, None, {"min_clus": 10})
        assert docker_image is False
        calls.append(len(frames))
        return {int(frame): 3 for frame in frames[:-1]}

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", cluster)
    result = cle.Sorter(recording, subset=[0, "sham"], group_by="condition", n_workers=2, min_clus=10, bandpass_hz=None).sort()
    assert set(result) == {0, "sham"}
    assert sorted(calls) == [20, 20, 40, 40]
    assert set(result[0]) == set(range(64))
    assert result[0][63].empty
    events = result[0][0]
    assert len(events) == 40
    assert events["stim_electrode"].value_counts().to_dict() == {51: 20, 52: 20}
    assert events["snippet_frame"].is_unique
    assert events.iloc[20]["trial"] == 0
    assert events.iloc[20]["time_ms"] == 2
    assert events["unit_id"].dropna().eq(3).all()
    assert pd.isna(events.iloc[-1]["unit_id"])
    assert result["sham"][1]["stim_electrode"].isna().all()
    assert result["sham"][0].attrs["unit_scope"] != events.attrs["unit_scope"]
    assert recording.sorting_results[0][0] is events

    cle.Sorter(recording, subset=[1], min_clus=10, bandpass_hz=None).sort()
    assert set(recording.sorting_results) == {0, 1, "sham"}


def test_default_sort_pools_configs_and_sham_per_listening_electrode(recording, monkeypatch):
    calls = []

    def cluster(waveforms, frames, *args, **kwargs):
        calls.append(len(frames))
        assert len(np.unique(frames)) == len(frames)
        assert np.all(np.diff(frames) > 0)
        np.testing.assert_allclose(waveforms[:, 25], -15 * 0.195)
        return {frame: 3 for frame in frames}

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", cluster)
    monkeypatch.setattr("cl1_explore.sorting.sorter.MIN_SNIPPETS", 50)
    result = cle.Sorter(recording, n_workers=2, bandpass_hz=None).sort()

    assert sorted(calls) == [80, 80]
    assert [len(result[key][0]) for key in (0, 1, "sham")] == [40, 20, 20]
    cfg0, cfg1, sham = (result[key][0] for key in (0, 1, "sham"))
    assert cfg0["cfg"].eq(0).all() and cfg1["cfg"].eq(1).all() and sham["cfg"].isna().all()
    assert all(table["unit_id"].eq(3).all() for table in (cfg0, cfg1, sham))
    assert cfg0.attrs["unit_scope"] == cfg1.attrs["unit_scope"] == sham.attrs["unit_scope"]
    assert cfg0.attrs["unit_scope"] != result[0][1].attrs["unit_scope"]
    assert set(cfg0.attrs["sorting_conditions"]) == {0, 1, "sham"}
    assert cfg0.attrs["group_by"] == "electrode"
    with pytest.raises(ValueError, match="group_by"):
        cle.Sorter(recording, group_by="trial")


def test_pooled_corrected_sort_keeps_matching_sham_labels(recording, monkeypatch):
    from matplotlib import pyplot as plt

    # Reference data for stimulation stays raw-looking, while the mode exercises storage routing.
    for key in ("51_0", "52_0", "51_1"):
        stim, cfg = map(int, key.split("_"))
        recording.corrected_arms.setdefault("median", {})[key] = recording.load_arm(
            stim, cfg=cfg, microvolts=False
        ).astype(np.float32)

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda waveforms, frames, *a, **kw: dict.fromkeys(frames, 7))
    cle.Sorter(recording, subset=[0, 1, "sham"], artifact_removal="median").sort()
    pooled = recording.corrected_sorting_results["median"]
    assert pooled["sham"][0].attrs["artifact_removal"] == "none"
    assert pooled[0][0].attrs["unit_scope"] == pooled["sham"][0].attrs["unit_scope"]
    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda waveforms, frames, *a, **kw: dict.fromkeys(frames, 2))
    cle.Sorter(recording, subset="sham").sort()
    assert recording.sorting_results["sham"][0]["unit_id"].eq(2).all()
    assert pooled["sham"][0]["unit_id"].eq(7).all()
    figure = recording.plot_sorted_spikes(0, sham=True, artifact_removal="median")
    try:
        assert figure.axes[0].get_title() == "Ch 0 · Unit 7 · n=20"
    finally:
        plt.close(figure)
    recording._store_corrected_arms(
        "median", {"51_1": recording.corrected_arms["median"]["51_1"]}, {}, reset=False,
    )
    assert not recording.corrected_sorting_results["median"]
    assert recording.sorting_results["sham"][0]["unit_id"].eq(2).all()


def test_artifact_mode_allows_sham_but_requires_correction_before_sorting_stim(recording, monkeypatch):
    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda *args, **kwargs: {})
    assert set(cle.Sorter(recording, subset="sham", artifact_removal="mena").sort()) == {"sham"}
    with pytest.raises(ValueError, match="Run ArtifactRemover.*four_pulse"):
        cle.Sorter(recording, artifact_removal="four_pulse").sort()
    assert set(recording.sorting_results) == {"sham"}
    with pytest.raises(ValueError, match="Unknown sorting condition"):
        cle.Sorter(recording, subset=[9])


@pytest.mark.filterwarnings("ignore:ERAASR arm .* skipped .* fits:RuntimeWarning")
@pytest.mark.parametrize("mode", ["median", "eraasr"])
def test_sorter_reuses_saved_corrections_with_matching_settings(recording, mode, monkeypatch):
    cle.ArtifactRemover(recording, mode=mode).apply()
    saved = recording.corrected_arms[mode].copy()
    remover = cle.ArtifactRemover(recording, mode=mode)

    def unexpected_correction(*args, **kwargs):
        pytest.fail("Sorting recalculated a saved correction")

    monkeypatch.setattr(remover, "_correct_electrode", unexpected_correction)
    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda *args, **kwargs: {})
    results = cle.Sorter(recording, artifact_removal=remover).sort()

    assert set(results) == {0, 1, "sham"}
    assert recording.corrected_sorting_results[mode] == results
    assert all(recording.corrected_arms[mode][key] is array for key, array in saved.items())


def test_plot_sorted_spikes_uses_cluster_labels_and_arm_local_waveforms(recording, monkeypatch):
    from matplotlib import pyplot as plt

    arm = recording.load_arm(52, cfg=0, microvolts=False, from_cache=False)
    arm[:, [100, 200, 300, 400, 500], 0] -= 10
    arm.tofile(recording.data_root / "52_0.bin")

    def cluster(waveforms, frames, *args, **kwargs):
        units = {100: 2, 200: 1, 300: 1, 400: 0}
        return {frame: units[frame % 600] for frame in frames if frame % 600 in units}

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", cluster)
    with pytest.raises(ValueError, match="Run Sorter.sort"):
        recording.plot_sorted_spikes(sham=True)
    cle.Sorter(recording, subset=[0, "sham"], bandpass_hz=None).sort()
    figures = []
    try:
        figures.append(recording.plot_sorted_spikes(sham=True, ncols=3))
        assert [ax.get_title() for ax in figures[-1].axes] == [
            "Ch 0 · Unit 1 · n=8", "Ch 0 · Unit 2 · n=4",
            "Ch 1 · Unit 1 · n=8", "Ch 1 · Unit 2 · n=4",
        ]

        figures.append(recording.plot_sorted_spikes(listening_electrode=0, cfg=0))
        ax = figures[-1].axes[0]
        overlays = np.asarray(ax.collections[0].get_segments())
        assert overlays.shape == (16, 51, 2)
        np.testing.assert_allclose(overlays[:, 25, 0], 0)
        np.testing.assert_allclose(overlays[:, 25, 1], np.repeat([-15, -25], 8) * 0.195)
        np.testing.assert_allclose(ax.lines[0].get_ydata()[25], -20 * 0.195)

        figures.append(recording.plot_sorted_spikes(0, trial=1, stim_electrode=52, cfg=0))
        assert [ax.get_title() for ax in figures[-1].axes] == ["Ch 0 · Unit 1 · n=2", "Ch 0 · Unit 2 · n=1"]
        np.testing.assert_allclose(figures[-1].axes[0].lines[0].get_ydata()[25], -25 * 0.195)
        figures.append(recording.plot_sorted_spikes(0, trial=1, sham=True))
        assert figures[-1].axes[0].get_title() == "Ch 0 · Unit 1 · n=2"
        figures.append(recording.plot_sorted_spikes(63, sham=True))
        assert figures[-1].axes[0].texts[0].get_text() == "No assigned waveforms"
        with pytest.raises(ValueError, match="Specify stim_electrode"):
            recording.plot_sorted_spikes(0, cfg=0, trial=1)
    finally:
        for figure in figures:
            plt.close(figure)


def test_waveclus_wrapper_serializes_correct_units_and_round_trips_frames(tmp_path, monkeypatch):
    executable = tmp_path / "waveclus_snippets_compiled"
    executable.write_text(f"#!{sys.executable}\n" + """
from pathlib import Path
from sys import argv
import numpy as np
from scipy.io import loadmat, savemat

folder = Path(argv[1])
data = loadmat(folder / 'results_spikes.mat', simplify_cells=True)
np.testing.assert_allclose(data['index'], [4, 8, 24])
np.testing.assert_allclose(data['spikes'][:, 25], [-12, -14, -17])
assert data['par'] == {'sr': 25000, 'w_pre': 26, 'w_post': 25}
parameters = loadmat(folder / 'par_input.mat', simplify_cells=True)['par_input']
assert parameters['min_clus'] == 7
classes = np.column_stack(([2, 0, 1], data['index']))[::-1]
savemat(folder / 'times_results.mat', {'cluster_class': classes})
""")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    waveforms = np.zeros((3, 51), dtype=np.float32)
    waveforms[:, 25] = [-12, -14, -17]
    frames = np.array([100, 200, 600])
    assert run_waveclus(waveforms, frames, 25000, 25, None, {"min_clus": 7}) == {100: 2, 600: 1}
    assert run_waveclus(
        waveforms, frames, 25000, 25, None, {"min_clus": 7, "keep_good_only": False}
    ) == {100: 2, 200: 0, 600: 1}


def test_docker_backend_runs_the_official_snippet_executable(monkeypatch):
    from scipy.io import loadmat, savemat

    monkeypatch.setattr("cl1_explore.sorting.waveclus.shutil.which", lambda name: f"/bin/{name}")

    def run(args, **kwargs):
        assert args[:6] == ["docker", "run", "--rm", "--platform", "linux/amd64", "--volume"]
        assert args[-3:] == [COMPILED_IMAGE, "waveclus_snippets_compiled", "/work"]
        folder = Path(args[6].removesuffix(":/work"))
        data = loadmat(folder / "results_spikes.mat", simplify_cells=True)
        classes = np.column_stack((np.ones(2), data["index"]))
        savemat(folder / "times_results.mat", {"cluster_class": classes})
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("cl1_explore.sorting.waveclus.subprocess.run", run)
    frames = np.array([100, 200])
    assert run_waveclus(np.zeros((2, 51)), frames, 25000, 25, None, {}, docker_image=True) == {100: 1, 200: 1}


def test_apple_silicon_runs_the_matlab_wrapper_with_a_job_local_spc(tmp_path, monkeypatch):
    from scipy.io import loadmat, savemat
    from spikeinterface.sorters.external.waveclus_snippets import WaveClusSnippetsSorter

    from cl1_explore.sorting import native_waveclus, waveclus

    installation = tmp_path / "wave_clus"
    scripts = installation / "Batch_files"
    scripts.mkdir(parents=True)
    (installation / "wave_clus.m").touch()
    launcher = scripts / "run_cluster.m"
    launcher.write_text("switch system_type\n    case {'GLNX86'}\nend\n")
    binary = tmp_path / "cluster_maca64"
    binary.touch()
    monkeypatch.setattr(waveclus, "BUNDLED_WAVECLUS", installation.resolve())
    monkeypatch.setattr(waveclus.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(waveclus.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(WaveClusSnippetsSorter, "check_compiled", lambda: False)
    monkeypatch.setattr(native_waveclus, "_matlab_executable", lambda: "/opt/MATLAB/bin/matlab")
    monkeypatch.setattr(native_waveclus, "_build_spc", lambda: binary)

    def run(args, *, cwd, **kwargs):
        assert args[:2] == ["/opt/MATLAB/bin/matlab", "-batch"]
        assert args[2].startswith("waveclus_snippets_master(")
        assert (cwd / "waveclus_snippets_master.m").is_file()
        assert (cwd / "cl1_spc").resolve() == binary.resolve()
        assert "case {'MACA64'}" in (cwd / "run_cluster.m").read_text()
        assert "MACA64" not in launcher.read_text()
        data = loadmat(cwd / "results_spikes.mat", simplify_cells=True)
        classes = np.column_stack(([1, 2], data["index"]))
        savemat(cwd / "times_results.mat", {"cluster_class": classes})
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(native_waveclus.subprocess, "run", run)
    frames = np.array([100, 200])
    assert run_waveclus(np.zeros((2, 51)), frames, 25000, 25, None, {}) == {100: 1, 200: 2}


@pytest.mark.parametrize("compression", ["gzip", "bz2", "xz", "none"])
def test_recording_snapshot_round_trip(recording, tmp_path, monkeypatch, compression):
    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", lambda *args, **kwargs: {100: 2})
    cle.Sorter(recording, subset="sham").sort()
    recording.calc_summary()
    path = recording.save(tmp_path / "e1.snapshot", compression=compression, include_cache=True)
    result = cle.CL1Recording.load(path, data_root=tmp_path / "unavailable")
    pd.testing.assert_frame_equal(result.summary, recording.summary)
    pd.testing.assert_frame_equal(result.sorting_results["sham"][0], recording.sorting_results["sham"][0])
    np.testing.assert_array_equal(result.load_arm(sham=True), recording.load_arm(sham=True))
    assert result.data_root == Path(tmp_path / "unavailable")

    recording.save(path)
    without_cache = cle.CL1Recording.load(path)
    np.testing.assert_array_equal(without_cache.load_arm(sham=True), recording.load_arm(sham=True))
    with pytest.raises(FileNotFoundError):
        cle.CL1Recording.load(path, data_root=tmp_path / "unavailable").load_arm(sham=True)


@pytest.mark.parametrize("sorting_options", [{}, {"bandpass_hz": (500, 4500)}])
def test_bandpass_sorted_waveforms_match_filtered_trial_and_plot(recording, monkeypatch, sorting_options):
    from matplotlib import pyplot as plt

    from cl1_explore.filters import SPIKE_BAND_HZ, SpikeBandpass
    from cl1_explore.io.recording import UV_PER_COUNT

    raw = recording.load_arm(51, microvolts=False, from_cache=False)
    raw[0, 300, 0] -= 100
    raw.tofile(recording.data_root / "51_0.bin")
    remover = cle.ArtifactRemover(recording, mode="median")
    remover.apply()
    clustered = []

    def cluster(waveforms, frames, *args, **kwargs):
        clustered.append(waveforms.copy())
        return dict.fromkeys(frames, 1)

    monkeypatch.setattr("cl1_explore.sorting.sorter.run_waveclus", cluster)
    monkeypatch.setattr("cl1_explore.sorting.sorter.MIN_SNIPPETS", 1)
    tables = cle.Sorter(
        recording, artifact_removal="median", subset=[0], **sorting_options,
    ).sort()
    events = tables[0][0]
    band = sorting_options.get("bandpass_hz", SPIKE_BAND_HZ)
    assert events.attrs["bandpass_hz"] == band
    row = events.iloc[0]
    raw_counts = recording.corrected_arms["median"][f"{int(row['stim_electrode'])}_0"]
    trial = raw_counts[int(row["trial"]), :, 0]
    peak = int(row["sample"])
    expected = SpikeBandpass(25000, band).apply(trial)[peak - 25:peak + 26] * UV_PER_COUNT
    np.testing.assert_allclose(clustered[0][0], expected)
    fig = recording.plot_sorted_spikes(listening_electrode=0, cfg=0, artifact_removal="median")
    try:
        np.testing.assert_allclose(fig.axes[0].collections[0].get_segments()[0][:, 1], expected)
    finally:
        plt.close(fig)
