"""Bridge CL1 snippets to the SpikeInterface 0.105.4 Wave_clus wrapper."""

import os
import platform
import shutil
import subprocess
from inspect import getfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .native_waveclus import run_native_waveclus

MIN_SNIPPETS = 16  # Wave_clus skips clustering below this count.
BUNDLED_WAVECLUS = Path(__file__).resolve().parents[2] / "vendor" / "wave_clus"
COMPILED_IMAGE = (
    "spikeinterface/waveclus-compiled-base@"
    "sha256:d6acb7eb6611eca1e3066d387aedfd399678259595876f56acf9993cd271d0a4"
)


def _write_snippets(snippets, path: Path) -> None:
    from scipy.io import savemat

    fs = snippets.get_sampling_frequency()
    # The 0.105.4 writer applies fs/1000 to frames and amplitudes. Wave_clus
    # expects timestamps in milliseconds and waveform values in their input units.
    savemat(path, {
        "index": snippets.get_frames(segment_index=0) * (1000 / fs),
        "spikes": snippets.get_snippets(segment_index=0)[:, :, 0],
        "par": {"sr": fs, "w_pre": snippets.nbefore + 1, "w_post": snippets.nafter - 1},
    })


def _read_labels(path: Path, fs: float, frames: np.ndarray, keep_good_only: bool) -> dict[int, int]:
    from scipy.io import loadmat

    try:
        classes = loadmat(path, variable_names=["cluster_class"])["cluster_class"]
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as result:
            classes = result["cluster_class"][()].T
    if not classes.size:
        return {}
    if classes.ndim != 2 or classes.shape[1] != 2 or not np.isfinite(classes).all():
        raise RuntimeError("Wave_clus returned an invalid cluster_class matrix")
    ids = classes[:, 0].astype(int)
    returned = np.rint(classes[:, 1] * (fs / 1000)).astype(np.int64)
    if not np.isin(returned, frames).all() or len(np.unique(returned)) != len(returned):
        raise RuntimeError("Wave_clus returned timestamps that do not match the input snippets")
    return {int(frame): int(unit) for frame, unit in zip(returned, ids) if unit > 0 or not keep_good_only}


def run_waveclus(
    waveforms: np.ndarray,
    frames: np.ndarray,
    fs: float,
    nbefore: int,
    waveclus_path: Path | None,
    params: dict,
    *,
    docker_image: bool | str = False,
) -> dict[int, int]:
    """Run the SpikeInterface wrapper and map returned timestamps back to input frames."""
    from spikeinterface.core import NumpySnippets
    from spikeinterface.sorters.external.waveclus_snippets import WaveClusSnippetsSorter

    installation = Path(waveclus_path or os.environ.get("WAVECLUS_PATH") or BUNDLED_WAVECLUS)
    installation = installation.expanduser().resolve()
    compiled = not docker_image and WaveClusSnippetsSorter.check_compiled()
    native_mac = (
        not compiled and installation == BUNDLED_WAVECLUS
        and platform.system() == "Darwin" and platform.machine() == "arm64"
    )
    if docker_image and shutil.which("docker") is None:
        raise RuntimeError("Docker is required for docker_image; start a Docker runtime with linux/amd64 support")
    if not docker_image and not compiled:
        if not (installation / "wave_clus.m").is_file():
            raise RuntimeError("Initialize vendor/wave_clus or set WAVECLUS_PATH to a Wave_clus checkout")
        if not native_mac and installation == BUNDLED_WAVECLUS and platform.system() == "Darwin":
            raise RuntimeError(
                "The bundled Wave_clus has no SPC executable for modern macOS. "
                "Use docker_image=True or specify a compatible Wave_clus build."
            )
        if not native_mac and shutil.which("matlab") is None:
            raise RuntimeError("Add the MATLAB bin directory to PATH before running Wave_clus")

    class CL1WaveClus(WaveClusSnippetsSorter):
        waveclus_path = str(installation)

    snippets = NumpySnippets(waveforms[:, :, None], frames, sampling_frequency=fs, nbefore=nbefore)
    with TemporaryDirectory(prefix="cl1-waveclus-") as workdir:
        # Generic BaseSorter setup in 0.105.4 asks snippets for a continuous
        # sample count. Use the snippet wrapper's own execution stage directly.
        folder = Path(workdir)
        parameters = CL1WaveClus.set_params_to_folder(snippets, folder, params, False)
        _write_snippets(snippets, folder / "results_spikes.mat")
        try:
            if docker_image:
                CL1WaveClus._generate_par_file(parameters, folder)
                _run_compiled_container(folder, COMPILED_IMAGE if docker_image is True else docker_image)
            elif native_mac:
                CL1WaveClus._generate_par_file(parameters, folder)
                source = Path(getfile(WaveClusSnippetsSorter)).parent
                run_native_waveclus(installation, folder, source / "waveclus_snippets_master.m")
            else:
                CL1WaveClus._run_from_folder(folder, parameters, verbose=False)
        except Exception as exc:
            log = folder / "waveclus_snippets.log"
            detail = "\n".join(log.read_text(errors="replace").splitlines()[-20:]) if log.is_file() else ""
            raise RuntimeError(f"Wave_clus clustering failed: {exc}\n{detail}".rstrip()) from exc
        return _read_labels(folder / "times_results.mat", fs, frames, parameters["keep_good_only"])


def _run_compiled_container(folder: Path, image: str) -> None:
    result = subprocess.run(
        [
            "docker", "run", "--rm", "--platform", "linux/amd64",
            "--volume", f"{folder.resolve()}:/work", "--workdir", "/work",
            image, "waveclus_snippets_compiled", "/work",
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        output = "\n".join((result.stdout + result.stderr).splitlines()[-20:])
        raise RuntimeError(f"Docker exited with code {result.returncode}.\n{output}")
