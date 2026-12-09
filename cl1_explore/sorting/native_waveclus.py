"""Run Wave_clus with a locally built SPC executable on Apple Silicon."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
SPC_SOURCE = ROOT / "vendor" / "spc"
SPC_BINARY = ROOT / "build" / "waveclus" / "cluster_maca64"
SPC_FILES = (
    "SW.c", "RaggedArray.c", "aux1.c", "aux2.c", "edge.c", "distance.c",
    "io.c", "param.c", "timer.c", "utilities.c",
)
BUILD_LOCK = Lock()


def _build_spc() -> Path:
    sources = [SPC_SOURCE / name for name in SPC_FILES]
    if not all(path.is_file() for path in sources):
        raise RuntimeError("Run git submodule update --init vendor/spc to install the SPC source")
    headers = list(SPC_SOURCE.glob("*.h"))
    with BUILD_LOCK:
        latest_source = max(path.stat().st_mtime_ns for path in sources + headers)
        if SPC_BINARY.is_file() and SPC_BINARY.stat().st_mtime_ns >= latest_source:
            return SPC_BINARY

        compiler = shutil.which("clang")
        if compiler is None:
            raise RuntimeError("Install Apple's Command Line Tools to build the native SPC executable")
        SPC_BINARY.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="spc-build-", dir=SPC_BINARY.parent) as workdir:
            output = Path(workdir) / SPC_BINARY.name
            # The upstream RaggedArray source calls memset without including string.h.
            command = [compiler, "-arch", "arm64", "-O3", "-include", "string.h"]
            command.extend(str(path) for path in sources)
            result = subprocess.run(
                [*command, "-o", str(output), "-lm"], capture_output=True, text=True, check=False,
            )
            if result.returncode:
                raise RuntimeError(f"Could not build native SPC.\n{result.stderr}")
            output.replace(SPC_BINARY)
    return SPC_BINARY


def _matlab_executable() -> str:
    executable = shutil.which("matlab")
    if executable:
        return executable
    apps = sorted(Path("/Applications").glob("MATLAB_R*.app/bin/matlab"), reverse=True)
    if not apps:
        raise RuntimeError("Add the MATLAB bin directory to PATH or install MATLAB in /Applications")
    return str(apps[0])


def _write_native_launcher(installation: Path, folder: Path) -> None:
    # MATLAB resolves this job-local copy first, leaving the submodule untouched.
    original = (installation / "Batch_files" / "run_cluster.m").read_text()
    marker = "    case {'GLNX86'}"
    if original.count(marker) != 1:
        raise RuntimeError("Unexpected Wave_clus launcher layout. Check the pinned vendor/wave_clus checkout")
    arm_case = """    case {'MACA64'}
        [status,result] = unix(sprintf('./cl1_spc %s.run', fname));
        if status ~= 0
            error('Wave_clus:SPCFailed', 'Native SPC failed: %s', result);
        end
"""
    (folder / "run_cluster.m").write_text(original.replace(marker, arm_case + marker))


def run_native_waveclus(installation: Path, folder: Path, master: Path) -> None:
    """Launch the SpikeInterface MATLAB entry point with native SPC available."""
    executable = _matlab_executable()
    (folder / "cl1_spc").symlink_to(_build_spc())
    _write_native_launcher(installation, folder)
    shutil.copyfile(master, folder / master.name)
    job_path = str(folder.resolve()).replace("'", "''")
    waveclus_path = str(installation).replace("'", "''")
    command = f"waveclus_snippets_master('{job_path}', '{waveclus_path}')"
    result = subprocess.run(
        [executable, "-batch", command], cwd=folder, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        detail = "\n".join((result.stdout + result.stderr).splitlines()[-25:])
        raise RuntimeError(f"MATLAB exited with code {result.returncode}.\n{detail}")
