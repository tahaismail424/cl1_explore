"""Read one block from the CL1 stimulation export."""

import json
from pathlib import Path

import numpy as np

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "fdata"
UV_PER_COUNT = 0.195
N_ELECTRODES = 64
RAW_DTYPE = np.dtype("<i2")


class CL1Recording:
    """A single recording block, with voltage loaded one arm at a time.

    data_root is the directory containing index.json and its recording folders.
    """

    def __init__(self, recording_id: str, data_root: str | Path = DEFAULT_DATA_ROOT):
        self.recording_id = recording_id
        self.data_root = Path(data_root)
        self._index = json.loads(
            (self.data_root / "index.json").read_text(encoding="utf-8")
        )
        for entry in self._index["recordings"]:
            if entry["id"] == recording_id:
                self._recording = entry
                break
        else:
            raise KeyError(recording_id)

    def index(self):
        """Return the export's full index."""
        return self._index

    def recording(self):
        """Return the index entry for this recording."""
        return self._recording

    def list_arms(self) -> dict[str, int]:
        """Return arm keys and their stored repeat counts."""
        return {key: arm["n"] for key, arm in self.recording()["arms"].items()}

    def load_arm(
        self,
        electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        microvolts: bool = True,
    ) -> np.ndarray:
        """Load an arm in (repeat, sample, listening channel) order."""
        if not sham and electrode is None:
            raise ValueError("Specify the stimulating electrode or set sham=True.")
        key = "sham" if sham else f"{electrode:d}_{cfg:d}"
        entry = self.recording()
        arm = entry["arms"][key]
        raw = np.fromfile(self.data_root / arm["file"], dtype=RAW_DTYPE)
        data = raw.reshape(arm["n"], entry["T"], N_ELECTRODES)
        return data.astype(np.float32) * UV_PER_COUNT if microvolts else data

    def time_ms(self) -> np.ndarray:
        """Return sample times relative to the pulse or sham alignment point."""
        entry = self.recording()
        return (np.arange(entry["T"]) - entry["pre"]) / entry["fs"] * 1000

    def verify(self) -> bool:
        """Check that this recording's files exist and have the expected size."""
        entry = self.recording()
        problems = 0
        for arm in entry["arms"].values():
            path = self.data_root / arm["file"]
            expected = arm["n"] * entry["T"] * N_ELECTRODES * RAW_DTYPE.itemsize
            try:
                actual = path.stat().st_size
            except FileNotFoundError:
                print("MISSING", path)
                problems += 1
                continue
            if actual != expected or not path.is_file():
                print("WRONG SIZE OR TYPE", path, "expected", expected, "bytes")
                problems += 1
        print(f"{len(entry['arms'])} files checked, {problems} problems")
        return problems == 0
