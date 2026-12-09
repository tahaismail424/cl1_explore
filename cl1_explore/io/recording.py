"""Read one block from the CL1 stimulation export."""

import json
import re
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
        self._cache: dict[str, np.ndarray] = {}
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

    def find_config(self, current_ua: float, phase_order: str | None = None) -> int:
        """Find a recording-local configuration by current and optional phase order.

        An omitted phase order matches any setting at that current. An explicit
        phase order only matches settings that document it.
        """
        if phase_order is not None:
            phase_order = phase_order.strip().lower()
            if phase_order not in {"negative-first", "positive-first"}:
                raise ValueError("phase_order must be 'negative-first' or 'positive-first'")

        matches = []
        for cfg, label in enumerate(self.recording()["cfg"]):
            current = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:u|µ|μ)a\b", label, re.IGNORECASE)
            if current is None or float(current.group(1)) != current_ua:
                continue
            if phase_order is None or label.strip().lower().startswith(phase_order + " "):
                matches.append(cfg)

        query = f"{current_ua} µA in {self.recording_id}"
        if phase_order is not None:
            query += f" ({phase_order})"
        if not matches:
            raise ValueError(f"No configuration matches {query}")
        if len(matches) > 1:
            raise ValueError(f"Multiple configurations match {query}. Specify phase_order.")
        return matches[0]

    def load_arm(
        self,
        electrode: int | None = None,
        cfg: int = 0,
        sham: bool = False,
        microvolts: bool = True,
        *,
        from_cache: bool = True,
    ) -> np.ndarray:
        """Load an arm, caching raw counts unless from_cache is False."""
        if not sham and electrode is None:
            raise ValueError("Specify the stimulating electrode or set sham=True.")
        key = "sham" if sham else f"{electrode:d}_{cfg:d}"
        if from_cache:
            if key not in self._cache:
                self._cache[key] = self._read_arm(key)
            raw = self._cache[key]
        else:
            raw = self._read_arm(key)
        return raw.astype(np.float32) * UV_PER_COUNT if microvolts else raw.copy()

    def cache_data(self) -> None:
        """Load all remaining arms, including sham, into memory as raw counts."""
        for key in self.recording()["arms"]:
            if key not in self._cache:
                self._cache[key] = self._read_arm(key)

    def _read_arm(self, key: str) -> np.ndarray:
        entry = self.recording()
        arm = entry["arms"][key]
        raw = np.fromfile(self.data_root / arm["file"], dtype=RAW_DTYPE)
        return raw.reshape(arm["n"], entry["T"], N_ELECTRODES)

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
