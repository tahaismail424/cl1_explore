"""Compatibility entry points for the original CL1 export loader."""

import json

from cl1_explore.io.recording import CL1Recording, DEFAULT_DATA_ROOT

ROOT = DEFAULT_DATA_ROOT


def index():
    return json.loads((ROOT / "index.json").read_text(encoding="utf-8"))


def recording(rec_id):
    return CL1Recording(rec_id, ROOT).recording()


def list_arms(rec_id):
    return CL1Recording(rec_id, ROOT).list_arms()


def load_arm(rec_id, electrode=None, cfg=0, sham=False, microvolts=True):
    return CL1Recording(rec_id, ROOT).load_arm(electrode, cfg, sham, microvolts)


def time_ms(rec_id):
    return CL1Recording(rec_id, ROOT).time_ms()


def verify():
    results = [CL1Recording(entry["id"], ROOT).verify() for entry in index()["recordings"]]
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if verify() else 1)
