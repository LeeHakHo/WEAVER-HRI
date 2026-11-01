#!/usr/bin/env python3
"""Write the two files the keyboard demos read next to a dataset, from its train states.

rest_offset.npy      (18,) median commanded-minus-observed robot points on frames where the
                     arm is still; zero for the hand, whose command is its own next pose.
control_limits.json  p1/p99 box of each agent's origin and p99 of its opening, metres;
                     keyboard targets are clamped into it.

Run on the 3-D 18/21-D dataset (before tools/add_opening.py, which copies both files along).
    .venv/bin/python tools/write_control_files.py --data-root data/weaver_hri_cube_v3c
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

AGENTS = (("robot", 0), ("hand", 9))   # offset of origin(3) contact_a(3) contact_b(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--still-cm", type=float, default=0.01, help="robot origin motion below this is 'still'")
    args = ap.parse_args()

    S, A = [], []
    for f in sorted(glob.glob(str(args.data_root / "annotation_rewards/train/*.json"))):
        d = json.load(open(f))
        S.append(np.asarray(d["states"], float))
        A.append(np.asarray(d["actions"], float))
    states = np.concatenate(S)

    s0 = np.concatenate([x[:-1] for x in S]); s1 = np.concatenate([x[1:] for x in S])
    a0 = np.concatenate([x[:-1] for x in A])
    still = np.linalg.norm(s1[:, :3] - s0[:, :3], axis=1) < args.still_cm / 100
    off = np.zeros(18, np.float32)
    off[:9] = np.median(a0[still][:, :9] - s0[still][:, :9], 0)
    np.save(args.data_root / "rest_offset.npy", off)
    print(f"rest_offset from {still.sum()} still frames (cm): {np.round(off[:9] * 100, 2)}")

    lim: dict = {}
    for name, o in AGENTS:
        opening = np.linalg.norm(states[:, o + 3:o + 6] - states[:, o + 6:o + 9], axis=1)
        lim[name] = {"origin_lo": np.percentile(states[:, o:o + 3], 1, 0).round(4).tolist(),
                     "origin_hi": np.percentile(states[:, o:o + 3], 99, 0).round(4).tolist(),
                     "open_lo": 0.0, "open_hi": round(float(np.percentile(opening, 99)), 4)}
    lim["_note"] = "p1/p99 of train states (metres); keyboard targets are clamped into this box"
    json.dump(lim, open(args.data_root / "control_limits.json", "w"), indent=1)
    print(json.dumps(lim, indent=1))


if __name__ == "__main__":
    main()
