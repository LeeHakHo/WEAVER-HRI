#!/usr/bin/env python3
"""Add per-point ``hand_point_valid = valid & used_depth`` (T, 3) to existing annotations.

    .venv/bin/python tools/add_hand_point_valid.py --data-root data/weaver_hri
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--hand-dir", type=Path, default=Path("data/hand_tracks"))
    ap.add_argument("--annotation-dir", default="annotation_rewards")
    args = ap.parse_args()

    tracks = {}
    for split in ("train", "val"):
        files = sorted((args.data_root / args.annotation_dir / split).glob("*.json"))
        kept = np.zeros(3); total = 0
        for f in files:
            ann = json.loads(f.read_text())
            suffix = "eval" if split == "val" else str(int(f.stem) // 1000)
            if suffix not in tracks:
                tracks[suffix] = np.load(args.hand_dir / f"ds{suffix}.npz")
            tr = tracks[suffix]
            pos = {int(fi): i for i, fi in enumerate(tr["frame_index"])}
            rows = np.array([pos[int(fi)] for fi in ann["source_frame_index"]])
            hand = np.asarray(ann["states"], np.float32)[:, 9:18]
            if not np.allclose(hand, tr["points"][rows].reshape(len(rows), 9), atol=1e-4):
                raise SystemExit(f"{f}: hand states do not match {suffix}'s track; refusing to write")
            pv = tr["valid"][rows, None] & tr["used_depth"][rows]
            ann["hand_point_valid"] = pv.astype(int).tolist()
            tmp = f.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(ann))
            os.replace(tmp, f)
            kept += pv.sum(0); total += len(rows)
        print(f"{split}: {len(files)} annotations, measured fraction "
              f"origin {kept[0]/total:.1%}  contact_a {kept[1]/total:.1%}  contact_b {kept[2]/total:.1%}")


if __name__ == "__main__":
    main()
