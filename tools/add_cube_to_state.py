#!/usr/bin/env python3
"""Append the cube position to the state: (T, 18) -> (T, 21), + cube_x/y/z (m).

Untracked frames are interpolated; latents and videos are symlinked.

    .venv/bin/python tools/add_cube_to_state.py --src data/weaver_hri_cube_v3 --out data/weaver_hri_cube_v3c
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

CUBE_NAMES = ["cube_x", "cube_y", "cube_z"]


def fill(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate rows of x where valid is False."""
    if valid.all() or not valid.any():
        return x
    t, good = np.arange(len(x)), np.flatnonzero(valid)
    return np.stack([np.interp(t, good, x[good, d]) for d in range(x.shape[1])], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    n = 0
    for p in sorted(args.src.glob("annotation_rewards/*/*.json")):
        a = json.loads(p.read_text())
        split = p.parent.name
        cube = np.asarray(a["objects"], dtype=np.float64)[:, :3]
        valid = np.asarray(a["object_valid"])[:, 0].astype(bool)
        if not valid.any():
            print(f"  {p.name}: cube never tracked, skipped")
            continue
        cube = fill(cube, valid)
        a["states"] = np.concatenate([np.asarray(a["states"]), cube], axis=1).tolist()
        a["state_names"] = list(a["state_names"]) + CUBE_NAMES

        for key in ("sd3_latent_path", "video_path"):
            src, dst = args.src / a[key], args.out / a[key]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(src.resolve(), dst)
        out = args.out / "annotation_rewards" / split / p.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(a))
        n += 1
    print(f"wrote {n} annotations to {args.out}")


if __name__ == "__main__":
    main()
