#!/usr/bin/env python3
"""Append each agent's gripper opening (robot_open, hand_open) to the state and action.

--point-dim 3: states (T, 21) -> (T, 23), actions (T, 18) -> (T, 20).
--point-dim 2: also drop every z; states -> (T, 16), actions -> (T, 14); openings in the plane.
Latents/videos are symlinked; rest_offset.npy, control_limits.json copied; layout.json written.

    .venv/bin/python tools/add_opening.py --point-dim 2 --src data/weaver_hri_cube_v3c --out data/weaver_hri_cube_v3p
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.hri_layout import Layout   # noqa: E402

OPEN_NAMES = ["robot_open", "hand_open"]
AGENT_OFFSETS = (0, 9)          # robot, hand: origin, contact_a, contact_b


def openings(x: np.ndarray, d: int) -> np.ndarray:
    """(T, >=18) 3-D points -> (T, 2) contact distance per agent over the first ``d`` coords."""
    return np.stack([np.linalg.norm(x[:, o + 3:o + 3 + d] - x[:, o + 6:o + 6 + d], axis=1)
                     for o in AGENT_OFFSETS], axis=1)


def planar(x: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Drop every ``*_z`` channel."""
    keep = [i for i, n in enumerate(names) if not n.endswith("_z")]
    return x[:, keep], [names[i] for i in keep]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--point-dim", type=int, choices=[2, 3], default=3,
                    help="2: drop z everywhere, openings measured in the plane")
    args = ap.parse_args()

    n = 0
    for p in sorted(args.src.glob("annotation_rewards/*/*.json")):
        a = json.loads(p.read_text())
        split = p.parent.name
        s, act = np.asarray(a["states"]), np.asarray(a["actions"])
        s_names, a_names = list(a["state_names"]), list(a.get("action_names", []))
        s_open, a_open = openings(s, args.point_dim), openings(act, args.point_dim)
        if args.point_dim == 2:
            s, s_names = planar(s, s_names)
            act, a_names = planar(act, a_names) if a_names else (act[:, [i for i in range(18) if i % 3 != 2]], [])
        a["states"] = np.concatenate([s, s_open], axis=1).tolist()
        a["actions"] = np.concatenate([act, a_open], axis=1).tolist()
        a["state_names"] = s_names + OPEN_NAMES
        if a_names:
            a["action_names"] = a_names + OPEN_NAMES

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
    for extra in ("rest_offset.npy", "control_limits.json"):
        if (args.src / extra).exists():
            shutil.copy(args.src / extra, args.out / extra)
    Layout(args.point_dim, cube=any(x.startswith("cube") for x in s_names)).save(args.out)
    print(f"wrote {n} annotations to {args.out} (point_dim {args.point_dim})")


if __name__ == "__main__":
    main()
