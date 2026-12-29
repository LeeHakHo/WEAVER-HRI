#!/usr/bin/env python3
"""Drift and command following, in cm, from two_stage_keyboard.py runs.

    --npz   a run saved with --save-frames (the idle test, --script "12:"): for each agent the
            largest displacement of any of its 3 points from the seed frame, and of its opening;
            for the cube, the largest and the final displacement.
    --log   the stdout of a --grid run: per tile, how far the driven agent moved along its command
            and how far the other agent moved.

    .venv/bin/python tools/drift_metrics.py --npz results/A1/idle.npz --log results/A1/grid.log
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

AGENTS = {"robot": slice(0, 9), "hand": slice(9, 18)}
SEG = re.compile(r"\[\s*(\S+) x(\d+)\] (robot|hand)\s+commanded \[([^\]]*)\] cm\s+moved \[([^\]]*)\] cm"
                 r"\s+opening ([\d.]+)->([\d.]+) cm")


def idle(npz: Path) -> dict:
    z = np.load(npz)
    poses, cube, opens = (np.concatenate([z[f"seed_{k}"][None], z[k + s]])
                          for k, s in (("pose", "s"), ("cube", ""), ("opens", "")))
    out = {}
    for i, (a, sl) in enumerate(AGENTS.items()):
        pts = poses[:, sl].reshape(len(poses), 3, 3)[..., :2]
        d = np.linalg.norm(pts - pts[:1], axis=-1) * 100
        out[a] = {"max_cm": float(d.max()), "final_cm": float(d[-1].mean()),
                  "open_max_cm": float(np.abs(opens[:, i] - opens[0, i]).max() * 100)}
    c = np.linalg.norm(cube[:, :2] - cube[:1, :2], axis=-1) * 100
    out["cube"] = {"max_cm": float(c.max()), "final_cm": float(c[-1])}
    out["frames"] = len(poses) - 1               # generated frames after the seed
    return out


def grid(log: Path) -> list[dict]:
    rows, tile = [], None
    for line in log.read_text().splitlines():
        if line.startswith("== "):
            tile = line[3:].strip()
            continue
        m = SEG.search(line)
        if not m or tile is None:
            continue
        keys, n, agent, cmd, moved, o0, o1 = m.groups()
        cmd, moved = np.array(cmd.split(), float), np.array(moved.split(), float)
        driven = agent == tile.split()[0]
        row = {"tile": tile, "keys": keys, "chunks": int(n), "agent": agent, "driven": driven,
               "moved_cm": float(np.linalg.norm(moved)), "open_change_cm": float(o1) - float(o0)}
        if driven and np.linalg.norm(cmd) > 0:
            row["commanded_cm"] = float(np.linalg.norm(cmd))
            row["along_cm"] = float(moved @ cmd / np.linalg.norm(cmd))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--out", type=Path, help="write the numbers as JSON")
    args = ap.parse_args()
    res = {}
    if args.npz:
        res["idle"] = idle(args.npz)
        r = res["idle"]
        print(f"idle {r['frames']} frames: " + "  ".join(
            f"{a} max {r[a]['max_cm']:.2f} final {r[a]['final_cm']:.2f} open {r[a]['open_max_cm']:.2f}"
            for a in AGENTS) + f"  cube max {r['cube']['max_cm']:.2f} final {r['cube']['final_cm']:.2f} (cm)")
    if args.log:
        res["grid"] = g = grid(args.log)
        for row in g:
            tail = (f"along {row['along_cm']:5.1f} of {row['commanded_cm']:4.1f}" if "along_cm" in row
                    else f"moved {row['moved_cm']:5.1f}")
            print(f"{row['tile']:<11} {row['keys']:>10} x{row['chunks']} {row['agent']:<5} "
                  f"{'driven' if row['driven'] else 'idle  '} {tail}  open {row['open_change_cm']:+.1f} cm")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
