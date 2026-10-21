#!/usr/bin/env python3
"""Re-split an HRI dataset: each recording's last --val-frames frames become one val segment.

Earlier segments are symlinked; the cut segment is split; the val tail (id = base + 900)
is assembled from the segments it spans.

    .venv/bin/python tools/resplit_tail.py --src data/weaver_hri_cube --out data/weaver_hri_cube_v3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

PER_FRAME = ("states", "actions", "hand_valid", "hand_point_valid", "objects",
             "object_valid", "reward_progress", "source_frame_index")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def read_video(path: Path) -> np.ndarray:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    w, h = map(int, probe.split(","))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def write_video(frames: np.ndarray, dest: Path, fps: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(dest)],
        input=frames.tobytes(), check=True)


def segment(src_root: Path, segs: list[dict], start: int, end: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Frames [start, end) of a recording, as (per-frame annotation, latents, video)."""
    per, lat, vid = defaultdict(list), [], []
    for a in segs:
        a0 = a["_offset"]
        lo, hi = max(start, a0) - a0, min(end, a0 + a["state_length"]) - a0
        if lo >= hi:
            continue
        for k in PER_FRAME:
            if k in a:
                per[k].extend(a[k][lo:hi])
        lat.append(np.load(src_root / a["sd3_latent_path"])["latents"][:, lo:hi])
        vid.append(read_video(src_root / a["video_path"])[lo:hi])
    return dict(per), np.concatenate(lat, axis=1), np.concatenate(vid, axis=0)


def write(out: Path, split: str, tid: int, base: dict, per: dict, orig: str,
          lat: np.ndarray | None = None, vid: np.ndarray | None = None,
          link_from: tuple[Path, dict] | None = None) -> None:
    n = len(per["states"])
    a = {k: v for k, v in base.items() if not k.startswith("_")}
    a.update(per)
    a.update(episode_id=tid, episode_id_orig=orig, video_length=n, state_length=n, raw_length=n,
             video_path=f"videos/{split}/{tid}.mp4", latent_path=f"latents/{split}/{tid}.npz",
             sd3_latent_path=f"latents/{split}/{tid}_sd3.npz")
    if link_from is not None:
        root, src = link_from
        link(root / src["sd3_latent_path"], out / a["sd3_latent_path"])
        link(root / src["video_path"], out / a["video_path"])
    else:
        (out / a["sd3_latent_path"]).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / a["sd3_latent_path"], latents=lat)
        write_video(vid, out / a["video_path"], 5)
    (out / "annotation_rewards" / split).mkdir(parents=True, exist_ok=True)
    with (out / "annotation_rewards" / split / f"{tid}.json").open("w") as fh:
        json.dump(a, fh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-frames", type=int, default=300, help="tail held out per recording (5 fps)")
    ap.add_argument("--min-segment-len", type=int, default=40)
    args = ap.parse_args()

    recs = defaultdict(list)
    for p in sorted(args.src.glob("annotation_rewards/*/*.json")):
        a = json.loads(p.read_text())
        recs[a["episode_id_orig"].split("#")[0]].append(a)

    for repo, segs in sorted(recs.items()):
        segs.sort(key=lambda a: a["episode_id"])
        off = 0
        for a in segs:
            a["_offset"] = off
            off += a["state_length"]
        T, cut, base = off, off - args.val_frames, segs[0]["episode_id"]

        n_train = 0
        for a in segs:
            a0, a1 = a["_offset"], a["_offset"] + a["state_length"]
            if a1 <= cut:
                per = {k: a[k] for k in PER_FRAME if k in a}
                write(args.out, "train", a["episode_id"], a, per, a["episode_id_orig"],
                      link_from=(args.src, a))
                n_train += a1 - a0
            elif a0 < cut:
                if cut - a0 < args.min_segment_len:
                    print(f"  {repo}: dropping {cut - a0} frames before the cut (< min segment)")
                    continue
                per, lat, vid = segment(args.src, segs, a0, cut)
                if len(per["actions"]) > 1:           # last frame: hold
                    per["actions"][-1] = per["actions"][-2]
                write(args.out, "train", a["episode_id"], a, per, a["episode_id_orig"] + "-head", lat, vid)
                n_train += cut - a0

        per, lat, vid = segment(args.src, segs, cut, T)
        write(args.out, "val", base + 900, segs[0], per, f"{repo}#tail{args.val_frames}", lat, vid)
        print(f"{repo}: train {n_train} frames, val {T - cut} frames (id {base + 900})")


if __name__ == "__main__":
    main()
