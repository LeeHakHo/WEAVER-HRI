#!/usr/bin/env python3
"""One episode (robot left arm, or hand with --hand) -> an IDM sample in <out-root>.

    <name>.npz  frame_index (T,), points/cmd (T, 3, 3) m, valid (T,), point_valid (T, 3), uv (T, 3, 2) px
    <name>.mp4  cam_high at 5 fps, cropped to 320x192
    meta.json   one entry per episode

    .venv/bin/python tools/build_idm_dataset.py --repo LeeHakHo/play_hri_cube_robot_1_eef --name cube_robot_1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import (  # noqa: E402
    CAMERA_CROP, GRIPPER_CMD_FLOOR, STRIDE, TARGET_FPS, CameraCalib,
    left_arm_points, read_robot_states,
)
from extract_hand_tracks import CAM_KEY, fetch_calibration  # noqa: E402
from lerobot_to_weaver import (  # noqa: E402
    CAM_H, CAM_W, decode_resized, download_video, write_panel_video,
)

LEFT_COLUMNS = [
    "obs_left_ee_position", "obs_left_ee_euler_xyz", "obs_left_gripper",
    "action_left_ee_position", "action_left_ee_euler_xyz", "action_left_gripper",
]


def to_frame_px(cam: CameraCalib, points: np.ndarray) -> np.ndarray:
    """Base-frame points (..., 3) -> pixels in the cropped, resized frame (..., 2)."""
    uv = cam.project(cam.base_to_cam(points))
    x0, y0, x1, y1 = CAMERA_CROP[CAM_KEY]
    return np.stack([(uv[..., 0] - x0) * CAM_W / (x1 - x0),
                     (uv[..., 1] - y0) * CAM_H / (y1 - y0)], axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", required=True, help="output basename, e.g. cube_robot_1")
    ap.add_argument("--hand", type=Path, default=None,
                    help="npz from extract_hand_tracks.py; without it the left arm is used")
    ap.add_argument("--out-root", type=Path, default=Path("data/idm"))
    ap.add_argument("--video", type=Path, default=None,
                    help="cam_high mp4 (default: data/raw/ds<name>_cam_high.mp4, downloaded if missing)")
    args = ap.parse_args()

    video = args.video or Path(f"data/raw/ds{args.name.replace('_', '')}_cam_high.mp4")
    download_video(args.repo, CAM_KEY, video)
    frames = decode_resized(video, STRIDE, crop=CAMERA_CROP[CAM_KEY])
    cam = CameraCalib.from_json(fetch_calibration(args.repo), CAM_KEY)

    if args.hand is None:
        agent = "robot_left"
        r = read_robot_states(args.repo, LEFT_COLUMNS)
        n_raw = len(r["obs_left_ee_position"])
        frame_index = np.arange(0, n_raw, STRIDE)
        T = min(len(frame_index), len(frames))
        f = frame_index[:T]
        points = left_arm_points(r["obs_left_ee_position"][f], r["obs_left_ee_euler_xyz"][f],
                                 r["obs_left_gripper"][f].reshape(-1))
        cmd_grip = np.maximum(r["action_left_gripper"][f].reshape(-1), GRIPPER_CMD_FLOOR)
        cmd = left_arm_points(r["action_left_ee_position"][f],
                              r["action_left_ee_euler_xyz"][f], cmd_grip)
        valid = np.ones(T, bool)
        point_valid = np.ones((T, 3), bool)
    else:
        agent = "hand"
        tr = np.load(args.hand)
        if int(tr["frame_index"][1] - tr["frame_index"][0]) != STRIDE or tr["frame_index"][0] != 0:
            raise SystemExit(f"{args.hand}: frame_index is not 0, {STRIDE}, 2*{STRIDE}, ...")
        T = min(len(tr["frame_index"]), len(frames))
        f = tr["frame_index"][:T]
        points = tr["points"][:T].astype(np.float64)
        cmd = None
        valid = tr["valid"][:T].astype(bool)
        point_valid = valid[:, None] & tr["used_depth"][:T].astype(bool)

    args.out_root.mkdir(parents=True, exist_ok=True)
    out = {"frame_index": f.astype(np.int32), "points": points.astype(np.float32),
           "valid": valid, "point_valid": point_valid,
           "uv": to_frame_px(cam, points).astype(np.float32)}
    if cmd is not None:
        out["cmd"] = cmd.astype(np.float32)
    np.savez(args.out_root / f"{args.name}.npz", **out)
    n_written = write_panel_video([frames[:T]], args.out_root / f"{args.name}.mp4", TARGET_FPS)
    assert n_written == T

    meta_path = args.out_root / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[args.name] = {"repo": args.repo, "agent": agent, "frames": int(T),
                       "fps": TARGET_FPS, "image_hw": [CAM_H, CAM_W]}
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

    uv = out["uv"].reshape(-1, 2)
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < CAM_W) & (uv[:, 1] >= 0) & (uv[:, 1] < CAM_H)).mean()
    print(f"{args.name}: {agent}, {T} frames ({T / TARGET_FPS / 60:.1f} min), "
          f"points in view {inside:.1%}, measured per point {point_valid.mean(0).round(3)}")
    if cmd is not None:
        lead = np.linalg.norm(cmd - points, axis=-1)
        print(f"  |cmd - obs| per point: median {np.median(lead, 0).round(4)} m, "
              f"p95 {np.percentile(lead, 95, 0).round(4)} m")


if __name__ == "__main__":
    main()
