#!/usr/bin/env python3
"""Tag a hand track with IDM-estimated commanded points (opening on the gripper's scale).

Writes <out>.npz: frame_index (T,), cmd (T, 3, 3) m, anchors (3,) cm.

    .venv/bin/python tools/tag_hand_actions.py --hand data/hand_tracks/dscubehr1.npz --out data/hand_actions/dscubehr1.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from idm import (  # noqa: E402
    CM, IDM, ROBOT_HOLD_CM, cmd_points, hand_opening_anchors, map_opening, mid_opening,
    skeleton_features, window_index,
)


@torch.no_grad()
def tag(model: IDM, points_cm: np.ndarray, point_valid: np.ndarray,
        device: str, batch: int = 4096) -> np.ndarray:
    """(T, 3, 3) cm, (T, 3) valid -> (T, 3, 3) commanded points, cm."""
    T = len(points_cm)
    pts = torch.from_numpy(points_cm).to(device)
    val = torch.from_numpy(point_valid).to(device)
    w = torch.from_numpy(window_index(np.arange(T), model.past, model.future, 0, T)).to(device)
    out = []
    for i in range(0, T, batch):
        wi = w[i:i + batch]
        pred = model.predict_cm(skeleton_features(pts[wi], val[wi], model.centre), None)
        out.append(cmd_points(pts[i:i + batch], pred))
    return torch.cat(out).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path("runs/idm/idm_skel/best.pt"))
    ap.add_argument("--hand", type=Path, required=True, help="npz from extract_hand_tracks.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, weights_only=False, map_location=args.device)
    a = SimpleNamespace(**ck["args"])
    if not a.no_images:
        print("note: checkpoint was trained with images; tagging uses its skeleton-only path")
    model = IDM(a.past, a.future, not a.no_images, d=a.d, layers=a.layers).to(args.device).eval()
    model.load_state_dict(ck["model"])

    tr = np.load(args.hand)
    anchors = hand_opening_anchors(tr["points"] * CM)
    points = map_opening(tr["points"] * CM, anchors).astype(np.float32)
    point_valid = (tr["valid"].astype(bool)[:, None] & tr["used_depth"].astype(bool)).astype(np.float32)
    cmd = tag(model, points, point_valid, args.device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, frame_index=tr["frame_index"], cmd=(cmd / CM).astype(np.float32),
             anchors=anchors.astype(np.float32))

    _, opening = mid_opening(torch.from_numpy(points))
    _, cmd_opening = mid_opening(torch.from_numpy(cmd))
    opening, closing = opening.numpy(), (opening - cmd_opening).numpy() > 1.0
    lead = np.linalg.norm((cmd[:, 1] + cmd[:, 2] - points[:, 1] - points[:, 2]) / 2, axis=-1)
    print(f"{args.hand.name}: {len(points)} frames, opening anchors "
          f"{' / '.join(f'{x:.1f}' for x in anchors)} cm -> 0 / 4.9 / 8 | "
          f"closing >1 cm {closing.mean():.1%} (at the holding width +-0.5 cm: "
          f"{closing[np.abs(opening - ROBOT_HOLD_CM) < 0.5].mean():.1%}) | "
          f"midpoint lead median {np.median(lead):.2f} cm "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
