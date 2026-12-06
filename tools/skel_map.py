#!/usr/bin/env python3
"""Plane-to-image homographies for the stage-2 skeleton map.

The planar state keeps x, y per point and each point sits at its median
height (``region_mask.Z``), so the pinhole projection of a point is a
homography of its (x, y). Folding in the state normalisation gives one 3x3
matrix per point from the *normalised* state the model sees to pixels in the
320x192 frame. ``FlowWM`` reads them (``model.skel_map``) and turns the
predicted skeleton into Gaussian blobs on its patch grid.

    .venv/bin/python tools/skel_map.py --data-root data/weaver_hri_cube_v3p
    .venv/bin/python tools/skel_map.py --data-root data/weaver_hri_cube_v3p --check data/viz/skel_map_check.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_mask import IMG_H, IMG_W, POINT_IDX, Z, Projector   # noqa: E402

N_POINTS = 7


def median_z(root: Path) -> list[float]:
    """Median height of the six agent points in a 3-D dataset's train states."""
    S = np.concatenate([np.asarray(json.loads(p.read_text())["states"])
                        for p in sorted((root / "annotation_rewards" / "train").glob("*.json"))])
    return np.median(S[:, 2:18:3], 0).round(4).tolist()


def fit(pj: Projector, mean: np.ndarray, std: np.ndarray, zs=None) -> np.ndarray:
    """-> (n_points, 3, 3): normalised (x, y, 1) -> homogeneous pixel."""
    zs = zs or [Z[e][j] for e in ("robot", "hand", "cube") for j in range(len(POINT_IDX[e]))]
    g = np.stack(np.meshgrid(np.linspace(-0.3, 0.9, 7), np.linspace(-0.6, 0.6, 7)), -1).reshape(-1, 2)
    Hs = []
    for i, z in enumerate(zs):
        p = np.concatenate([g, np.full((len(g), 1), z)], 1)
        uv = (pj.cam.project(pj.cam.base_to_cam(p)) - pj.offset) * pj.scale
        src = (g - mean[2 * i:2 * i + 2]) / std[2 * i:2 * i + 2]
        H, _ = cv2.findHomography(src.astype(np.float64), uv.astype(np.float64), 0)
        Hs.append(H / H[2, 2])
    return np.stack(Hs)


def project(H: np.ndarray, s_norm: np.ndarray) -> np.ndarray:
    """H (7, 3, 3), normalised states (..., S) -> pixels (..., 7, 2)."""
    xy = s_norm[..., :2 * len(H)].reshape(*s_norm.shape[:-1], len(H), 2)
    h = np.einsum('pij,...pj->...pi', H, np.concatenate([xy, np.ones_like(xy[..., :1])], -1))
    return h[..., :2] / h[..., 2:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--check", type=Path, default=None, help="draw projected skeletons on recorded frames")
    ap.add_argument("--calib-repo", default=None, help="dataset repo with the camera calibration (default: cube)")
    ap.add_argument("--z-from", type=Path, default=None,
                    help="3-D dataset root: six agent points at its median heights, no cube point")
    args = ap.parse_args()
    norm = json.loads((args.data_root / "norm_stats_cmd.json").read_text())["norm_stats"]["state"]
    mean, std = np.asarray(norm["mean"], np.float64), np.asarray(norm["std"], np.float64)
    pj = Projector(calib_repo=args.calib_repo) if args.calib_repo else Projector()
    zs = median_z(args.z_from) if args.z_from else None
    H = fit(pj, mean, std, zs)
    out = args.data_root / "skel_map.json"
    out.write_text(json.dumps({"homographies": H.tolist(), "image_size": [IMG_H, IMG_W]}))
    print(f"wrote {out} ({len(H)} points{', z ' + str(zs) if zs else ''})")
    if zs:
        return

    # exact projection vs homography on recorded states
    a = json.loads(next((args.data_root / "annotation_rewards" / "val").glob("*.json")).read_text())
    S = np.asarray(a["states"], np.float64)
    hom = project(H, (S - mean) / std)
    ref = np.concatenate([np.stack([pj.pixels(s, e) for s in S]) for e in ("robot", "hand", "cube")], 1)
    print(f"homography vs projection: max {np.abs(hom - ref).max():.3f} px")

    if args.check:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from weaver.finetune_utils import load_finetuned
        from weaver.generate_views import build_model, load_eval_config
        ck = "runs/weaver_cube_s1p/logs/chkpts_hri"
        cfg = load_eval_config(ck, [])
        model, keys = build_model(cfg, "cuda")
        load_finetuned(model, ck, cfg, checkpoint_name="checkpoint40000.pt", device="cuda")
        model.eval()
        model._use_precomputed_features = True
        lat = torch.from_numpy(np.load(args.data_root / a["sd3_latent_path"])["latents"][0].astype(np.float32))
        ts = np.linspace(40, len(S) - 1, 6).astype(int)
        z = lat[ts].cuda()
        st = torch.zeros(1, len(ts), len(mean), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.encode_obs({f"{keys[0]}_features": z[None], "states": st})
            img = model.decode_obs({keys[0]: e[keys[0]], "states": st})[keys[0]][0].float().clamp(0, 1)
        tiles = []
        for im, t in zip(img, ts):
            im = cv2.cvtColor((im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            for k, col in zip(range(N_POINTS), [(255, 0, 0)] * 3 + [(0, 255, 255)] * 3 + [(0, 255, 0)]):
                cv2.circle(im, tuple(int(v) for v in hom[t, k]), 3, col, -1)
            tiles.append(im)
        args.check.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.check), np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0))
        print(f"wrote {args.check}")


if __name__ == "__main__":
    main()
