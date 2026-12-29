#!/usr/bin/env python3
"""Save stage-1 (states-only WEAVER) state predictions for every ``--stride``-th frame.

Each chunk is predicted from the real history up to t with the recorded actions:

    <out>/<split>/<traj_id>.npz
      t       (N,)         anchor frame: the last real frame the chunk saw
      pred    (N, H, S)    predicted states for frames t+1 .. t+H, metres
      gt      (N, H, S)    recorded states for the same frames

    .venv/bin/python tools/precompute_stage1.py \
        --checkpoint runs/weaver_cube_s1/logs/chkpts_hri --out data/stage1_preds
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.datasets.droid import PrecomputedDroid          # noqa: E402
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.hri_layout import Layout                       # noqa: E402
from weaver.utils.tools import move_tensors_to_device      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", action="store_true",
                    help="load every trajectory once at the start instead of once per sample (faster, more RAM)")
    args = ap.parse_args()

    cfg = load_eval_config(args.checkpoint, list(args.overrides) + [f"model.val_steps={args.val_steps}"])
    model, img_keys = build_model(cfg, args.device)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=args.device)
    model.eval()
    model._use_precomputed_features = True
    n_hist, H = cfg.n_history, cfg.horizon
    enc = "sd3" if "stable-diffusion-3" in cfg.im_encoder.name else "svd"
    L = Layout.load(cfg.dataset.path)

    for split in args.splits:
        ds = PrecomputedDroid(
            root=cfg.dataset.path, split=split, horizon=H, img_keys=img_keys,
            relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
            norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None),
            cache_trajectories=args.cache, return_language=True, return_video_frames=False,
            encoder_type=enc, n_memory_frames=cfg.n_memory_frames, t_memory=cfg.t_memory,
            n_history=n_hist, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir,
            use_fixed_t=True, collapse_prob=0.0,
        )
        mean, std = ds.norm_dict["states"]["mean"], ds.norm_dict["states"]["std"]
        (args.out / split).mkdir(parents=True, exist_ok=True)
        for idx, ti in enumerate(ds.valid_trajectories):
            traj = ds.trajectories[ti]
            T = len(ds._states[ti])
            anchors = list(range(n_hist - 1, T - H - 1, args.stride))
            preds = []
            for b in range(0, len(anchors), args.batch):
                batch = []
                for t in anchors[b:b + args.batch]:
                    ds.fixed_t = t - (n_hist - 1)
                    batch.append(ds[idx])
                data = move_tensors_to_device(default_collate(batch), device=args.device)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    x1 = model.encode_obs(data["obs"])
                    mem = model.encode_memory_obs(data["memory"]) if model._use_memory else None
                    xt = model.generate_latent_rollouts_cached(x1, data["actions"], memory_tokens=mem)
                s = xt["states"][:, n_hist:].float().cpu()
                preds.append((s * std + mean).numpy())
            pred = np.concatenate(preds)
            gt = np.stack([ds._states[ti][t + 1:t + 1 + H].numpy() for t in anchors])
            np.savez_compressed(args.out / split / f"{traj.traj_id}.npz",
                                t=np.array(anchors), pred=pred.astype(np.float32), gt=gt.astype(np.float32))
            err = np.linalg.norm(L.points(pred - gt, 6), axis=-1).mean() * 100
            cube = (np.linalg.norm((pred - gt)[..., L.cube], axis=-1).mean() * 100
                    if L.has_cube and pred.shape[-1] > L.n_pose else float("nan"))
            print(f"{split} {traj.traj_id}: {len(anchors)} chunks, point error {err:.2f} cm, cube {cube:.2f} cm",
                  flush=True)


if __name__ == "__main__":
    main()
