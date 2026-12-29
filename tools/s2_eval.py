#!/usr/bin/env python3
"""Does a stage-2 WEAVER draw what its skeleton says?

Each val clip is rolled out with stage 1 as usual, but the states it predicts
are swapped for the recorded ones before stage 2 draws the chunk, so stage-1
error is out of the picture. Generated frames are scored against the recorded
ones: latent MSE, and per entity the IoU of its colour mask near the recorded
skeleton (robot dark, hand skin, cube red) plus the cube centroid error in px.

    .venv/bin/python tools/s2_eval.py --s2 runs/weaver_cube_s1p_s2/logs/chkpts_hri:checkpoint20000.pt \
        runs/weaver_cube_s1p_s2map/logs/chkpts_hri:checkpoint6000.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import write_video                               # noqa: E402
from quality_metrics import colour_mask                          # noqa: E402
from region_mask import Projector                                # noqa: E402
from stage2_weaver import best_of_n, load_stage2, restore_hold, stage2_chunk  # noqa: E402
from weaver.datasets.droid import PrecomputedDroid               # noqa: E402
from weaver.finetune_utils import load_finetuned                 # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.wm.streaming import StreamingRollout                 # noqa: E402

ENTITIES = ("robot", "hand", "cube")
NEAR = {"robot": 40, "hand": 40, "cube": 25}     # px around the recorded points scored
SPANS = [(0, 10), (10, 20), (20, 40)]


def near_mask(pj, state, e):
    m = np.zeros((192, 320), np.uint8)
    uv = pj.pixels(state, e)
    if len(uv) == 1:
        cv2.circle(m, tuple(int(x) for x in uv[0]), NEAR[e], 1, -1)
    else:
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
        m = cv2.dilate(m, np.ones((2 * NEAR[e] + 1,) * 2, np.uint8))
    return m.astype(bool)


def score(gen, rec, state, pj):
    """RGB uint8 frames -> {robot, hand, cube: IoU, cube_px}."""
    out = {}
    for e in ENTITIES:
        roi = near_mask(pj, state, e)
        g, r = colour_mask(gen, e) & roi, colour_mask(rec, e) & roi
        u = (g | r).sum()
        out[e] = (g & r).sum() / u if u > 20 else np.nan
    g, r = colour_mask(gen, "cube"), colour_mask(rec, "cube")
    out["cube_px"] = (np.linalg.norm(np.argwhere(g).mean(0) - np.argwhere(r).mean(0))
                      if g.sum() > 20 and r.sum() > 20 else np.nan)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", nargs="+", required=True, help="dir:checkpoint_name, one per model")
    ap.add_argument("--checkpoint", default="runs/weaver_cube_s1p/logs/chkpts_hri")
    ap.add_argument("--checkpoint-name", default="checkpoint40000.pt")
    ap.add_argument("--n-traj", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/viz/s2_eval"))
    ap.add_argument("--save-frames", type=Path, default=None,
                    help="also write each clip's stage-2 RGB frames to <dir>/<run>/<clip>.npz (tools/quality_diag.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--restore-steps", type=int, default=0,
                    help="B3-d: hold each chunk's entities at the last seed frame's look (appearance.Restorer) "
                         "for this many denoising steps; 0 = off")
    ap.add_argument("--best-of", type=int, default=1,
                    help="B3-c: draw each stage-2 chunk this many times, keep the best by stage2_weaver.chunk_scores")
    ap.add_argument("--overrides", nargs="*", default=[], help="stage-1 config overrides, e.g. dataset.path=...")
    ap.add_argument("--s2-overrides", nargs="*", default=[], help="stage-2 config overrides, e.g. model.skel_map=...")
    args = ap.parse_args()
    dev = args.device

    cfg = load_eval_config(args.checkpoint, list(args.overrides) + [f"model.val_steps={args.val_steps}"])
    model, img_keys = build_model(cfg, dev)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
    model.eval()
    model._use_precomputed_features = True
    key = img_keys[0]
    ds = PrecomputedDroid(
        root=cfg.dataset.path, split="val", horizon=cfg.horizon, img_keys=img_keys,
        relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
        norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None),
        cache_trajectories=False, return_language=True, return_video_frames=False,
        encoder_type="sd3", n_memory_frames=cfg.n_memory_frames, t_memory=cfg.t_memory,
        n_history=cfg.n_history, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir,
    )
    s_mean, s_std = ds.norm_dict["states"]["mean"].numpy(), ds.norm_dict["states"]["std"].numpy()
    a_mean, a_std = ds.norm_dict["actions"]["mean"].numpy(), ds.norm_dict["actions"]["std"].numpy()
    pj = Projector()
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0).to(dev)  # noqa: E731
    n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)

    def rgb(m, enc, st):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = m.decode_obs({key: enc, "states": st}, chunk_size=16)[key][0].float().clamp(0, 1)
        return [(f.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for f in x]

    # recorded clips, decoded once
    clips = []
    for ti in ds.valid_trajectories[:args.n_traj]:
        traj = ds.trajectories[ti]
        traj.load()
        lat = traj.latents[key]
        sts, acts = ds._states[ti].numpy(), ds._actions[ti].numpy()
        t0 = n_seed - 1
        n = min(args.n_steps, len(sts) - t0 - 1)
        if n < 10:
            continue
        rec_s = tt((sts[t0 + 1:t0 + 1 + n] - s_mean) / s_std)
        with torch.no_grad():
            rec_enc = model.encode_obs({f"{key}_features": tt(lat[t0 + 1:t0 + 1 + n]), "states": rec_s})[key]
            rec_rgb = rgb(model, rec_enc, rec_s)
        clips.append(dict(id=traj.traj_id, lat=lat, sts=sts, acts=acts, n=n, rec_enc=rec_enc.float(), rec_rgb=rec_rgb))
    print(f"{len(clips)} val clips, up to {args.n_steps} frames each", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for spec in args.s2:
        d, name = spec.split(":")
        s2, _ = load_stage2(d, model, name, list(args.s2_overrides) + [f"model.val_steps={args.val_steps}"], dev)
        label = f"{Path(d).parts[-3]}:{name}"
        per = {k: [] for k in ("mse",) + ENTITIES + ("cube_px",)}
        for c in clips:
            torch.manual_seed(args.seed)
            sts_n = (c["sts"] - s_mean) / s_std
            roll = StreamingRollout(model, horizon=cfg.horizon, bootstrap=cfg.eval_bootstrap)
            roll.seed({f"{key}_features": tt(c["lat"][:n_seed]), "states": tt(sts_n[:n_seed])},
                      tt((c["acts"][:n_seed] - a_mean) / a_std))
            b, n, t0 = roll.bootstrap, c["n"], n_seed - 1
            fut = c["acts"][t0:t0 + -(-n // b) * b]
            fut = tt((np.concatenate([fut, np.repeat(fut[-1:], -(-n // b) * b - len(fut), 0)]) - a_mean) / a_std)
            gen, picks = [], []
            restorer = None
            if args.restore_steps:
                from appearance import Restorer
                with torch.no_grad():
                    ref = rgb(model, model.encode_obs({f"{key}_features": tt(c["lat"][t0:t0 + 1]),
                                                       "states": tt(sts_n[t0:t0 + 1])})[key], tt(sts_n[t0:t0 + 1]))[0]
                # quality_metrics.colour_mask: appearance.colour_mask's absolute thresholds miss the hand and
                # the cube in these frames (0-43 and 0 latent cells on val 11900/12900/14900)
                restorer = Restorer(pj, c["lat"][t0], ref, c["sts"][t0], colour=colour_mask)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for i in range(0, fut.shape[1], b):
                    head0 = roll.head
                    roll.step(fut[:, i:i + b])
                    pos = range(head0 - roll.n_hist, head0 + roll.horizon)
                    gt = tt(sts_n[[min(p, len(sts_n) - 1) for p in pos]]).to(roll.last_chunk["states"].dtype)
                    roll.last_chunk["states"] = gt
                    roll.frame_buffer["states"][:, roll._buf(range(head0, head0 + b))] = \
                        gt[:, roll.n_hist:roll.n_hist + b].to(roll.frame_buffer["states"].dtype)
                    cons = None
                    if restorer is not None:
                        fut_m = c["sts"][[min(p, len(c["sts"]) - 1) for p in range(head0, head0 + roll.horizon)]]
                        cons = [restore_hold(fut_m, restorer, s2, key, s_mean, s_std, args.restore_steps)]
                    if args.best_of > 1:
                        st_m = c["sts"][[min(p, len(c["sts"]) - 1) for p in range(head0, head0 + b)]]
                        new, _, sc = best_of_n(roll, lambda m=s2, k=cons: stage2_chunk(roll, m, head0, k),
                                               lambda nw, m=s2: rgb(m, nw[key], nw["states"]), st_m, args.best_of,
                                               head0)
                        picks.append(int(np.argmax(sc)))
                        gen.append(new[key])
                    else:
                        gen.append(stage2_chunk(roll, s2, head0, cons)[key])
            gen = torch.cat(gen, 1)[:, :n]
            mse = ((gen.float() - c["rec_enc"]) ** 2).flatten(2).mean(-1)[0].cpu().numpy()
            with torch.no_grad():
                g_rgb = rgb(s2, gen, tt(sts_n[t0 + 1:t0 + 1 + n]))
            if args.save_frames is not None:
                fd = args.save_frames / label.replace(":", "_").replace(".pt", "")
                fd.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(fd / f"{c['id']}.npz", frames=np.stack(g_rgb))
            sc = [score(g, r, c["sts"][t0 + 1 + j], pj) for j, (g, r) in enumerate(zip(g_rgb, c["rec_rgb"]))]
            row = {"mse": mse, **{k: np.array([s[k] for s in sc]) for k in ENTITIES + ("cube_px",)}}
            for k, v in row.items():
                per[k].append(np.pad(v.astype(float), (0, args.n_steps - len(v)), constant_values=np.nan))
            if picks:
                print(f"  best-of-{args.best_of} picks: {np.bincount(picks, minlength=args.best_of).tolist()}", flush=True)
            print(f"  {label} {c['id']}: mse {np.nanmean(mse):.3f}  " + "  ".join(
                f"{e} {np.nanmean(row[e]):.2f}" for e in ENTITIES) + f"  cube_px {np.nanmean(row['cube_px']):.1f}", flush=True)
            if c is clips[0] or c is clips[min(2, len(clips) - 1)]:
                vid = np.concatenate([np.stack(c["rec_rgb"]), np.stack(g_rgb)], 2)
                write_video(args.out / f"{label.replace(':', '_').replace('.pt', '')}_{c['id']}.mp4", vid, fps=5)
        results[label] = {k: np.stack(v) for k, v in per.items()}
        del s2
        torch.cuda.empty_cache()

    lines = ["recorded states -> stage 2; vs recorded frames. mse: latent (lower better); "
             "robot/hand/cube: colour-mask IoU near the skeleton (higher better); cube_px: centroid error (lower better)"]
    for label, A in results.items():
        lines.append(f"\n{label}")
        lines.append(f"  {'frames':<8}{'mse':>8}" + "".join(f"{e:>8}" for e in ENTITIES) + f"{'cube_px':>9}")
        for s0, s1 in SPANS + [(0, args.n_steps)]:
            lines.append(f"  {f'{s0 + 1}-{s1}':<8}{np.nanmean(A['mse'][:, s0:s1]):>8.3f}" + "".join(
                f"{np.nanmean(A[e][:, s0:s1]):>8.2f}" for e in ENTITIES) + f"{np.nanmean(A['cube_px'][:, s0:s1]):>9.1f}")
    txt = "\n".join(lines)
    print("\n" + txt)
    (args.out / "summary.txt").write_text(txt + "\n")
    json.dump({k: {m: v.tolist() for m, v in A.items()} for k, A in results.items()},
              open(args.out / "per_frame.json", "w"))


if __name__ == "__main__":
    main()
