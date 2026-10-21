#!/usr/bin/env python3
"""Score predicted gripper opening ``--k`` frames after each commanded close (val split).

Seeds with real frames up to where the close starts, rolls the recorded actions:

    grasp   recorded jaws still > OPEN_CM apart -- stopped by the cube
    miss    recorded jaws closed

    .venv/bin/python tools/grasp_moments.py \
        --checkpoint runs/weaver_cube/logs/chkpts_hri \
        --overrides dataset.path=data/weaver_hri_cube --out data/grasp_cube.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.datasets.droid import PrecomputedDroid          # noqa: E402
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.interactive import Normaliser                  # noqa: E402
from weaver.wm.streaming import StreamingRollout           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import HAND_SLICE, ROBOT_SLICE             # noqa: E402

AGENTS = {"robot": ROBOT_SLICE, "hand": HAND_SLICE}
CLOSED_CM, OPEN_CM = 1.5, 3.0


def opening(x: np.ndarray, sl: slice) -> np.ndarray:
    """Distance between the two contacts, cm. x: (..., 18) in metres."""
    p = x[..., sl]
    return np.linalg.norm(p[..., 3:6] - p[..., 6:9], axis=-1) * 100


def find_moments(states: np.ndarray, actions: np.ndarray, k: int, gap: int = 10,
                 max_back: int = 8):
    """-> [(agent, t0)]: t0 = frame where each commanded close starts, jaws open."""
    out = []
    for ag, sl in AGENTS.items():
        co, so = opening(actions, sl), opening(states, sl)
        last = -gap
        for t in range(2, len(states) - 1):
            if not (co[t] < CLOSED_CM <= co[t - 1]) or t - last < gap:
                continue
            last = t
            t0 = t
            while t0 > 1 and t - t0 < max_back and co[t0 - 1] - co[t0] > 0.05:
                t0 -= 1
            if so[t0] > OPEN_CM and t0 + k < len(states):
                out.append((ag, t0))
    return out


def give_real_frames(model, roll, traj, img_keys, lo: int, device: str) -> None:
    """Overwrite the frames the last step() produced with the recorded ones."""
    rel = list(range(roll.head - roll.bootstrap, roll.head))
    src = [min(lo + r, len(traj.latents[img_keys[0]]) - 1) for r in rel]
    feats = {f"{k}_features": torch.from_numpy(np.ascontiguousarray(traj.latents[k][src]))
             .float().unsqueeze(0).to(device) for k in img_keys}
    feats["states"] = roll.frame_buffer["states"][:, roll._buf(rel)]
    enc = model.encode_obs(feats)
    for k in img_keys:
        roll.frame_buffer[k][:, roll._buf(rel)] = enc[k].to(roll.frame_buffer[k].dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=12, help="frames after the close to score")
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--samples", type=int, default=1, help="rollouts per moment")
    ap.add_argument("--out", type=Path, default=None, help="per-moment results (json)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_eval_config(args.checkpoint,
                           list(args.overrides) + [f"model.val_steps={args.val_steps}"])
    model, img_keys = build_model(cfg, args.device)
    load_finetuned(model, args.checkpoint, cfg,
                   checkpoint_name=args.checkpoint_name, device=args.device)
    model.eval()
    model._use_precomputed_features = True
    norm = Normaliser(cfg.dataset.norm_stats_path, args.device, cfg.dataset.path)

    enc = "sd3" if "stable-diffusion-3" in cfg.im_encoder.name else "svd"
    ds = PrecomputedDroid(
        root=cfg.dataset.path, split="val", horizon=cfg.horizon, img_keys=img_keys,
        relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
        norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None),
        cache_trajectories=False, return_language=True, return_video_frames=False,
        encoder_type=enc, n_memory_frames=cfg.n_memory_frames, t_memory=cfg.t_memory,
        n_history=cfg.n_history, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir,
    )
    n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
    # States-only models get the recorded frames as history.
    states_only = getattr(model, "_states_only", False)

    results = []
    for ti in ds.valid_trajectories:
        traj = ds.trajectories[ti]
        traj.load()
        sts, acts = ds._states[ti].numpy(), ds._actions[ti].numpy()   # metres
        for ag, t0 in find_moments(sts, acts, args.k):
            lo = max(0, t0 + 1 - n_seed)
            obs = {f"{key}_features": torch.from_numpy(np.ascontiguousarray(
                       traj.latents[key][lo:t0 + 1])).float().unsqueeze(0).to(args.device)
                   for key in img_keys}
            obs["states"] = ((torch.from_numpy(sts[lo:t0 + 1]).to(args.device) - norm.s_mean)
                             / norm.s_std).unsqueeze(0)
            seed_a = norm.norm_action(torch.from_numpy(acts[lo:t0 + 1]).to(args.device)).unsqueeze(0)
            # acts[t] produces frame t+1.
            n_roll = -(-args.k // cfg.eval_bootstrap) * cfg.eval_bootstrap
            fut = acts[t0:t0 + n_roll]
            if len(fut) < n_roll:
                fut = np.concatenate([fut, np.repeat(fut[-1:], n_roll - len(fut), 0)])
            fut = norm.norm_action(torch.from_numpy(fut).to(args.device)).unsqueeze(0)

            preds = []
            for _ in range(args.samples):
                roll = StreamingRollout(model, horizon=cfg.horizon, bootstrap=cfg.eval_bootstrap)
                roll.seed(obs, seed_a)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for i in range(0, n_roll, roll.bootstrap):
                        roll.step(fut[:, i:i + roll.bootstrap])
                        if states_only:
                            give_real_frames(model, roll, traj, img_keys, lo, args.device)
                s = norm.denorm_state(roll.latest_states(n_roll))[0].float().cpu().numpy()
                preds.append(float(opening(s[args.k - 1], AGENTS[ag])))

            gt = float(opening(sts[t0 + args.k], AGENTS[ag]))
            r = dict(traj=int(traj.traj_id), agent=ag, t0=int(t0), kind="grasp" if gt > OPEN_CM else "miss",
                     gt=gt, pred=float(np.mean(preds)), preds=preds,
                     open_before=float(opening(sts[t0], AGENTS[ag])))
            results.append(r)
            print(f"{r['traj']} t0={t0:3d} {ag:5s} {r['kind']:5s} gt {gt:4.1f}cm  pred {r['pred']:4.1f}cm", flush=True)

    print(f"\nopening {args.k} frames after a commanded close (cm)")
    print(f"{'agent':<6} {'kind':<6} {'n':>3} {'recorded':>9} {'predicted':>10} {'|error|':>8}")
    for ag in AGENTS:
        for kind in ("grasp", "miss"):
            rs = [r for r in results if r["agent"] == ag and r["kind"] == kind]
            if not rs:
                continue
            gt = np.array([r["gt"] for r in rs]); pr = np.array([r["pred"] for r in rs])
            print(f"{ag:<6} {kind:<6} {len(rs):>3} {gt.mean():>8.1f} {pr.mean():>10.1f} "
                  f"{np.abs(pr - gt).mean():>8.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
