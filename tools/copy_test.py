"""Does stage 2 draw the opening its skeleton asks for, or copy the hand from the history frames?

Recorded val windows whose hand (or gripper) opening changes by more than --min-change between the last
history frame t and frame t + b (the chunk's last committed frame). Stage 2 renders the chunk from the
recorded frames up to t and the recorded states (as s2_eval does). Near the agent's contacts it compares
the drawn frame t + b with
    target: the recorded frame t + b (the opening the skeleton asks for)
    history: the recorded frame t (the opening before the change)
copy = d_target / (d_target + d_history): 0 follows the skeleton, 1 copies the history, 0.5 neither.
Recorded frames go through the same VAE decode as the drawn ones.

--hand-shape slide|data replaces the hand contacts in the horizon with the ones the keys make for the recorded
wrist and opening (two_stage_keyboard: slide = apply_controls, data = --data-shape), so the same windows show
whether a key-made hand is drawn open. --max-grip keeps hand windows whose contacts are that near the gripper's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.datasets.droid import PrecomputedDroid              # noqa: E402
from weaver.finetune_utils import load_finetuned                # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.hri_layout import Layout                            # noqa: E402
from weaver.wm.streaming import StreamingRollout                # noqa: E402
from quality_metrics import _projector                          # noqa: E402
from stage2_weaver import load_stage2, stage2_chunk             # noqa: E402
from two_stage_keyboard import data_shape, load_shape_bank      # noqa: E402

R = 24           # px, disk around each frame's contact midpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="runs/weaver_cube_s1p")
    ap.add_argument("--checkpoint-name", default="checkpoint40000.pt")
    ap.add_argument("--s2", default="runs/weaver_cube_s1p_s2map_fine/logs/chkpts_hri")
    ap.add_argument("--s2-name", default="checkpoint20000.pt")
    ap.add_argument("--min-change", type=float, default=0.03, help="m")
    ap.add_argument("--per-agent", type=int, default=12, help="windows per agent")
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--agents", nargs="+", default=["hand", "robot"])
    ap.add_argument("--hand-shape", choices=["recorded", "slide", "data"], default="recorded")
    ap.add_argument("--max-grip", type=float, default=None, help="m, hand contacts' midpoint to the gripper's")
    ap.add_argument("--out", type=Path, default=Path("results/copy_test"))
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--s2-overrides", nargs="*", default=[])
    args = ap.parse_args()
    dev = args.device
    args.out.mkdir(parents=True, exist_ok=True)

    # stage 1 only carries the rollout; its states are replaced by the recorded ones, so 1 step is enough
    cfg = load_eval_config(args.checkpoint, list(args.overrides) + ["model.val_steps=1"])
    model, img_keys = build_model(cfg, dev)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
    model.eval()
    model._use_precomputed_features = True
    key = img_keys[0]
    s2, _ = load_stage2(args.s2, model, args.s2_name, list(args.s2_overrides) + [f"model.val_steps={args.val_steps}"], dev)
    ds = PrecomputedDroid(
        root=cfg.dataset.path, split="val", horizon=cfg.horizon, img_keys=img_keys,
        relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
        norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None), cache_trajectories=False,
        return_language=True, return_video_frames=False, encoder_type="sd3", n_memory_frames=cfg.n_memory_frames,
        t_memory=cfg.t_memory, n_history=cfg.n_history, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir)
    s_mean, s_std = ds.norm_dict["states"]["mean"].numpy(), ds.norm_dict["states"]["std"].numpy()
    a_mean, a_std = ds.norm_dict["actions"]["mean"].numpy(), ds.norm_dict["actions"]["std"].numpy()
    L, pj = Layout.load(cfg.dataset.path), _projector()
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0).to(dev)  # noqa: E731
    n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
    b = cfg.eval_bootstrap

    def rgb(m, enc, st):
        x = m.decode_obs({key: enc, "states": st}, chunk_size=16)[key][0].float().clamp(0, 1)
        return [(f.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for f in x]

    # windows: (agent, traj index, t) with |opening(t + b) - opening(t)| > min-change, 10+ frames apart
    wins = {ag: [] for ag in args.agents}
    for ti in ds.valid_trajectories:
        traj = ds.trajectories[ti]
        ann = json.loads((Path(cfg.dataset.path) / cfg.dataset.annotation_dir / "val" / f"{traj.traj_id}.json").read_text())
        S = ds._states[ti].numpy()
        hv = np.asarray(ann["hand_valid"], bool)[:len(S)]
        for ag in wins:
            o, last = L.opening(S, ag), -99
            for t in range(n_seed - 1, len(S) - roll_len(cfg)):
                if t - last < 10 or (ag == "hand" and not hv[t:t + b + 1].all()):
                    continue
                if args.max_grip is not None and ag == "hand" and grip(L, S[t]) > args.max_grip:
                    continue
                if abs(o[t + b] - o[t]) > args.min_change:
                    wins[ag].append((ti, t, o[t + b] - o[t]))
                    last = t
    rng = np.random.default_rng(args.seed)
    for ag in wins:
        w = wins[ag]
        wins[ag] = [w[i] for i in sorted(rng.choice(len(w), min(args.per_agent, len(w)), replace=False))]
    print({ag: len(w) for ag, w in wins.items()}, flush=True)

    bank = load_shape_bank(cfg.dataset.path) if args.hand_shape == "data" else None
    rows = []
    for ag, w in wins.items():
        for ti, t, dop in w:
            traj = ds.trajectories[ti]
            traj.load()
            lat, S, A = traj.latents[key], ds._states[ti].numpy(), ds._actions[ti].numpy()
            Sn = (S - s_mean) / s_std
            K = key_hand(L, S, t, cfg.horizon, bank) if ag == "hand" and args.hand_shape != "recorded" else S
            Kn = (K - s_mean) / s_std           # what stage 2 is asked to draw
            lo = t - n_seed + 1
            torch.manual_seed(args.seed)
            roll = StreamingRollout(model, horizon=cfg.horizon, bootstrap=b)
            roll.seed({f"{key}_features": tt(lat[lo:t + 1]), "states": tt(Sn[lo:t + 1])}, tt((A[lo:t + 1] - a_mean) / a_std))
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                head0 = roll.head
                roll.step(tt((A[t:t + b] - a_mean) / a_std))
                pos = [min(lo + p, len(S) - 1) for p in range(head0 - roll.n_hist, head0 + roll.horizon)]
                gt = tt(Kn[pos]).to(roll.last_chunk["states"].dtype)
                roll.last_chunk["states"] = gt
                roll.frame_buffer["states"][:, roll._buf(range(head0, head0 + b))] = \
                    gt[:, roll.n_hist:roll.n_hist + b].to(roll.frame_buffer["states"].dtype)
                gen = stage2_chunk(roll, s2, head0)[key]
                drawn = rgb(s2, gen, tt(Kn[t + 1:t + 1 + b]))[-1]
                rec_s = tt(Sn[[t, t + b]])
                rec = rgb(model, model.encode_obs({f"{key}_features": tt(lat[[t, t + b]]), "states": rec_s})[key], rec_s)
            yy, xx = np.ogrid[:drawn.shape[0], :drawn.shape[1]]
            m = np.zeros(drawn.shape[:2], bool)
            for s in (S[t], S[t + b]):
                c = pj.pixels(s, ag)[1:].mean(0)
                m |= (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= R * R
            mad = lambda x, y: float(np.abs(x.astype(float) - y.astype(float)).mean(-1)[m].mean())   # noqa: E731
            r = dict(agent=ag, traj=traj.traj_id, t=t, opening_change_cm=round(float(dop) * 100, 1),
                     grip_cm=round(float(grip(L, S[t])) * 100, 1),
                     d_target=mad(drawn, rec[1]), d_history=mad(drawn, rec[0]), d_recorded=mad(rec[1], rec[0]))
            r["copy"] = r["d_target"] / (r["d_target"] + r["d_history"])
            rows.append(r)
            print(json.dumps(r), flush=True)
            np.savez_compressed(args.out / f"{ag}_{traj.traj_id}_{t}.npz", history=rec[0], target=rec[1], drawn=drawn,
                                skel=K[t + 1:t + 1 + b, L.agents[ag]])

    res = {}
    for ag in wins:
        rr = [r for r in rows if r["agent"] == ag]
        if rr:
            res[ag] = {"n": len(rr), **{k: float(np.mean([r[k] for r in rr])) for k in ("d_target", "d_history", "d_recorded", "copy")},
                       "closer_to_history": float(np.mean([r["d_history"] < r["d_target"] for r in rr]))}
    (args.out / "copy_test.json").write_text(json.dumps({"summary": res, "windows": rows}, indent=1))
    print(json.dumps(res, indent=1))


def roll_len(cfg):
    return cfg.horizon + 1


def grip(L, s):
    """Distance from the hand's contact midpoint to the gripper's, m."""
    p = lambda a: L.points(s[L.agents[a]], 3)[1:].mean(0)   # noqa: E731
    return float(np.linalg.norm(p("hand") - p("robot")))


def key_hand(L, S, t, horizon, bank=None):
    """S with the hand contacts of frames t+1..t+horizon made as the keys make them: the recorded wrist and
    opening, the contacts slid apart along frame t's line (apply_controls), or with ``bank`` from recorded
    shapes (--data-shape). The opening dim follows the new contacts."""
    S, sl, k = S.copy(), L.agents["hand"], L.open.start + list(L.agents).index("hand")
    p0 = L.points(S[t, sl], 3)
    mid, ax = p0[1:].mean(0) - p0[0], (p0[1] - p0[2]) / max(np.linalg.norm(p0[1] - p0[2]), 1e-6)
    f = np.arange(t + 1, min(t + 1 + horizon, len(S)))
    w, op = L.points(S[f, sl], 3)[:, 0], L.opening(S[f], "hand")[:, None]
    S[f, sl] = np.stack([w, w + mid + ax * op / 2, w + mid - ax * op / 2], 1).reshape(len(f), -1)
    if bank is not None:
        S[f, sl] = L.pose_to_model(data_shape(L.pose_from_model(S[f]), L.pose_from_model(S[t]), "hand", bank))[:, sl]
    S[f, k] = L.opening(S[f], "hand")
    return S


if __name__ == "__main__":
    main()
