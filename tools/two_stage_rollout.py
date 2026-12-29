#!/usr/bin/env python3
"""Roll the two-stage model on a val clip with recorded actions; score predicted states.

``--frames``: decoded (skel decoder), real (recorded frames), weaver (stage-2 WEAVER).

    .venv/bin/python tools/two_stage_rollout.py \
        --checkpoint runs/weaver_cube_s1/logs/chkpts_hri \
        --decoder runs/decoder/dec_s1/best.pt --traj-index 0 --out data/viz/two_stage_0.mp4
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
from weaver.hri_layout import Layout                       # noqa: E402
from weaver.wm.streaming import StreamingRollout           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skel_decoder import SkelDecoder, from_tokens, to_tokens   # noqa: E402
from stage2_weaver import load_stage2, stage2_chunk             # noqa: E402
from hri_common import write_video                               # noqa: E402
from quality_metrics import lpips_score                          # noqa: E402



def rollout_clip(args, cfg, model, key, ds, traj_index, s2, dec, L, out):
    """Roll one val clip on its recorded actions -> {"traj", "err_cm" (n, parts), "lpips" (n,) or None}."""
    dev = args.device
    if args.seed is not None:
        torch.manual_seed(args.seed)
    ti = ds.valid_trajectories[traj_index % len(ds.valid_trajectories)]
    traj = ds.trajectories[ti]
    traj.load()
    lat = traj.latents[key]                                      # (T, 60, 256)
    sts, acts = ds._states[ti].numpy(), ds._actions[ti].numpy()  # metres
    s_mean, s_std = ds.norm_dict["states"]["mean"].numpy(), ds.norm_dict["states"]["std"].numpy()
    a_mean, a_std = ds.norm_dict["actions"]["mean"].numpy(), ds.norm_dict["actions"]["std"].numpy()

    n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
    lo, t0 = args.start, args.start + n_seed - 1                 # seed = lo .. t0
    n_steps = min(args.n_steps, len(sts) - t0 - 1)
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0).to(dev)  # noqa: E731
    obs = {f"{key}_features": tt(lat[lo:t0 + 1]), "states": tt((sts[lo:t0 + 1] - s_mean) / s_std)}
    roll = StreamingRollout(model, horizon=cfg.horizon, bootstrap=cfg.eval_bootstrap)
    roll.seed(obs, tt((acts[lo:t0 + 1] - a_mean) / a_std))
    if dec is not None:
        dec, l_mean, l_std = dec

    b = roll.bootstrap
    n_roll = -(-n_steps // b) * b
    fut = acts[t0:t0 + n_roll]
    fut = np.concatenate([fut, np.repeat(fut[-1:], n_roll - len(fut), 0)])
    fut = tt((fut - a_mean) / a_std)
    want_frames = out is not None or args.json is not None

    # Dataset-layout latents of every frame so far, by rollout position.
    raw = [torch.from_numpy(np.ascontiguousarray(lat[lo + r])).float().to(dev) for r in range(roll.head)]
    pred_states, frames = [], []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(0, n_roll, b):
            anchor = roll.head - 1                               # last frame before this chunk
            roll.step(fut[:, i:i + b])
            rel = list(range(roll.head - b, roll.head))
            new_s = roll.frame_buffer["states"][:, roll._buf(rel)].float()      # normalised
            pred_states.append(new_s[0].cpu().numpy() * s_std + s_mean)
            if s2 is not None:
                new = stage2_chunk(roll, s2, anchor + 1)                         # writes the buffer
                if want_frames:
                    frames.append(s2.decode_obs({key: new[key], "states": new_s}, chunk_size=16)[key][0].float().cpu())
                continue
            if dec is None:
                z = torch.from_numpy(np.ascontiguousarray(
                    lat[[min(lo + r, len(lat) - 1) for r in rel]])).float().to(dev)
            else:
                anc_tok = to_tokens(((raw[anchor] - l_mean) / l_std)[None]).expand(b, -1, -1)
                s_anc = roll.frame_buffer["states"][:, roll._buf([anchor])[0]].float().expand(b, -1)
                k = torch.arange(1, b + 1, device=dev)
                out_ = dec.sample(anc_tok, s_anc, new_s[0], k, steps=args.decoder_steps).float()
                z = from_tokens(out_) * l_std + l_mean                           # (b, 60, 256)
            raw.extend(z)
            enc_ = model.encode_obs({f"{key}_features": z[None], "states": new_s})
            roll.frame_buffer[key][:, roll._buf(rel)] = enc_[key].to(roll.frame_buffer[key].dtype)
            if want_frames:
                frames.append(model.decode_obs({key: enc_[key], "states": new_s}, chunk_size=16)[key][0].float().cpu())

    pred = np.concatenate(pred_states)[:n_steps]
    rec = sts[t0 + 1:t0 + 1 + n_steps]
    print(f"val trajectory {traj.traj_id}, frames {t0 + 1}..{t0 + n_steps}, stage-1 history: {args.frames}, "
          f"{b} frames per chunk\n")
    parts = {**L.agents, **({"cube": L.cube} if L.has_cube else {})}
    print(f"{'frames':<8}" + "".join(f"{p:>10}" for p in parts) + f"{'r_open':>10}{'h_open':>10}"
          "   (mean point / opening error vs recorded, cm)")
    for a0 in range(0, n_steps, 8):
        a1 = min(a0 + 8, n_steps)
        row = []
        for sl in parts.values():
            d = (pred[a0:a1, sl] - rec[a0:a1, sl]).reshape(a1 - a0, -1, L.d)
            row.append(np.linalg.norm(d, axis=-1).mean() * 100)
        for a in L.agents:
            row.append(np.abs(L.opening(pred[a0:a1], a) - L.opening(rec[a0:a1], a)).mean() * 100)
        print(f"{f'{a0}-{a1}':<8}" + "".join(f"{v:>10.2f}" for v in row))
    err = np.stack([np.linalg.norm((pred[:, sl] - rec[:, sl]).reshape(n_steps, -1, L.d), axis=-1).mean(1) * 100
                    for sl in parts.values()], 1)                               # (n, parts) cm

    lp = None
    if want_frames:
        gen = torch.cat(frames)[:n_steps]                                       # (T, C, H, W)
        rec_s = tt((rec - s_mean) / s_std)
        real_enc = model.encode_obs({f"{key}_features": tt(lat[t0 + 1:t0 + 1 + n_steps]), "states": rec_s})
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            real = model.decode_obs(real_enc, chunk_size=16)[key][0].float().cpu()
        u8 = lambda x: (x.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)  # noqa: E731
        g8, r8 = u8(gen), u8(real)
        lp = [lpips_score(g, r, dev) for g, r in zip(g8, r8)]
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            write_video(out, np.concatenate([r8, g8], axis=2), fps=5)
            print(f"\nwrote {out}")
    return {"traj": str(traj.traj_id), "err_cm": err.tolist(), "lpips": lp, "parts": list(parts)}


def summarise(clips: list[dict], b: int) -> dict:
    """Mean error by position in the chunk (1..b) and over all frames, across clips; printed and returned."""
    parts = clips[0]["parts"]
    err = np.concatenate([np.asarray(c["err_cm"]) for c in clips])
    pos = np.concatenate([np.arange(len(c["err_cm"])) % b + 1 for c in clips])
    lp = np.concatenate([c["lpips"] for c in clips]) if clips[0]["lpips"] is not None else None
    print(f"\n{len(clips)} clips, {b} frames per chunk: error vs recorded by position in the chunk "
          "(state cm, LPIPS)")
    print(f"{'pos':<6}" + "".join(f"{p:>8}" for p in parts) + ("   lpips" if lp is not None else ""))
    rows = {}
    for name, m in [*((str(k), pos == k) for k in range(1, b + 1)), ("all", pos > 0)]:
        r = {p: float(err[m, j].mean()) for j, p in enumerate(parts)}
        if lp is not None:
            r["lpips"] = float(lp[m].mean())
        rows[name] = r
        print(f"{name:<6}" + "".join(f"{r[p]:>8.2f}" for p in parts) + (f"{r['lpips']:>8.3f}" if lp is not None else ""))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--decoder", type=Path, default=None)
    ap.add_argument("--frames", choices=["decoded", "real", "weaver"], default="decoded")
    ap.add_argument("--s2", default=None, help="stage-2 WEAVER checkpoint dir (--frames weaver)")
    ap.add_argument("--s2-name", default="checkpoint.pt")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--s2-overrides", nargs="*", default=[], help="stage-2 config overrides, e.g. model.skel_map=...")
    ap.add_argument("--traj-index", type=int, nargs="+", default=[0], help="val clips (one model load for all)")
    ap.add_argument("--start", type=int, default=0, help="first frame of the seed window")
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--decoder-steps", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None,
                    help="side-by-side video (recorded | rolled out); x_<traj-index>.mp4 for several clips")
    ap.add_argument("--json", type=Path, default=None,
                    help="per-frame error vs recorded (state cm, frame LPIPS) and its mean by position in the chunk")
    ap.add_argument("--seed", type=int, default=None, help="reseed the noise at the start of each clip")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.frames == "decoded" and args.decoder is None:
        raise SystemExit("--frames decoded needs --decoder")
    if args.frames == "weaver" and args.s2 is None:
        raise SystemExit("--frames weaver needs --s2")
    dev = args.device

    cfg = load_eval_config(args.checkpoint, list(args.overrides) + [f"model.val_steps={args.val_steps}"])
    model, img_keys = build_model(cfg, dev)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
    model.eval()
    model._use_precomputed_features = True
    key = img_keys[0]

    enc = "sd3" if "stable-diffusion-3" in cfg.im_encoder.name else "svd"
    ds = PrecomputedDroid(
        root=cfg.dataset.path, split="val", horizon=cfg.horizon, img_keys=img_keys,
        relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
        norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None),
        cache_trajectories=False, return_language=True, return_video_frames=False,
        encoder_type=enc, n_memory_frames=cfg.n_memory_frames, t_memory=cfg.t_memory,
        n_history=cfg.n_history, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir,
    )
    dec = s2 = None
    if args.frames == "weaver":
        s2, _ = load_stage2(args.s2, model, args.s2_name,
                            list(args.s2_overrides) + [f"model.val_steps={args.val_steps}"], dev)
    if args.frames == "decoded":
        ck = torch.load(args.decoder, map_location=dev, weights_only=False)
        a = ck["args"]
        net = SkelDecoder(d=a["d"], depth=a["depth"], horizon=a["horizon"],
                          n_scalars=a.get("n_scalars", 0), point_dim=a.get("point_dim", 3)).to(dev).eval()
        net.load_state_dict(ck["model"])
        dec = (net, *(torch.from_numpy(np.asarray(x)).float().to(dev) for x in (ck["lat_mean"], ck["lat_std"])))

    L = Layout.load(cfg.dataset.path)
    clips = []
    for idx in args.traj_index:
        out = args.out
        if out is not None and len(args.traj_index) > 1:
            out = out.with_name(f"{out.stem}_{idx}{out.suffix}")
        clips.append(rollout_clip(args, cfg, model, key, ds, idx, s2, dec, L, out))
    if args.json is not None:
        b = cfg.eval_bootstrap or cfg.horizon
        res = {"bootstrap": b, "val_steps": args.val_steps, "n_steps": args.n_steps, "frames": args.frames,
               "by_pos": summarise(clips, b), "clips": clips}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
