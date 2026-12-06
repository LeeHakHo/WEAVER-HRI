#!/usr/bin/env python3
"""Check the stage-2 decoder's region constraints on recorded val clips.

Each anchor frame t is decoded to t+k (k = 1..H) from the recorded states, three ways:

    plain   ordinary sampling
    hold    cube tokens fixed to the anchor's, only where the cube is recorded static
    regen   everything but the hand fixed to ``plain``, the hand redrawn with fresh noise

and compared with the recorded latent, inside and outside each region.

    .venv/bin/python tools/region_fix_eval.py --decoder runs/decoder/dec_s1p_40000/best.pt \
        --data-root data/weaver_hri_cube_v3p --checkpoint runs/weaver_cube_s1p/logs/chkpts_hri \
        --checkpoint-name checkpoint40000.pt --out data/viz/constraint/region_fix.jpg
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
from region_mask import Projector                             # noqa: E402
from skel_decoder import SkelDecoder, from_tokens, to_tokens  # noqa: E402

STATIC_CM = 0.5


def load_decoder(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    dec = SkelDecoder(d=a["d"], depth=a["depth"], horizon=a["horizon"],
                      n_scalars=a.get("n_scalars", 0), point_dim=a.get("point_dim", 3)).to(dev).eval()
    dec.load_state_dict(ck["model"])
    stats = [torch.from_numpy(np.asarray(x)).float().to(dev) for x in (ck["lat_mean"], ck["lat_std"])]
    return dec, a["horizon"], stats


def region_mse(x, gt, mask):
    """mean squared error per sample over the masked tokens; x, gt (B, 240, 64), mask (B, 240)."""
    e = ((x - gt) ** 2).mean(-1)
    return (e * mask).sum(-1) / mask.sum(-1).clamp(min=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--checkpoint", default=None, help="stage-1 checkpoint, only to decode latents for --out")
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(args.seed)

    dec, H, (l_mean, l_std) = load_decoder(args.decoder, dev)
    norm = json.loads((args.data_root / "norm_stats_cmd.json").read_text())["norm_stats"]["state"]
    s_mean, s_std = np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)
    pj = Projector()
    cube = slice(12, 14)

    acc = {k: [] for k in ["hold_in_plain", "hold_in_hold", "hold_out_plain", "hold_out_hold",
                           "regen_in_plain", "regen_in_regen", "regen_out_diff"]}
    show = None
    for f in sorted((args.data_root / "annotation_rewards" / "val").glob("*.json")):
        a = json.loads(f.read_text())
        S = np.asarray(a["states"], np.float32)
        hv = np.asarray(a["hand_valid"], bool)
        ov = np.asarray(a["object_valid"])[:, 0].astype(bool)
        lat = torch.from_numpy(np.load(args.data_root / a["sd3_latent_path"])["latents"][0].astype(np.float32)).to(dev)
        tok = to_tokens((lat - l_mean) / l_std)                                  # (T, 240, 64)
        sn = torch.from_numpy((S - s_mean) / s_std).to(dev)
        for t in range(0, len(S) - H, args.stride):
            ks = torch.arange(1, H + 1, device=dev)
            anc = tok[t].expand(H, -1, -1)
            s_a, s_t, gt = sn[t].expand(H, -1), sn[t + 1:t + H + 1], tok[t + 1:t + H + 1]
            plain = dec.sample(anc, s_a, s_t, ks, steps=args.steps)

            # hold: cube static over the window and tracked
            moved = np.linalg.norm(S[t + 1:t + H + 1, cube] - S[t, cube], axis=1) * 100
            if ov[t:t + H + 1].all() and moved.max() < STATIC_CM:
                m = torch.from_numpy(pj.token_mask(S[t], "cube", margin=1)).to(dev).expand(H, -1)
                held = dec.sample(anc, s_a, s_t, ks, steps=args.steps, fix_mask=m, fix_value=anc)
                acc["hold_in_plain"] += region_mse(plain, gt, m).tolist()
                acc["hold_in_hold"] += region_mse(held, gt, m).tolist()
                acc["hold_out_plain"] += region_mse(plain, gt, ~m).tolist()
                acc["hold_out_hold"] += region_mse(held, gt, ~m).tolist()

            # regen: hand region redrawn, the rest kept
            if hv[t + 1:t + H + 1].all():
                m = torch.stack([torch.from_numpy(pj.token_mask(S[t + 1 + j], "hand", margin=1))
                                 for j in range(H)]).to(dev)
                redrawn = dec.sample(anc, s_a, s_t, ks, steps=args.steps, fix_mask=~m, fix_value=plain)
                acc["regen_in_plain"] += region_mse(plain, gt, m).tolist()
                acc["regen_in_regen"] += region_mse(redrawn, gt, m).tolist()
                acc["regen_out_diff"] += region_mse(redrawn, plain, ~m).tolist()
                if show is None:
                    show = (gt[-1], plain[-1], redrawn[-1], m[-1])

    for k, v in acc.items():
        print(f"{k:16s} n={len(v):5d}  mean {np.mean(v):.4f}  median {np.median(v):.4f}" if v else f"{k}: none")

    if args.out and args.checkpoint and show is not None:
        from weaver.finetune_utils import load_finetuned
        from weaver.generate_views import build_model, load_eval_config
        cfg = load_eval_config(args.checkpoint, [])
        model, img_keys = build_model(cfg, dev)
        load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
        model.eval()
        model._use_precomputed_features = True
        key = img_keys[0]
        gt, plain, redrawn, m = show
        z = from_tokens(torch.stack([gt, plain, redrawn])) * l_std + l_mean
        st = torch.zeros(3, 1, len(s_mean), device=dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc = model.encode_obs({f"{key}_features": z[:, None], "states": st})
            img = model.decode_obs({key: enc[key], "states": st})[key][:, 0].float().clamp(0, 1)
        ims = [(i.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1].copy() for i in img]
        grid = m.view(12, 20).cpu().numpy()
        for r, c in zip(*np.nonzero(grid)):
            cv2.rectangle(ims[2], (c * 16, r * 16), (c * 16 + 15, r * 16 + 15), (0, 200, 0), 1)
        for im, name in zip(ims, ["recorded", "plain", "hand redrawn"]):
            cv2.putText(im, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), np.concatenate(ims, axis=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
