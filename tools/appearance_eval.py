#!/usr/bin/env python3
"""Does pasting the reference look keep the decoder's cube and gripper sharp?

For each recorded push/grasp in val the skeleton decoder renders the next
frames from the recorded states, chunk by chunk with its own last frame as the
anchor (as in a rollout), plain and with ``appearance.Restorer`` holding the
pasted cells for the first ``--fix-steps`` denoising steps. Scored against the
recorded frames: latent error in the pasted cells, and sharpness (Laplacian
variance) around the cube relative to the recording.

    .venv/bin/python tools/appearance_eval.py --checkpoint runs/weaver_cube_s1p/logs/chkpts_hri \
        --checkpoint-name checkpoint40000.pt --decoder runs/decoder/dec_s1p_40000/best.pt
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
from appearance import Restorer                              # noqa: E402
from region_fix_eval import load_decoder                     # noqa: E402
from region_mask import Projector                            # noqa: E402
from relation_eval import find_events                        # noqa: E402
from skel_decoder import from_tokens, to_tokens              # noqa: E402
from weaver.finetune_utils import load_finetuned             # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402

CHUNK = 5
SPANS = [(0, 5), (5, 10), (10, 20)]


def sharp(img, uv, r=20):
    u, v = (int(x) for x in uv)
    crop = img[max(v - r, 0):v + r, max(u - r, 0):u + r]
    return cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() if crop.size else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--data-root", type=Path, default=Path("data/weaver_hri_cube_v3p"))
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--lead", type=int, default=1)
    ap.add_argument("--fix-steps", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/viz/constraint/appearance.jpg"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device

    cfg = load_eval_config(args.checkpoint, [])
    model, img_keys = build_model(cfg, dev)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
    model.eval()
    model._use_precomputed_features = True
    key = img_keys[0]
    dec, _, (l_mean, l_std) = load_decoder(args.decoder, dev)
    norm = json.loads((args.data_root / "norm_stats_cmd.json").read_text())["norm_stats"]["state"]
    s_mean, s_std = np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)
    pj = Projector()

    @torch.no_grad()
    def rgb(z):
        """raw (T, 60, 256) -> list of RGB uint8."""
        st = torch.zeros(1, len(z), len(s_mean), device=dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            e = model.encode_obs({f"{key}_features": z[None].float(), "states": st})
            img = model.decode_obs({key: e[key], "states": st}, chunk_size=16)[key][0].float().clamp(0, 1)
        return [(x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in img]

    modes = ["plain"] + [f"fix{k}" for k in args.fix_steps]
    stats = {m: {"cube": [], "robot": [], "sharp": []} for m in modes}
    shows = []
    for f in sorted((args.data_root / "annotation_rewards" / "val").glob("*.json")):
        a = json.loads(f.read_text())
        S = np.asarray(a["states"], np.float32)
        hv = np.asarray(a["hand_valid"], bool)
        ov = np.asarray(a["object_valid"])[:, 0].astype(bool)
        lat = torch.from_numpy(np.load(args.data_root / a["sd3_latent_path"])["latents"][0].astype(np.float32)).to(dev)
        for ag, kind, e0, e1, _ in find_events(S, hv, ov):
            t0 = e0 - args.lead
            n = args.frames
            if t0 < 0 or t0 + n >= len(S):
                continue
            ref_rgb = rgb(lat[t0:t0 + 1])[0]
            rest = Restorer(pj, lat[t0].cpu().numpy(), ref_rgb, S[t0])
            gt_rgb = rgb(lat[t0 + 1:t0 + 1 + n])
            gt_tok = to_tokens((lat[t0 + 1:t0 + 1 + n] - l_mean) / l_std)
            sn = torch.from_numpy((S - s_mean) / s_std).to(dev)
            cells = {e: torch.stack([rest.fix(S[t0 + 1 + j:t0 + 2 + j], l_mean, l_std, (e,), dev)[0][0]
                                     for j in range(n)]) for e in ("cube", "robot")}
            gens = {}
            for m in modes:
                torch.manual_seed(args.seed)
                anc_raw, anc_t, out = lat[t0], t0, []
                for c0 in range(0, n, CHUNK):
                    ts = list(range(t0 + 1 + c0, t0 + 1 + min(c0 + CHUNK, n)))
                    b = len(ts)
                    anc = to_tokens(((anc_raw - l_mean) / l_std)[None]).expand(b, -1, -1)
                    kw = {}
                    if m != "plain":
                        fm, fv = rest.fix(S[ts], l_mean, l_std, device=dev)
                        kw = dict(fix_mask=fm, fix_value=fv, fix_steps=int(m[3:]))
                    x = dec.sample(anc, sn[anc_t].expand(b, -1), sn[ts], torch.arange(1, b + 1, device=dev),
                                   steps=args.steps, **kw)
                    out.append(x)
                    anc_raw, anc_t = (from_tokens(x[-1]) * l_std + l_mean), ts[-1]
                x = torch.cat(out)
                for e in ("cube", "robot"):
                    err = (((x - gt_tok) ** 2) * cells[e]).sum((1, 2)) / cells[e].sum((1, 2)).clamp(min=1)
                    stats[m][e].append(np.where(cells[e].any(-1).any(-1).cpu().numpy(), err.cpu().numpy(), np.nan))
                ims = rgb(from_tokens(x) * l_std + l_mean)
                cube_uv = [pj.pixels(S[t0 + 1 + j], "cube")[0] for j in range(n)]
                stats[m]["sharp"].append(np.array([sharp(ims[j], cube_uv[j]) / max(sharp(gt_rgb[j], cube_uv[j]), 1e-6)
                                                   for j in range(n)]))
                gens[m] = ims
            print(f"{f.stem} {ag} {kind} {e0}-{e1}: " + "  ".join(
                f"{m} cube {np.nanmean(stats[m]['cube'][-1]):.3f} robot {np.nanmean(stats[m]['robot'][-1]):.3f} "
                f"sharp {np.nanmean(stats[m]['sharp'][-1]):.2f}" for m in modes), flush=True)
            if len(shows) < 4:
                shows.append((gt_rgb, gens, [pj.pixels(S[t0 + 1 + j], "cube")[0] for j in range(n)]))

    print("\nlatent error in the pasted cells (lower is better), cube sharpness / recorded (1 = as sharp)")
    for m in modes:
        A = {k: np.stack(v) for k, v in stats[m].items()}
        print(f"{m:6s} " + "  ".join(
            f"frames {s0 + 1}-{s1}: cube {np.nanmean(A['cube'][:, s0:s1]):.3f} robot {np.nanmean(A['robot'][:, s0:s1]):.3f} "
            f"sharp {np.nanmean(A['sharp'][:, s0:s1]):.2f}" for s0, s1 in SPANS))

    # crops around the cube: rows recorded / modes, columns frames
    cols = [4, 9, 14, 19]
    tiles = []
    for gt, gens, uv in shows:
        for name, ims in [("rec", gt)] + list(gens.items()):
            row = []
            for j in cols:
                u, v = (int(np.clip(c, 48, lim - 48)) for c, lim in zip(uv[j], (320, 192)))
                crop = cv2.resize(ims[j][v - 48:v + 48, u - 48:u + 48], (192, 192), interpolation=cv2.INTER_NEAREST)
                crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                cv2.putText(crop, f"{name} {j + 1}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                row.append(crop)
            tiles.append(np.concatenate(row, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.concatenate(tiles, 0))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
