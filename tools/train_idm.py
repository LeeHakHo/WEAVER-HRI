#!/usr/bin/env python3
"""Train the inverse-dynamics model (``tools/idm.py``) on the robot episodes in data/idm.

Eval: midpoint/opening error (cm) vs. "still" and "next"-frame baselines, and without images.

    .venv/bin/python tools/train_idm.py --exp idm_base
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from idm import IDM, Episode, robot_episodes, skeleton_features, split_ranges, targets, window_index  # noqa: E402



def build_split(episodes: list[Episode], split: str, args, device: str) -> dict:
    """Every window of one split, stacked on the device."""
    pts, val, img, tgt, nxt = [], [], [], [], []
    for ep in episodes:
        lo, hi = split_ranges(len(ep), args.eval_frac)[split]
        t = np.arange(lo, hi)
        w = window_index(t, args.past, args.future, lo, hi)
        pts.append(ep.points[w]); val.append(ep.point_valid[w])
        tgt.append(np.stack([ep.points[t], ep.cmd[t]], axis=1))
        nxt.append(ep.points[np.minimum(t + 1, hi - 1)])
        if ep.img is not None:
            img.append(ep.img[w])
    as_t = lambda xs: torch.from_numpy(np.concatenate(xs)).to(device)
    now_cmd = as_t(tgt)
    out = {"points": as_t(pts), "valid": as_t(val),
           "target": targets(now_cmd[:, 0], now_cmd[:, 1]),
           "next": targets(now_cmd[:, 0], as_t(nxt))}
    out["img"] = as_t(img).float() if img else None
    return out


def augment(points: torch.Tensor, valid: torch.Tensor, args) -> tuple[torch.Tensor, torch.Tensor]:
    """Point jitter, random invalid/offset points, and contiguous contact dropouts."""
    B, W, _ = valid.shape
    dev = valid.device
    points = points + torch.randn_like(points) * args.noise_cm
    drop = torch.rand(valid.shape, device=dev) < args.drop_prob
    points = points + torch.randn_like(points) * args.drop_noise_cm * drop.unsqueeze(-1)

    span = torch.rand(B, device=dev) < args.span_prob
    length = torch.randint(1, W + 1, (B,), device=dev)
    start = (torch.rand(B, device=dev) * (W - length + 1)).long()
    steps = torch.arange(W, device=dev)
    in_span = span[:, None] & (steps >= start[:, None]) & (steps < (start + length)[:, None])
    # Mostly drop contact_a.
    which = torch.where(torch.rand(B, device=dev) < 0.8, 1, 2)
    mask = torch.zeros_like(drop)
    mask[torch.arange(B, device=dev), :, which] = in_span
    offset = torch.randn(B, 1, 1, 3, device=dev) * args.drop_noise_cm
    points = points + offset * mask.unsqueeze(-1)
    return points, valid * ~(drop | mask)


@torch.no_grad()
def evaluate(model: IDM, data: dict, batch: int) -> dict:
    """Per method: [midpoint error, opening error], cm."""
    model.eval()
    preds = {"model": [], "model_no_img": []}
    for i in range(0, len(data["target"]), batch):
        sl = slice(i, i + batch)
        skel = skeleton_features(data["points"][sl], data["valid"][sl], model.centre)
        img = data["img"][sl] if data["img"] is not None else None
        preds["model"].append(model.predict_cm(skel, img))
        if img is not None:
            preds["model_no_img"].append(model.predict_cm(skel, None))
    model.train()
    tgt = data["target"]
    preds = {k: torch.cat(v) for k, v in preds.items() if v}
    preds["still"] = torch.zeros_like(tgt)
    preds["next"] = data["next"]
    return {k: [(p[:, :3] - tgt[:, :3]).norm(dim=-1).mean().item(),
                (p[:, 3] - tgt[:, 3]).abs().mean().item()] for k, p in preds.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/idm"))
    ap.add_argument("--out", type=Path, default=Path("runs/idm"))
    ap.add_argument("--exp", default="idm_base")
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--past", type=int, default=4, help="frames before t (5 fps)")
    ap.add_argument("--future", type=int, default=4, help="frames after t")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--img-keep", type=float, default=0.7,
                    help="probability a training sample sees its images; the rest "
                         "train the skeleton-only path the hand may need")
    ap.add_argument("--noise-cm", type=float, default=0.3)
    ap.add_argument("--drop-prob", type=float, default=0.15)
    ap.add_argument("--drop-noise-cm", type=float, default=1.5)
    ap.add_argument("--span-prob", type=float, default=0.5)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5, help="epochs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = not args.no_images
    out = args.out / args.exp
    out.mkdir(parents=True, exist_ok=True)

    names = robot_episodes(args.root)
    episodes = [Episode(args.root, n, images) for n in names]
    train = build_split(episodes, "train", args, device)
    evald = build_split(episodes, "eval", args, device)
    print(f"episodes {names}\ntrain {len(train['target'])} windows, eval {len(evald['target'])}, "
          f"window {args.past}+1+{args.future}, images {images}")

    model = IDM(args.past, args.future, images, d=args.d, layers=args.layers).to(device)
    skel_all = skeleton_features(train["points"], train["valid"], model.centre).flatten(0, 1)
    model.x_mean.copy_(skel_all.mean(0)); model.x_std.copy_(skel_all.std(0).clamp(min=1e-3))
    model.y_mean.copy_(train["target"].mean(0)); model.y_std.copy_(train["target"].std(0).clamp(min=1e-3))
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(train["target"])
    steps_per_epoch = math.ceil(n / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup)
                                              * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))

    log = open(out / "log.jsonl", "a")
    best, step, t0 = float("inf"), 0, time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        run = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            pts, val = augment(train["points"][idx], train["valid"][idx], args)
            skel = skeleton_features(pts, val, model.centre)
            img = keep = None
            if images:
                img = train["img"][idx]
                keep = (torch.rand(len(idx), device=device) < args.img_keep).float()
            pred = model(skel, img, keep)
            y = (train["target"][idx] - model.y_mean) / model.y_std
            loss = F.smooth_l1_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run += loss.item() * len(idx)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = evaluate(model, evald, args.batch)
            score = float(np.mean(m["model"]))
            fmt = lambda v: " ".join(f"{x:.2f}" for x in v)
            print(f"ep {epoch:3d} step {step:5d} loss {run / n:.4f} | eval cm [mid/opening]"
                  f"  model {fmt(m['model'])}"
                  + (f"  no-img {fmt(m['model_no_img'])}" if "model_no_img" in m else "")
                  + f"  still {fmt(m['still'])}  next {fmt(m['next'])}  ({time.time() - t0:.0f}s)")
            log.write(json.dumps({"epoch": epoch, "step": step, "loss": run / n, **m}) + "\n"); log.flush()
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "args": vars(args) | {"root": str(args.root),
                            "out": str(args.out)}, "episodes": names, "epoch": epoch, "eval": m},
                           out / "best.pt")
    print(f"best eval mean {best:.2f} cm -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
