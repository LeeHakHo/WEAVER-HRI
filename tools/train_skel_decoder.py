#!/usr/bin/env python3
"""Train the stage-2 decoder (``tools/skel_decoder.py``).

Target states come from ``--preds`` (stage-1 predictions) or, with ``--gt-skel``,
the recorded states. Eval: latent MSE of the conditional mean vs copying the anchor.

    .venv/bin/python tools/train_skel_decoder.py --exp dec_s1 \
        --data-root data/weaver_hri_cube_v3c --preds data/stage1_preds
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skel_decoder import SkelDecoder, to_tokens  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.hri_layout import Layout  # noqa: E402


class DecoderData(Dataset):
    def __init__(self, root: Path, split: str, preds: Path | None, horizon: int,
                 norm: dict, lat_stats: tuple | None = None, samples_per_epoch: int = 20000):
        self.items, self.H, self.n = [], horizon, samples_per_epoch
        self.s_mean = np.asarray(norm["state"]["mean"], np.float32)
        self.s_std = np.asarray(norm["state"]["std"], np.float32)
        for p in sorted((root / "annotation_rewards" / split).glob("*.json")):
            a = json.loads(p.read_text())
            lat = np.load(root / a["sd3_latent_path"])["latents"][0]          # (T, 60, 256) fp16
            states = np.asarray(a["states"], np.float32)
            if preds is not None:
                z = np.load(preds / split / f"{a['episode_id']}.npz")
                anchors, tgt = z["t"], z["pred"]                              # (N,), (N, H, S)
            else:
                anchors = np.arange(1, len(states) - horizon - 1)
                tgt = np.stack([states[t + 1:t + 1 + horizon] for t in anchors])
            self.items.append((lat, states, anchors, tgt))
        if lat_stats is None:
            allz = np.concatenate([it[0][::5] for it in self.items]).astype(np.float32)
            lat_stats = (allz.mean(0), allz.std(0) + 1e-4)
        self.l_mean, self.l_std = lat_stats
        self.index = [(i, n) for i, it in enumerate(self.items) for n in range(len(it[2]))]

    def __len__(self):
        return self.n

    def get(self, i, n, k):
        lat, states, anchors, tgt = self.items[i]
        t = int(anchors[n])
        ns = lambda s: (s - self.s_mean) / self.s_std          # noqa: E731
        nz = lambda z: (z.astype(np.float32) - self.l_mean) / self.l_std   # noqa: E731
        return (torch.from_numpy(nz(lat[t + k])), torch.from_numpy(nz(lat[t])),
                torch.from_numpy(ns(states[t])), torch.from_numpy(ns(tgt[n, k - 1])), k)

    def __getitem__(self, _):
        i, n = self.index[np.random.randint(len(self.index))]
        return self.get(i, n, np.random.randint(1, self.H + 1))


def batch_to(dev, b):
    tgt, anc, sa, st, k = b
    return (to_tokens(tgt.to(dev)), to_tokens(anc.to(dev)), sa.to(dev), st.to(dev), k.to(dev).long())


@torch.no_grad()
def evaluate(model, data, dev, n=256, steps=20):
    rng = np.random.default_rng(0)
    picks = [data.index[j] for j in rng.choice(len(data.index), size=min(n, len(data.index)), replace=False)]
    errs, base = {}, {}
    for j in range(0, len(picks), 32):
        rows = [data.get(i, nn, int(rng.integers(1, data.H + 1))) for i, nn in picks[j:j + 32]]
        tgt, anc, sa, st, k = batch_to(dev, [torch.stack([r[c] for r in rows]) if c < 4 else
                                             torch.tensor([r[4] for r in rows]) for c in range(5)])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model.predict_mean(anc, sa, st, k).float()
        e = ((out - tgt) ** 2).mean(dim=(1, 2)).cpu().numpy()
        b = ((anc - tgt) ** 2).mean(dim=(1, 2)).cpu().numpy()
        for kk, ee, bb in zip(k.cpu().numpy(), e, b):
            errs.setdefault(int(kk), []).append(ee)
            base.setdefault(int(kk), []).append(bb)
    return {kk: (float(np.mean(errs[kk])), float(np.mean(base[kk]))) for kk in sorted(errs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--preds", type=Path, default=None)
    ap.add_argument("--gt-skel", action="store_true")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--n-scalars", type=int, default=0,
                    help="scalar state channels after the 7 points to condition on "
                         "(2 = the openings of tools/add_opening.py)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if (args.preds is None) == (not args.gt_skel):
        raise SystemExit("give exactly one of --preds or --gt-skel")

    out = Path("runs/decoder") / args.exp
    out.mkdir(parents=True, exist_ok=True)
    norm = json.loads((args.data_root / "norm_stats_cmd.json").read_text())["norm_stats"]
    tr = DecoderData(args.data_root, "train", args.preds, args.horizon, norm)
    va = DecoderData(args.data_root, "val", args.preds, args.horizon, norm, (tr.l_mean, tr.l_std))
    print(f"train {len(tr.index)} anchors, val {len(va.index)} anchors", flush=True)

    dev = args.device
    args.point_dim = Layout.load(args.data_root).d
    model = SkelDecoder(d=args.d, depth=args.depth, horizon=args.horizon, n_scalars=args.n_scalars,
                        point_dim=args.point_dim).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    loader = DataLoader(tr, batch_size=args.batch, num_workers=4, drop_last=True)

    step, t0, best = 0, time.time(), float("inf")
    while step < args.steps:
        for b in loader:
            tgt, anc, sa, st, k = batch_to(dev, b)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model.loss(tgt, anc, sa, st, k)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.4f} ({(time.time() - t0) / step:.3f}s/step)", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                res = evaluate(model, va, dev)
                model.train()
                mean = float(np.mean([v[0] for v in res.values()]))
                print(f"[eval {step}] latent mse by k: " + "  ".join(
                    f"k{kk} {e:.3f} (copy {b_:.3f})" for kk, (e, b_) in res.items()) + f"  | mean {mean:.3f}", flush=True)
                ck = {"model": model.state_dict(), "args": vars(args) | {"data_root": str(args.data_root),
                      "preds": str(args.preds)}, "lat_mean": tr.l_mean, "lat_std": tr.l_std, "step": step}
                torch.save(ck, out / "last.pt")
                if mean < best:
                    best = mean
                    torch.save(ck, out / "best.pt")
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
