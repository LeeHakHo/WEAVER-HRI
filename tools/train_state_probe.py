#!/usr/bin/env python3
"""Train the frozen state probe (weaver/wm/state_probe.py) on recorded frames.

Every frame of the train split: raw SD3 latent -> normalised 16-D state,
masked by the dataset's per-channel state validity. Reports val error in cm.

    .venv/bin/python tools/train_state_probe.py --data-root data/weaver_hri_cube_v3p --out runs/state_probe/probe.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.wm.state_probe import PROBES  # noqa: E402

KEY = "exterior_1_left"


def load_split(root: Path, split: str, mean, std):
    """-> latents (N, 16, 24, 40), normalised states (N, 16), valid (N, 16)."""
    L, S, V = [], [], []
    for f in sorted((root / "annotation_rewards" / split).glob("*.json")):
        a = json.loads(f.read_text())
        st = np.asarray(a["states"], np.float32)
        lat = np.load(root / a["sd3_latent_path"])["latents"][0][:len(st)].astype(np.float32)   # (T, 60, 256)
        st = st[:len(lat)]
        v = np.ones_like(st)
        names = a.get("state_names")
        if names and "hand_point_valid" in a:
            pv = np.asarray(a["hand_point_valid"], np.float32)[:len(st)]
            for p, role in enumerate(("hand_origin", "hand_contact_a", "hand_contact_b")):
                cols = [i for i, n in enumerate(names) if n.startswith(role + "_")]
                v[:len(pv), cols] = pv[:, p:p + 1]
            v[:len(pv), names.index("hand_open")] = pv[:, 1] * pv[:, 2]
        elif "hand_valid" in a:
            hv = np.asarray(a["hand_valid"], np.float32)[:len(st)]
            v[:len(hv), 6:12] = hv[:, None]
            v[:len(hv), 15] = hv
        if "object_valid" in a:
            ov = np.asarray(a["object_valid"], np.float32)[:len(st), 0]
            v[:len(ov), 12:14] = ov[:, None]
        L.append(lat)
        S.append((st - mean) / std)
        V.append(v)
    lat = torch.from_numpy(np.concatenate(L))
    lat = rearrange(lat, 'n (h w) (c s1 s2) -> n c (h s1) (w s2)', h=6, w=10, c=16, s1=4, s2=4)
    return lat, torch.from_numpy(np.concatenate(S)), torch.from_numpy(np.concatenate(V))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/weaver_hri_cube_v3p"))
    ap.add_argument("--out", type=Path, default=Path("runs/state_probe/probe.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.2, help="latent noise (in latent std) for robustness")
    ap.add_argument("--kind", choices=list(PROBES), default="kp")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device
    torch.manual_seed(0)

    norm = json.loads((args.data_root / "norm_stats_cmd.json").read_text())["norm_stats"]["state"]
    mean, std = np.asarray(norm["mean"], np.float32), np.asarray(norm["std"], np.float32)
    tr = load_split(args.data_root, "train", mean, std)
    va = load_split(args.data_root, "val", mean, std)
    print(f"train {len(tr[0])} frames, val {len(va[0])}", flush=True)

    probe = PROBES[args.kind]().to(dev)
    probe.mean.copy_(tr[0].mean((0, 2, 3))[:, None, None])
    probe.std.copy_(tr[0].std((0, 2, 3))[:, None, None])
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr[0]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    lat_std = probe.std

    def evaluate():
        probe.eval()
        P = []
        with torch.no_grad():
            for i in range(0, len(va[0]), 512):
                P.append(probe(va[0][i:i + 512].to(dev)).cpu())
        probe.train()
        P = torch.cat(P)
        err = ((P - va[1]) * torch.from_numpy(std)).abs() * 100 * va[2]      # cm
        cnt = va[2].sum(0).clamp(min=1)
        pt = lambda sl: (err[:, sl].reshape(len(err), -1, 2).norm(dim=-1).sum(0) / cnt[sl][::2]).mean().item()  # noqa: E731
        return {"robot": pt(slice(0, 6)), "hand": pt(slice(6, 12)), "cube": pt(slice(12, 14)),
                "r_open": (err[:, 14].sum() / cnt[14]).item(), "h_open": (err[:, 15].sum() / cnt[15]).item()}

    n = len(tr[0])
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            x = tr[0][idx].to(dev)
            x = x + args.noise * torch.rand(len(x), 1, 1, 1, device=dev) * lat_std * torch.randn_like(x)
            y, v = tr[1][idx].to(dev), tr[2][idx].to(dev)
            loss = (((probe(x) - y) ** 2) * v).sum() / v.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == args.epochs - 1:
            e = evaluate()
            print(f"epoch {ep + 1}: train {tot / (n // args.batch):.4f}  val error (cm) " +
                  "  ".join(f"{k} {v:.2f}" for k, v in e.items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": probe.state_dict(), "kind": args.kind, "kwargs": {}, "val_cm": e}, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
