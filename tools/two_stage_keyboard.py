#!/usr/bin/env python3
"""Drive the two-stage model with a scripted key sequence (``weaver/interactive.py`` controls) and film it.

Script: comma-separated ``chunks:keys`` segments, keys joined by ``+`` (empty = none):

    2:,3:w,2:e,2:2,3:q,3:ArrowLeft,2:[+ArrowUp

    .venv/bin/python tools/two_stage_keyboard.py \
        --checkpoint runs/weaver_cube_s1/logs/chkpts_hri \
        --decoder runs/decoder/dec_s1_20000/best.pt --out data/viz/keyboard_0.mp4

``--grid`` runs each ``GRID`` tile (FWD chunks one way, BACK chunks back) from the same seed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.hri_layout import Layout                       # noqa: E402
from weaver.interactive import (                           # noqa: E402
    AGENTS, Normaliser, accumulate, apply_controls, clamp_pose, load_control_limits,
    load_rest_offset, load_seed_clip, pose_to_action,
)
from weaver.wm.constraints import HoldDims                  # noqa: E402
from weaver.wm.streaming import StreamingRollout           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skel_decoder import SkelDecoder, from_tokens, to_tokens   # noqa: E402
from stage2_weaver import load_stage2, stage2_chunk             # noqa: E402

DEFAULT_SCRIPT = "2:,3:w,2:e,2:2,3:q,2:,3:ArrowLeft,2:[,2:ArrowRight+]"

# name -> ((fwd key, back key), {key: label}); row 1 robot, row 2 hand.
GRID = {
    "robot x": (("w", "s"), {"w": "+x", "s": "-x"}),
    "robot y": (("a", "d"), {"a": "+y", "d": "-y"}),
    "robot grip": (("2", "1"), {"2": "close", "1": "open"}),
    "hand x": (("ArrowUp", "ArrowDown"), {"ArrowUp": "+x", "ArrowDown": "-x"}),
    "hand y": (("ArrowLeft", "ArrowRight"), {"ArrowLeft": "+y", "ArrowRight": "-y"}),
    "hand grip": (("[", "]"), {"[": "open", "]": "close"}),
}


def parse_script(s: str) -> list[tuple[int, list[str]]]:
    out = []
    for seg in s.split(","):
        n, _, keys = seg.partition(":")
        out.append((int(n), [k for k in keys.split("+") if k]))
    return out


def topdown(hist: dict, target: np.ndarray, lim: tuple, size: int) -> np.ndarray:
    """Top-down (x up, y left) plot of the predicted origins and the robot's target."""
    img = np.full((size, size, 3), 24, np.uint8)
    (x0, x1), (y0, y1) = lim
    px = lambda p: (int((y1 - p[1]) / (y1 - y0) * (size - 1)),          # noqa: E731
                    int((x1 - p[0]) / (x1 - x0) * (size - 1)))
    colors = {"robot": (90, 170, 255), "hand": (120, 230, 120), "cube": (240, 200, 60)}
    for name, pts in hist.items():
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, px(a), px(b), colors[name], 1, cv2.LINE_AA)
        cv2.circle(img, px(pts[-1]), 4, colors[name], -1, cv2.LINE_AA)
    cv2.drawMarker(img, px(target), (255, 255, 255), cv2.MARKER_CROSS, 9, 1)
    for i, (name, c) in enumerate(colors.items()):
        cv2.putText(img, name, (4, 12 + 12 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
    cv2.putText(img, "+ robot target", (4, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return img


def put(img: np.ndarray, lines: list[str], scale: float = 0.5) -> None:
    for i, line in enumerate(lines):
        y = int((18 + 18 * i) * scale / 0.5)
        cv2.putText(img, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


class Rollout:
    """Stage 1 + stage 2 from one seed; ``run`` restarts from that seed each time."""

    def __init__(self, args):
        dev = self.dev = args.device
        self.args = args
        cfg = self.cfg = load_eval_config(args.checkpoint, list(args.overrides) + [f"model.val_steps={args.val_steps}"])
        self.model, img_keys = build_model(cfg, dev)
        load_finetuned(self.model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
        self.model.eval()
        self.model._use_precomputed_features = True
        self.key = img_keys[0]

        self.norm = Normaliser(cfg.dataset.norm_stats_path, dev, cfg.dataset.path)
        self.s_mean, self.s_std = self.norm.s_mean.cpu().numpy(), self.norm.s_std.cpu().numpy()
        self.rest = load_rest_offset(cfg.dataset.path, "cpu").numpy()
        self.limits = None if args.no_limits else load_control_limits(cfg.dataset.path)
        self.layout = Layout.load(cfg.dataset.path)
        n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
        self.obs, self.seed_actions, traj_id = load_seed_clip(
            cfg, img_keys, args.traj_index, n_seed, dev, split=args.split)
        print(f"seed: {args.split} trajectory {traj_id}, {n_seed} real frames")

        self.dec = self.s2 = None
        if args.s2:
            self.s2, _ = load_stage2(args.s2, self.model, args.s2_name, [f"model.val_steps={args.val_steps}"], dev)
            return
        ck = torch.load(args.decoder, map_location=dev, weights_only=False)
        a = ck["args"]
        self.dec = SkelDecoder(d=a["d"], depth=a["depth"], horizon=a["horizon"],
                          n_scalars=a.get("n_scalars", 0), point_dim=a.get("point_dim", 3)).to(dev).eval()
        self.dec.load_state_dict(ck["model"])
        self.l_mean, self.l_std = (torch.from_numpy(np.asarray(x)).float().to(dev)
                                   for x in (ck["lat_mean"], ck["lat_std"]))

    def run(self, script, names: dict | None = None):
        """-> poses (T, 18), cube (T, 3), openings (T, 2) [m], targets (T, 18), labels, frames (T, H, W, 3)."""
        L = self.layout
        dev, key, model, dec, s2 = self.dev, self.key, self.model, self.dec, self.s2
        l_mean, l_std = (None, None) if dec is None else (self.l_mean, self.l_std)
        s_mean, s_std = self.s_mean, self.s_std
        roll = StreamingRollout(model, horizon=self.cfg.horizon, bootstrap=self.cfg.eval_bootstrap)
        roll.seed(self.obs, self.seed_actions)
        b = roll.bootstrap
        hold = [HoldDims(L.cube)] if self.args.hold_cube else None
        start = self.obs["states"][0, -1].cpu().numpy() * s_std + s_mean
        target = L.pose_from_model(start)   # commanded pose
        raw = list(self.obs[f"{key}_features"][0])

        states, labels, targets, frames = [], [], [], []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for n_chunks, keys in script:
                seg_start = (states[-1] if states else start).copy()
                seg_cmd = np.zeros(18)
                for _ in range(n_chunks):
                    cmd = accumulate(keys)
                    step = np.zeros(18)
                    for agent, sl in AGENTS.items():
                        pts = target[sl].reshape(3, 3)
                        step[sl] = (apply_controls(pts, cmd[agent]["move"], cmd[agent]["open"],
                                                   cmd[agent]["turn"]) - pts).reshape(9)
                    chunk_cmd = target[None] + np.arange(1, b + 1)[:, None] * step[None]
                    chunk_cmd = np.stack([clamp_pose(p, self.limits) for p in chunk_cmd])
                    seg_cmd += chunk_cmd[-1] - target
                    target = chunk_cmd[-1].copy()
                    act = self.norm.norm_action(torch.tensor(
                        pose_to_action(chunk_cmd + self.rest, len(self.norm.a_mean), L), dtype=torch.float32, device=dev))

                    anchor = roll.head - 1
                    roll.step(act.view(1, b, -1), state_constraints=hold)
                    rel = list(range(roll.head - b, roll.head))
                    new_s = roll.frame_buffer["states"][:, roll._buf(rel)].float()
                    if s2 is not None:
                        new = stage2_chunk(roll, s2, anchor + 1)
                        frames.append(s2.decode_obs({key: new[key], "states": new_s}, chunk_size=16)[key][0].float().cpu())
                    else:
                        anc_tok = to_tokens(((raw[anchor] - l_mean) / l_std)[None]).expand(b, -1, -1)
                        s_anc = roll.frame_buffer["states"][:, roll._buf([anchor])[0]].float().expand(b, -1)
                        k = torch.arange(1, b + 1, device=dev)
                        z = from_tokens(dec.sample(anc_tok, s_anc, new_s[0], k, steps=self.args.decoder_steps).float())
                        z = z * l_std + l_mean
                        raw.extend(z)
                        enc = model.encode_obs({f"{key}_features": z[None], "states": new_s})
                        roll.frame_buffer[key][:, roll._buf(rel)] = enc[key].to(roll.frame_buffer[key].dtype)
                        frames.append(model.decode_obs({key: enc[key], "states": new_s}, chunk_size=16)[key][0].float().cpu())

                    states.extend(new_s[0].cpu().numpy() * s_std + s_mean)
                    labels.extend([" + ".join((names or {}).get(x, x) for x in keys) or "(none)"] * b)
                    targets.extend(chunk_cmd)

                end = states[-1]
                for agent, sl in AGENTS.items():
                    c = seg_cmd[sl][:L.d]
                    m = (L.pose_from_model(end) - L.pose_from_model(seg_start))[sl][:L.d]
                    print(f"[{'+'.join(keys) or '-':>14} x{n_chunks}] {agent:5s} commanded {np.round(c * 100, 1)} cm"
                          f"  moved {np.round(m * 100, 1)} cm  opening {L.opening(seg_start, agent) * 100:.1f}"
                          f"->{L.opening(end, agent) * 100:.1f} cm")
                cm = (end - seg_start)[L.cube] * 100
                print(f"{'':>20} cube  moved {np.round(cm, 1)} cm")

        vid = torch.cat(frames).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        states = np.stack(states)
        cube = np.zeros((len(states), 3))
        if L.has_cube:
            cube[:, :L.d] = states[:, L.cube]
        opens = np.stack([L.opening(states, a) for a in AGENTS], axis=-1)
        return L.pose_from_model(states), cube, opens, np.stack(targets), labels, vid


def single(r: Rollout, args) -> list[np.ndarray]:
    poses, cube, opens, targets, labels, vid = r.run(parse_script(args.script))
    H, W = int(vid.shape[1] * args.scale), int(vid.shape[2] * args.scale)
    allp = np.concatenate([poses[:, 0:3], poses[:, 9:12], cube, targets[:, 0:3]])
    pad = 0.05
    lim = ((allp[:, 0].min() - pad, allp[:, 0].max() + pad), (allp[:, 1].min() - pad, allp[:, 1].max() + pad))
    span = max(lim[0][1] - lim[0][0], lim[1][1] - lim[1][0]) / 2
    lim = tuple((sum(l) / 2 - span, sum(l) / 2 + span) for l in lim)
    out = []
    for t in range(len(vid)):
        img = cv2.resize((vid[t] * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
        hist = {"robot": poses[:t + 1, 0:3], "hand": poses[:t + 1, 9:12], "cube": cube[:t + 1]}
        frame = np.concatenate([img, topdown(hist, targets[t, 0:3], lim, H)], axis=1)
        op_r, op_h = opens[t] * 100
        put(frame, [f"keys: {labels[t]}", f"t={t}  robot open {op_r:.1f}cm  hand open {op_h:.1f}cm"])
        out.append(frame)
    return out


def grid(r: Rollout, args) -> list[np.ndarray]:
    tiles = []
    n_fwd, n_back = args.grid_chunks
    for name, ((fwd, back), names) in GRID.items():
        if args.tiles and name not in args.tiles:
            continue
        print(f"\n== {name}")
        poses, _, opens, _, labels, vid = r.run([(n_fwd, [fwd]), (n_back, [back])], names)
        who = name.split()[0]
        agent = AGENTS[who]
        tile = []
        for t in range(len(vid)):
            H, W = int(vid.shape[1] * args.scale), int(vid.shape[2] * args.scale)
            img = cv2.resize((vid[t] * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
            d = (poses[t, agent][:3] - poses[0, agent][:3]) * 100
            op = opens[t, list(AGENTS).index(who)] * 100
            info = (f"open {op:.1f}cm" if "grip" in name
                    else f"d = ({d[0]:+.1f}, {d[1]:+.1f}) cm")
            put(img, [f"{name}: {labels[t]}", info], scale=0.45)
            cv2.rectangle(img, (0, 0), (W - 1, H - 1), (60, 60, 60), 1)
            tile.append(img)
        tiles.append(np.stack(tile))
    T = min(len(t) for t in tiles)
    n = max(1, len(tiles) // 2) if len(tiles) > 2 else len(tiles)
    rows = [np.concatenate([t[:T] for t in tiles[i:i + n]], axis=2) for i in range(0, len(tiles), n)]
    return list(np.concatenate(rows, axis=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--decoder", type=Path, default=None)
    ap.add_argument("--s2", default=None, help="draw frames with this stage-2 WEAVER instead of --decoder")
    ap.add_argument("--s2-name", default="checkpoint.pt")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--traj-index", type=int, default=0)
    ap.add_argument("--script", default=DEFAULT_SCRIPT)
    ap.add_argument("--grid", action="store_true", help="the 4x2 per-axis grid instead of --script")
    ap.add_argument("--tiles", nargs="*", default=None, help="only these GRID tiles, e.g. 'robot grip' 'hand grip'")
    ap.add_argument("--grid-chunks", type=int, nargs=2, default=[3, 2], metavar=("FWD", "BACK"))
    ap.add_argument("--no-limits", action="store_true", help="don't clamp targets to the training range")
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--hold-cube", action="store_true", help="constrain the cube to stay where the seed left it")
    ap.add_argument("--decoder-steps", type=int, default=20)
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if (args.decoder is None) == (args.s2 is None):
        raise SystemExit("give exactly one of --decoder or --s2")

    r = Rollout(args)
    out = grid(r, args) if args.grid else single(r, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, np.stack(out), fps=5)
    print(f"\nwrote {args.out} ({len(out)} frames)")


if __name__ == "__main__":
    main()
