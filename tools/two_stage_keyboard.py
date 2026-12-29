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
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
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
from weaver.wm.agent_rules import GRIP_MIN, cube_rule, grip_rule, input_gating, leave_rule, push_rule   # noqa: E402
from weaver.wm.constraints import HoldDims, ImageHold, KeepShape       # noqa: E402
from weaver.wm.streaming import StreamingRollout           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from skel_decoder import SkelDecoder, from_tokens, to_tokens   # noqa: E402
from stage2_weaver import background_hold, idle_hold, load_stage2, restore_hold, stage2_chunk  # noqa: E402
from hri_common import write_video                               # noqa: E402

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


def load_shape_bank(root: Path) -> dict:
    """Recorded train poses per agent: {agent: (contacts minus origin (n, 2, 2) m, opening (n,) m)}."""
    S = np.concatenate([np.asarray(json.load(open(f))["states"], float)
                        for f in sorted((Path(root) / "annotation_rewards" / "train").glob("*.json"))])
    S = S[np.isfinite(S).all(1)]
    bank = {}
    for a, sl in Layout.load(root).agents.items():
        p = S[:, sl].reshape(-1, 3, 2)
        bank[a] = (p[:, 1:] - p[:, :1], np.linalg.norm(p[:, 1] - p[:, 2], axis=-1))
    return bank


# m, opening around the cube. Recorded: gripper 4.2-4.6 in 74 % of frames, under 4.2 in 1 %; hand 4.7-6.1 in half.
CUBE_OPEN = {"robot": 0.043, "hand": 0.047}
CUBE_AHEAD = {"robot": 0.015, "hand": 0.03}     # m past the tips that still counts as held (closed hands: 1.2-1.8 cm in half)


def cube_from_tips(robot: np.ndarray, cube: np.ndarray) -> tuple[float, float]:
    """(3, 3) agent points, cube centre -> the cube past the tips' midpoint along the reach, and to its side [m]."""
    r = ((robot[1] + robot[2]) / 2 - robot[0])[:2]
    n, d = np.linalg.norm(r), np.asarray(cube)[:2] - robot[0, :2]
    return float(d @ r / n - n), float(r[0] * d[1] - r[1] * d[0]) / n


def jaw_slide(chunk_cmd: np.ndarray, prev: np.ndarray, amt: float, limits: dict | None,
              cube: np.ndarray | None = None, agent: str = "robot") -> np.ndarray:
    """The gripper's contacts for a chunk with an open key: ``amt`` m per frame from ``prev``'s opening, always
    square to the origin-to-midpoint line and on their recorded sides (every recorded frame is so). Sliding them
    along their own line instead passes them through each other when closing, and at 0 cm the line is lost: the
    next open key spreads them front to back, which reads 8 cm and is drawn closed. Poses are (T, 18) / (18,).
    ``cube``: its centre (2,) [m]; closing stops at CUBE_OPEN while it is between the jaws.
    ``agent`` "hand": the same opening and stop; ``data_shape`` then turns the contacts."""
    out, sl = chunk_cmd.copy(), AGENTS[agent]
    lo, hi = (limits[agent]["open_lo"], limits[agent]["open_hi"]) if limits else (0.0, np.inf)
    q = prev[sl].reshape(3, 3)
    n0 = np.linalg.norm(q[1] - q[2])
    if cube is not None and amt < 0:
        along, side = cube_from_tips(q, cube)
        if -0.06 < along < CUBE_AHEAD[agent] and abs(side) < max(n0, CUBE_OPEN[agent] + 0.02) / 2:   # IN_GRIP aside
            lo = max(lo, min(CUBE_OPEN[agent], n0))
    for t, pose in enumerate(out):
        p = pose[sl].reshape(3, 3)
        mid = (p[1] + p[2]) / 2
        r = (mid - p[0])[:2]
        half = np.array([-r[1], r[0], 0.0]) / np.linalg.norm(r) * np.clip(n0 + (t + 1) * amt, lo, hi) / 2
        out[t, sl] = np.stack([p[0], mid + half, mid - half]).reshape(9)
    return out


def rgb8(f: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (f.clamp(0, 1).float().cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)


def data_shape(chunk_cmd: np.ndarray, prev: np.ndarray, agent: str, bank: dict, tol: float = 0.005) -> np.ndarray:
    """Opening slides the contacts apart along their line, which a hand never does (its contacts turn as it
    opens). Per frame, keep the commanded origin and opening but take the contacts from the recorded pose with
    that opening (within ``tol``) whose shape is nearest the previous frame's. Poses are (T, 18) / (18,)."""
    sl, (rel, op) = AGENTS[agent], bank[agent]
    out, last = chunk_cmd.copy(), prev[sl].reshape(3, 3)
    for f in range(len(out)):
        p = out[f, sl].reshape(3, 3).copy()
        near = np.flatnonzero(np.abs(op - np.linalg.norm(p[1, :2] - p[2, :2])) < tol)
        if len(near):
            i = near[np.argmin(((rel[near] - (last[1:, :2] - last[:1, :2])) ** 2).sum((1, 2)))]
            p[1:, :2] = p[0, :2] + rel[i]
        out[f, sl], last = p.reshape(9), p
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


SYNC_GAP = 0.05     # m, drawn and state cube further apart than this disagree (recorded clips: 4.4 cm at the 99th percentile)
SEEN_AREA = 0.8     # share of the seed cube's red area that must show for its centre to be trusted


class CubeEye:
    """Where the picture shows the cube: its red blob's centre, against the seed frame's (decoded) blob."""

    def __init__(self, pj, seed_rgb: np.ndarray, seed_state: np.ndarray, cube: slice):
        self.pj, self.cube = pj, cube
        uv, self.area0 = self.blob(seed_rgb)
        self.off = None if uv is None else uv - pj.pixels(seed_state, "cube")[0]    # label and calibration error
        self.seed = seed_rgb

    def clean(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The frame with its cube replaced by the seed frame's, laid where the drawn one fits it best;
        (12, 20) bool: the tokens either cube touches.
        None if too little of the cube shows."""
        import cv2

        def biggest(m):
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            return lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else np.zeros_like(m)

        ref, got = biggest(self.red(self.seed)), biggest(self.red(rgb))
        if not ref.any() or got.sum() < 0.3 * ref.sum():
            return None
        k3, k7 = np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8)
        table = cv2.inpaint(self.seed, cv2.dilate(ref.astype(np.uint8), k7), 3, cv2.INPAINT_TELEA)
        v, u = np.nonzero(ref)
        box = np.s_[v.min():v.max() + 1, u.min():u.max() + 1]
        # Blurred masks: a covered or swollen cube still has one best place, centred on what shows.
        fit = cv2.matchTemplate(*(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4) for m in (got, ref[box])),
                                cv2.TM_CCORR)
        x, y = cv2.minMaxLoc(fit)[3]
        M = np.float32([[1, 0, x - u.min()], [0, 1, y - v.min()]])
        size = rgb.shape[1::-1]
        a = cv2.warpAffine(cv2.GaussianBlur(cv2.dilate(ref.astype(np.uint8), k3).astype(np.float32), (3, 3), 0), M, size)
        cube = cv2.warpAffine(self.seed, M, size)
        keep = ((a > 0.5) | got).reshape(12, size[1] // 12, 20, size[0] // 20).mean((1, 3)) > 0.05
        out = np.where(cv2.dilate(got.astype(np.uint8), k3).astype(bool)[..., None], table, rgb).astype(np.float32)
        return (out + (cube - out) * a[..., None]).round().astype(np.uint8), keep

    @staticmethod
    def red(rgb: np.ndarray) -> np.ndarray:
        """quality_metrics.colour_mask, but it does not lose a cube drawn paler."""
        r, g, b = (rgb[..., i].astype(int) for i in range(3))
        return (r > 40) & (g < 0.45 * r) & (b < 0.45 * r) & (b > 0.65 * g)

    @staticmethod
    def blob(rgb: np.ndarray) -> tuple[np.ndarray | None, int]:
        import cv2
        n, _, st, cen = cv2.connectedComponentsWithStats(CubeEye.red(rgb).astype(np.uint8))
        if n < 2:
            return None, 0
        k = 1 + st[1:, cv2.CC_STAT_AREA].argmax()
        return cen[k], int(st[k, cv2.CC_STAT_AREA])

    def gap(self, rgb: np.ndarray, state: np.ndarray) -> np.ndarray | None:
        """(2,) m from the state's cube to the drawn one; None if the cube is too covered to tell."""
        uv, area = self.blob(rgb)
        if self.off is None or uv is None or area < SEEN_AREA * self.area0:
            return None
        s = state.copy()
        for _ in range(3):                  # Newton on the table plane
            uv0 = self.pj.pixels(s, "cube")[0]
            J = np.zeros((2, 2))
            for i in range(2):
                q = s.copy()
                q[self.cube.start + i] += 1e-3
                J[:, i] = (self.pj.pixels(q, "cube")[0] - uv0) / 1e-3
            s[self.cube.start:self.cube.start + 2] += np.linalg.solve(J, uv - self.off - uv0)
        return (s - state)[self.cube][:2]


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
        self.shape_bank = load_shape_bank(cfg.dataset.path) if getattr(args, "data_shape", False) else None
        n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
        self.obs, self.seed_actions, self.traj_id = load_seed_clip(
            cfg, img_keys, args.traj_index, n_seed, dev, split=args.split, start=getattr(args, "seed_start", 0))
        print(f"seed: {args.split} trajectory {self.traj_id}, {n_seed} real frames")

        self.eye = self.restorer = None     # --cube-sync / --cube-restore, made at the first chunk
        self._cube_off = np.zeros(2)
        self.prof = None    # {part: seconds}: set to a dict to time the parts of each chunk (syncs the GPU)
        self.dec = self.s2 = None
        if args.s2:
            self.s2, _ = load_stage2(args.s2, self.model, args.s2_name,
                                     list(args.s2_overrides) + [f"model.val_steps={args.val_steps}"], dev)
            return
        ck = torch.load(args.decoder, map_location=dev, weights_only=False)
        a = ck["args"]
        self.dec = SkelDecoder(d=a["d"], depth=a["depth"], horizon=a["horizon"],
                          n_scalars=a.get("n_scalars", 0), point_dim=a.get("point_dim", 3)).to(dev).eval()
        self.dec.load_state_dict(ck["model"])
        self.l_mean, self.l_std = (torch.from_numpy(np.asarray(x)).float().to(dev)
                                   for x in (ck["lat_mean"], ck["lat_std"]))

    def _lap(self, part: str, t0: float) -> float:
        """Add the time since ``t0`` to ``self.prof[part]`` when profiling; -> now."""
        if self.prof is not None:
            if self.dev == "cuda":
                torch.cuda.synchronize()
            self.prof[part] = self.prof.get(part, 0.0) + time.time() - t0
        return time.time()

    def begin(self) -> SimpleNamespace:
        """A rollout seeded from the clip, for ``chunk``; reseeds the noise if --seed."""
        key, s_mean, s_std = self.key, self.s_mean, self.s_std
        if self.args.seed is not None:
            torch.manual_seed(self.args.seed)
        roll = StreamingRollout(self.model, horizon=self.cfg.horizon, bootstrap=self.cfg.eval_bootstrap)
        roll.seed(self.obs, self.seed_actions)
        start = self.seed_state = self.obs["states"][0, -1].cpu().numpy() * s_std + s_mean
        return SimpleNamespace(roll=roll, start=start, drawn=None, cube_off=np.zeros(2), target=self.layout.pose_from_model(start),  # commanded pose
                               seed_tok=roll.frame_buffer[key][:, roll._buf([roll.head - 1])[0]].clone(),
                               raw=list(self.obs[f"{key}_features"][0]))

    def _look(self, c: SimpleNamespace) -> None:
        """--cube-sync / --cube-restore: find the cube in the last drawn frame. A state cube more than SYNC_GAP
        away moves there, in the history frames the next chunk starts from; a smaller gap is kept in
        ``c.cube_off`` so the restored look lands where the cube is drawn."""
        if self.eye is None:
            from appearance import Restorer
            from quality_metrics import colour_mask
            from region_mask import Projector
            seed = self.s2.decode_obs({self.key: c.seed_tok[:, None], "states": self.obs["states"][:, -1:]},
                                      chunk_size=16)[self.key][0, 0]
            seed, pj = rgb8(seed), Projector()
            self.eye = CubeEye(pj, seed, c.start, self.layout.cube)
            self.restorer = Restorer(pj, self.obs[f"{self.key}_features"][0, -1].float().cpu().numpy(), seed,
                                     c.start, colour=colour_mask)
        if c.drawn is None:
            return
        roll, L = c.roll, self.layout
        idx = roll._buf(range(roll.head - roll.n_hist, roll.head))
        last = roll.frame_buffer["states"][0, idx[-1]].float().cpu().numpy() * self.s_std + self.s_mean
        gap = self.eye.gap(c.drawn, last)
        if gap is None:
            return
        if getattr(self.args, "cube_sync", False) and np.linalg.norm(gap) > SYNC_GAP:
            buf = roll.frame_buffer["states"]
            shift = torch.as_tensor(gap / self.s_std[L.cube][:2], dtype=buf.dtype, device=buf.device)
            for i in idx:
                buf[:, i, L.cube.start:L.cube.start + 2] += shift
            print(f"  cube_sync: state cube moved {np.linalg.norm(gap) * 100:.1f} cm to the drawn one", flush=True)
            gap = np.zeros(2)
        c.cube_off = gap

    def chunk(self, c: SimpleNamespace, keys, gain: float = 1.0) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """One chunk with ``keys`` held, each key's step times ``gain``:
        -> commanded poses (b, 18), states (1, b, S), frames (b, 3, H, W)."""
        L, roll, s_mean, s_std = self.layout, c.roll, self.s_mean, self.s_std
        b = roll.bootstrap
        if L.has_cube and any(getattr(self.args, x, 0) for x in ("cube_sync", "cube_restore", "cube_still")):
            self._look(c)
            self._cube_off = c.cube_off
        t = self._lap("idle", time.time())
        cmd = accumulate(keys)
        if gain != 1.0:
            cmd = {a: {k: v * gain for k, v in d.items()} for a, d in cmd.items()}
        self._still = None
        self._idle = [a for a in AGENTS if not (np.any(cmd[a]["move"]) or cmd[a]["turn"] or cmd[a]["open"])]
        step = np.zeros(18)
        for agent, sl in AGENTS.items():
            pts = c.target[sl].reshape(3, 3)
            step[sl] = (apply_controls(pts, cmd[agent]["move"], cmd[agent]["open"],
                                       cmd[agent]["turn"]) - pts).reshape(9)
        chunk_cmd = c.target[None] + np.arange(1, b + 1)[:, None] * step[None]
        chunk_cmd = np.stack([clamp_pose(p, self.limits) for p in chunk_cmd])
        if getattr(self.args, "jaw_slide", False):
            last = roll.frame_buffer["states"][0, roll._buf([roll.head - 1])[0]].float().cpu().numpy() * s_std + s_mean
            for a in AGENTS:
                if cmd[a]["open"] and (a == "robot" or self.shape_bank is not None):
                    chunk_cmd = jaw_slide(chunk_cmd, c.target, cmd[a]["open"], self.limits,
                                          last[L.cube][:2] if L.has_cube else None, a)
        if self.shape_bank is not None and cmd["hand"]["open"]:      # the gripper's slide is already recorded-like
            chunk_cmd = data_shape(chunk_cmd, c.target, "hand", self.shape_bank)
        c.target = chunk_cmd[-1].copy()
        act = self.norm.norm_action(torch.tensor(
            pose_to_action(chunk_cmd + self.rest, len(self.norm.a_mean), L), dtype=torch.float32, device=self.dev))

        anchor = roll.head - 1
        cons = ([HoldDims(L.cube)] if self.args.hold_cube else []) + (input_gating(cmd, L) if self.args.idle_hold else [])
        if getattr(self.args, "keep_shape", False):
            cons += [KeepShape(sl, self.norm.s_mean, self.norm.s_std, L.d) for a, sl in L.agents.items()
                     if np.any(cmd[a]["move"]) and not (cmd[a]["open"] or cmd[a]["turn"])]
        if getattr(self.args, "track", False):           # a driven agent's points land on its command
            n = L.n_pose
            pts = L.pose_to_model(chunk_cmd)
            tgt = (pts - s_mean[:n]) / s_std[:n]
            cons += [HoldDims(sl, torch.tensor(tgt[f, sl], dtype=torch.float32), frames=[f])
                     for a, sl in L.agents.items() if a not in self._idle for f in range(b)]
            for i, a in enumerate(L.agents):                  # the opening dim is the contacts' distance in the data
                k = L.open.start + i
                if a not in self._idle:
                    op = (L.opening(pts, a) - s_mean[k]) / s_std[k]
                    cons += [HoldDims([k], torch.tensor([op[f]], dtype=torch.float32), frames=[f]) for f in range(b)]
        if self.args.cube_rule:
            last = roll.frame_buffer["states"][0, roll._buf([anchor])[0]].float().cpu().numpy()
            cons += cube_rule(last * s_std + s_mean, L.pose_to_model(chunk_cmd), L,
                              self.norm.s_mean, self.norm.s_std, roll.horizon)
        grip_on, push_on = getattr(self.args, "grip_rule", False), getattr(self.args, "push_rule", False)
        leave_on = getattr(self.args, "leave_rule", False)
        if grip_on or push_on or leave_on:
            last = roll.frame_buffer["states"][0, roll._buf([anchor])[0]].float().cpu().numpy() * s_std + s_mean
            act_m = pose_to_action(chunk_cmd + self.rest, len(self.norm.a_mean), L)
            rel = grip_rule(last, act_m, L, self.norm.s_mean, self.norm.s_std, roll.horizon,
                            GRIP_MIN if getattr(self.args, "jaw_slide", False) else 0.0) if grip_on else []
            if leave_on and not rel:
                rel = leave_rule(last, act_m, L, self.norm.s_mean, self.norm.s_std, roll.horizon)
            if push_on and not rel:
                rel = push_rule(last, act_m, L, self.norm.s_mean, self.norm.s_std, roll.horizon)
            cons += rel
            if rel:
                print(f"  {dict(grasped='grip', released='leave').get(rel[0].kind, 'push')}_rule: {rel[0].kind}"
                      + (f" by the {rel[0].agent}" if rel[0].agent else "") + f" from frame {rel[0].frames[0]}", flush=True)
            # --cube-still: the cube an agent is leaving stays, drawn as in the seed frame.
            moving = [a for a in AGENTS if a not in self._idle]
            if getattr(self.args, "cube_still", False) and c.drawn is not None and moving and leave_on \
                    and rel and rel[0].kind == "released":
                self._still = self.eye.clean(c.drawn)
        self._cube_stays = bool(getattr(self.args, "cube_still", 0)) and any(getattr(x, "kind", "") == "released" for x in cons)
        self._lap("plan", t)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            new_s, fr = self._act(roll, act, cons, anchor, c.start, c.seed_tok, c.raw)
        c.drawn = rgb8(fr[-1])
        return chunk_cmd, new_s, fr

    def run(self, script, names: dict | None = None):
        """-> poses (T, 18), cube (T, 3), openings (T, 2) [m], targets (T, 18), labels, frames (T, H, W, 3)."""
        L, s_mean, s_std = self.layout, self.s_mean, self.s_std
        c = self.begin()
        start = c.start
        states, labels, targets, frames = [], [], [], []
        for n_chunks, keys in script:
            seg_start = (states[-1] if states else start).copy()
            seg_cmd = np.zeros(18)
            for _ in range(n_chunks):
                prev = c.target
                chunk_cmd, new_s, fr = self.chunk(c, keys)
                seg_cmd += chunk_cmd[-1] - prev
                frames.append(fr)
                states.extend(new_s[0].cpu().numpy() * s_std + s_mean)
                labels.extend([" + ".join((names or {}).get(x, x) for x in keys) or "(none)"] * c.roll.bootstrap)
                targets.extend(chunk_cmd)

            end = states[-1]
            for agent, sl in AGENTS.items():
                cm_ = seg_cmd[sl][:L.d]
                m = (L.pose_from_model(end) - L.pose_from_model(seg_start))[sl][:L.d]
                print(f"[{'+'.join(keys) or '-':>14} x{n_chunks}] {agent:5s} commanded {np.round(cm_ * 100, 1)} cm"
                      f"  moved {np.round(m * 100, 1)} cm  opening {L.opening(seg_start, agent) * 100:.1f}"
                      f"->{L.opening(end, agent) * 100:.1f} cm")
            cm = (end - seg_start)[L.cube] * 100
            print(f"{'':>20} cube  moved {np.round(cm, 1)} cm")

        vid = torch.cat(frames).clamp(0, 1).permute(0, 2, 3, 1).numpy()
        states = self.last_states = np.stack(states)
        cube = np.zeros((len(states), 3))
        if L.has_cube:
            cube[:, :L.d] = states[:, L.cube]
        opens = np.stack([L.opening(states, a) for a in AGENTS], axis=-1)
        return L.pose_from_model(states), cube, opens, np.stack(targets), labels, vid

    def _act(self, roll, act, cons, anchor, start, seed_tok, raw):
        """Stage 1 for one chunk under ``cons``, then its frames: -> states (1, b, S), frames (b, 3, H, W)."""
        b, dev, key, model = roll.bootstrap, self.dev, self.key, self.model
        t = self._lap("idle", time.time())
        roll.step(act.view(1, b, -1), state_constraints=cons or None)
        t = self._lap("stage1", t)
        rel = list(range(roll.head - b, roll.head))
        new_s = roll.frame_buffer["states"][:, roll._buf(rel)].float()
        if self.s2 is not None:
            return new_s, self._s2_frames(roll, anchor, start, seed_tok, new_s)
        dec, l_mean, l_std = self.dec, self.l_mean, self.l_std
        anc_tok = to_tokens(((raw[anchor] - l_mean) / l_std)[None]).expand(b, -1, -1)
        s_anc = roll.frame_buffer["states"][:, roll._buf([anchor])[0]].float().expand(b, -1)
        k = torch.arange(1, b + 1, device=dev)
        z = from_tokens(dec.sample(anc_tok, s_anc, new_s[0], k, steps=self.args.decoder_steps).float())
        z = z * l_std + l_mean
        raw.extend(z)
        enc = model.encode_obs({f"{key}_features": z[None], "states": new_s})
        roll.frame_buffer[key][:, roll._buf(rel)] = enc[key].to(roll.frame_buffer[key].dtype)
        return new_s, model.decode_obs({key: enc[key], "states": new_s}, chunk_size=16)[key][0].float().cpu()

    def _s2_frames(self, roll, anchor, start, seed_tok, new_s, img_cons=()):
        """Stage 2 for the chunk stage 1 just made: -> frames (b, 3, H, W) in [0, 1]."""
        img_cons = list(img_cons)
        t = self._lap("idle", time.time())
        if self.args.bg_lock:
            sk = roll.last_chunk["states"][0, roll.n_hist:].float().cpu().numpy() * self.s_std + self.s_mean
            img_cons.append(background_hold(sk, start, seed_tok))
        if getattr(self.args, "idle_image_hold", False) and self._idle:
            last = roll._buf([anchor])[0]
            sk = roll.last_chunk["states"][0, roll.n_hist:].float().cpu().numpy() * self.s_std + self.s_mean
            last_m = roll.frame_buffer["states"][0, last].float().cpu().numpy() * self.s_std + self.s_mean
            img_cons.append(idle_hold(sk, last_m, roll.frame_buffer[self.key][:, last],
                                      self._idle + ["cube"] * self._cube_stays,
                                      whole=getattr(self.args, "idle_hold_whole", False)))
        if getattr(self, "_still", None) is not None:
            rgb, keep = self._still
            x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1)[None].float() / 255
            img_cons.append(ImageHold(torch.from_numpy(keep.reshape(1, -1)).to(self.dev), self.s2.im_encoder(x).float(),
                                      self.args.cube_still))
        if getattr(self.args, "cube_restore", 0) and self.restorer is not None:
            sk = roll.last_chunk["states"][0, roll.n_hist:].float().cpu().numpy() * self.s_std + self.s_mean
            sk[:, self.layout.cube.start:self.layout.cube.start + 2] += self._cube_off
            img_cons.append(restore_hold(sk, self.restorer, self.s2, self.key, self.s_mean, self.s_std,
                                         self.args.cube_restore, ("cube",)))
        t = self._lap("bg_lock", t)
        new = stage2_chunk(roll, self.s2, anchor + 1, image_constraints=img_cons or None)
        t = self._lap("stage2", t)
        fr = self.s2.decode_obs({self.key: new[self.key], "states": new_s}, chunk_size=16)[self.key][0].float().cpu()
        self._lap("decode", t)
        return fr


def single(r: Rollout, args) -> list[np.ndarray]:
    poses, cube, opens, targets, labels, vid = r.run(parse_script(args.script))
    if args.save_frames:
        args.save_frames.parent.mkdir(parents=True, exist_ok=True)
        L, s0 = r.layout, r.seed_state
        np.savez_compressed(args.save_frames, frames=(vid * 255).round().astype(np.uint8), poses=poses, cube=cube,
                            opens=opens, seed_pose=L.pose_from_model(s0), seed_cube=np.pad(s0[L.cube], (0, 3 - L.d)),
                            seed_opens=np.array([L.opening(s0, a) for a in AGENTS]), open_dims=r.last_states[:, L.open],
                            states=r.last_states)
    H, W = int(vid.shape[1] * args.scale), int(vid.shape[2] * args.scale)
    allp = np.concatenate([poses[:, 0:3], poses[:, 9:12], cube, targets[:, 0:3]])
    pad = 0.05
    lim = ((allp[:, 0].min() - pad, allp[:, 0].max() + pad), (allp[:, 1].min() - pad, allp[:, 1].max() + pad))
    span = max(lim[0][1] - lim[0][0], lim[1][1] - lim[1][0]) / 2
    lim = tuple((sum(l) / 2 - span, sum(l) / 2 + span) for l in lim)
    out = []
    for t in range(len(vid)):
        img = cv2.resize((vid[t] * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LANCZOS4)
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
            img = cv2.resize((vid[t] * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LANCZOS4)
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


def build_parser(doc: str = __doc__) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--decoder", type=Path, default=None)
    ap.add_argument("--s2", default=None, help="draw frames with this stage-2 WEAVER instead of --decoder")
    ap.add_argument("--s2-name", default="checkpoint.pt")
    ap.add_argument("--overrides", nargs="*", default=[])
    ap.add_argument("--s2-overrides", nargs="*", default=[], help="stage-2 config overrides, e.g. model.skel_map=...")
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--traj-index", type=int, default=0)
    ap.add_argument("--script", default=DEFAULT_SCRIPT)
    ap.add_argument("--grid", action="store_true", help="the 4x2 per-axis grid instead of --script")
    ap.add_argument("--tiles", nargs="*", default=None, help="only these GRID tiles, e.g. 'robot grip' 'hand grip'")
    ap.add_argument("--grid-chunks", type=int, nargs=2, default=[3, 2], metavar=("FWD", "BACK"))
    ap.add_argument("--no-limits", action="store_true", help="don't clamp targets to the training range")
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=None, help="seed the noise at the start of every run")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="run --script once per seed, one model load; --out / --save-frames get _s<seed>")
    ap.add_argument("--hold-cube", action="store_true", help="constrain the cube to stay where the seed left it")
    ap.add_argument("--idle-hold", action="store_true",
                    help="per chunk, hold the points / opening of an agent with no move / open key (A1)")
    ap.add_argument("--bg-lock", action="store_true",
                    help="with --s2: keep the background at the last seed frame's tokens (B3-b)")
    ap.add_argument("--track", action=argparse.BooleanOptionalAction, default=False,
                    help="an agent with a key follows its commanded points exactly, opening included (D1)")
    ap.add_argument("--data-shape", action=argparse.BooleanOptionalAction, default=False,
                    help="an opening agent's contacts follow a recorded pose with that opening, not a slide along "
                         "their line (D1: a hand opened by keys looks like no recorded hand)")
    ap.add_argument("--keep-shape", action=argparse.BooleanOptionalAction, default=False,
                    help="an agent moved with no open or turn key keeps its points' shape (D1: a closed hand stays closed)")
    ap.add_argument("--idle-image-hold", action=argparse.BooleanOptionalAction, default=False,
                    help="with --s2: keep an agent with no key at the last frame's look, not only its points (D1)")
    ap.add_argument("--idle-hold-whole", action=argparse.BooleanOptionalAction, default=False,
                    help="with --idle-image-hold: hold the whole last frame but the moving agent and the cube, not only "
                         "the idle agent's band (D1: a second forearm grows beside the held one)")
    ap.add_argument("--save-frames", type=Path, default=None,
                    help="also save the raw frames and states (.npz); not with --grid")
    ap.add_argument("--cube-rule", action="store_true",
                    help="per chunk, hold the cube when no agent is told to come near it (A2)")
    ap.add_argument("--jaw-slide", action=argparse.BooleanOptionalAction, default=False,
                    help="the gripper's contacts stay on their own sides when it closes, so it can open again; it stops at "
                         "a cube between them, and with --data-shape the hand does too (D1)")
    ap.add_argument("--grip-rule", action=argparse.BooleanOptionalAction, default=False,
                    help="per chunk, carry the cube with the gripper when it is inside the gripper and the robot "
                         "is told to stay closed (agent_rules.grip_rule)")
    ap.add_argument("--push-rule", action=argparse.BooleanOptionalAction, default=False,
                    help="per chunk, move the cube with the hand from the frame the commanded hand touches it, "
                         "keeping its offset to the hand (agent_rules.push_rule; after --grip-rule)")
    ap.add_argument("--leave-rule", action=argparse.BooleanOptionalAction, default=False,
                    help="per chunk, the cube stays when the agents near it keep still or back away with nothing "
                         "held (agent_rules.leave_rule; after --grip-rule, before --push-rule)")
    ap.add_argument("--cube-still", type=int, default=0, metavar="K",
                    help="with --leave-rule: when an agent leaves the cube, hold the cube's tokens at the seed frame's "
                         "cube for the first K denoising steps (D1: stage 2 draws it following a hand that lets go). "
                         "With --idle-image-hold a cube the rules keep in place is held like an idle agent")
    ap.add_argument("--cube-sync", action=argparse.BooleanOptionalAction, default=False,
                    help="with --s2: move the state cube to the drawn one when they are over 5 cm apart (D1: stage 2 "
                         "gets two places for one cube and draws it warped)")
    ap.add_argument("--cube-restore", type=int, default=0, metavar="K",
                    help="with --s2: start the cube from the seed frame's look for the first K denoising steps, where "
                         "the last frame shows it (B3-d for the cube only)")
    ap.add_argument("--seed-start", type=int, default=0, help="first frame of the seed window in the clip")
    ap.add_argument("--decoder-steps", type=int, default=20)
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    return ap


def check_args(args) -> None:
    if args.bg_lock and args.s2 is None:
        raise SystemExit("--bg-lock needs --s2")
    if (args.cube_sync or args.cube_restore) and args.s2 is None:
        raise SystemExit("--cube-sync and --cube-restore need --s2")
    if args.hold_cube and (args.cube_rule or args.grip_rule or args.push_rule):
        raise SystemExit("--hold-cube does not go with --cube-rule, --grip-rule or --push-rule")
    if (args.decoder is None) == (args.s2 is None):
        raise SystemExit("give exactly one of --decoder or --s2")


def main() -> None:
    args = build_parser().parse_args()
    check_args(args)
    r = Rollout(args)
    if args.seeds and not args.grid:
        out0, sf0 = args.out, args.save_frames
        for s in args.seeds:
            args.seed, args.out = s, out0.with_name(f"{out0.stem}_s{s}{out0.suffix}")
            args.save_frames = sf0 and sf0.with_name(f"{sf0.stem}_s{s}{sf0.suffix}")
            print(f"\n== seed {s}")
            out = single(r, args)
            write_video(args.out, out, fps=5)
            print(f"wrote {args.out} ({len(out)} frames)")
        return
    out = grid(r, args) if args.grid else single(r, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_video(args.out, out, fps=5)
    print(f"\nwrote {args.out} ({len(out)} frames)")


if __name__ == "__main__":
    main()
