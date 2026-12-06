#!/usr/bin/env python3
"""Inverse-dynamics model: an agent's observed three points (+ cam_high) -> commanded pose.

Per window step (6): mid[t+j] - mid[t] (3, cm), opening capped at OPEN_MAX_CM (1, cm),
contact validity (2). Target (4): cmd_mid - mid (3, cm), cmd_opening - capped opening (1, cm).
Optional frozen ResNet-18 frame feature (512).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import os

import numpy as np
import torch
import torch.nn as nn

CM = 100.0
SKEL_DIM = 6
OUT_DIM = 4
# Gripper full stroke, cm.
OPEN_MAX_CM = 8.0
# Gripper opening while holding the cube, cm.
ROBOT_HOLD_CM = 4.9
IMG_DIM = 512
FRAME_H, FRAME_W = 192, 320


# --- data --------------------------------------------------------------------

def load_frames(path: Path) -> np.ndarray:
    """mp4 written by build_idm_dataset.py -> (T, 192, 320, 3) uint8 RGB."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(bytearray(out), np.uint8).reshape(-1, FRAME_H, FRAME_W, 3)


@torch.no_grad()
def image_features(root: Path, name: str, device: str = "cuda") -> np.ndarray:
    """(T, 512) frozen ResNet-18 features of one episode, cached next to its video."""
    cache = root / f"{name}.resnet18.npy"
    if cache.exists():
        return np.load(cache)
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = nn.Identity()
    net = net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    frames = load_frames(root / f"{name}.mp4")
    feats = []
    for i in range(0, len(frames), 256):
        x = torch.from_numpy(frames[i:i + 256]).to(device).permute(0, 3, 1, 2).float() / 255
        feats.append(net((x - mean) / std).float().cpu().numpy())
    feats = np.concatenate(feats).astype(np.float16)
    np.save(cache, feats)
    return feats


class Episode:
    """One episode from data/idm, with the window features precomputable per t."""

    def __init__(self, root: Path, name: str, images: bool):
        d = np.load(root / f"{name}.npz")
        self.name = name
        self.points = d["points"].astype(np.float32) * CM            # (T, 3, 3)
        self.cmd = d["cmd"].astype(np.float32) * CM if "cmd" in d else None
        self.point_valid = d["point_valid"].astype(np.float32)        # (T, 3)
        self.img = image_features(root, name) if images else None
        if self.img is not None and len(self.img) != len(self.points):
            raise ValueError(f"{name}: {len(self.img)} frames vs {len(self.points)} points")

    def __len__(self) -> int:
        return len(self.points)


def window_index(t: np.ndarray, past: int, future: int, lo: int, hi: int) -> np.ndarray:
    """(N,) centres -> (N, past+1+future) frame indices, clamped to [lo, hi)."""
    return np.clip(t[:, None] + np.arange(-past, future + 1)[None], lo, hi - 1)


def mid_opening(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 3, 3) cm -> contact midpoint (..., 3) and opening (...,)."""
    return (points[..., 1, :] + points[..., 2, :]) / 2, (points[..., 1, :] - points[..., 2, :]).norm(dim=-1)


def skeleton_features(points: torch.Tensor, valid: torch.Tensor, centre: int) -> torch.Tensor:
    """(B, W, 3, 3) cm, (B, W, 3) -> (B, W, 6)."""
    mid, opening = mid_opening(points)
    return torch.cat([mid - mid[:, centre:centre + 1], opening.clamp(max=OPEN_MAX_CM)[..., None],
                      valid[..., 1:]], dim=-1)


def targets(points: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) observed and commanded, cm -> (N, 4) what the model predicts."""
    mid, opening = mid_opening(points)
    cmd_mid, cmd_opening = mid_opening(cmd)
    return torch.cat([cmd_mid - mid, (cmd_opening - opening.clamp(max=OPEN_MAX_CM))[:, None]], dim=-1)


def cmd_points(points: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) observed cm, (N, 4) prediction -> (N, 3, 3) commanded points, cm."""
    mid, opening = mid_opening(points)
    axis = (points[:, 1] - points[:, 2]) / opening.clamp(min=1e-3)[:, None]
    new_mid = mid + pred[:, :3]
    half = ((opening + pred[:, 3]).clamp(min=0) / 2)[:, None]
    origin = points[:, 0] + pred[:, :3]
    return torch.stack([origin, new_mid + axis * half, new_mid - axis * half], dim=1)


def shift_opening(points: torch.Tensor, delta: float,
                  axis_from: torch.Tensor | None = None) -> torch.Tensor:
    """(..., 3, 3) cm -> contacts ``delta`` cm closer about their midpoint, along
    their own line or ``axis_from``'s."""
    mid, opening = mid_opening(points)
    ref = points if axis_from is None else axis_from
    axis = ref[..., 1, :] - ref[..., 2, :]
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    half = ((opening - delta).clamp(min=0) / 2)[..., None]
    return torch.stack([points[..., 0, :], mid + axis * half, mid - axis * half], dim=-2)


# Gripper (shut, holding, open) opening, cm.
ROBOT_OPENING_ANCHORS_CM = (0.0, ROBOT_HOLD_CM, OPEN_MAX_CM)


def hand_opening_anchors(points: np.ndarray) -> np.ndarray:
    """(T, 3, 3) cm -> the hand's (p1, holding, p99) opening, cm."""
    if os.environ.get("HAND_OPENING") == "shift":
        # constant grip: only move the holding width onto the gripper's, no stretch
        return np.asarray(ROBOT_OPENING_ANCHORS_CM) + hold_offset(points)
    opening = np.linalg.norm(points[:, 1] - points[:, 2], axis=-1)
    lo, hi = np.percentile(opening, [1, 99])
    hold = ROBOT_HOLD_CM + hold_offset(points)
    return np.array([lo, np.clip(hold, lo + 0.1, hi - 0.1), hi])


def map_opening(points: np.ndarray, src, dst=ROBOT_OPENING_ANCHORS_CM) -> np.ndarray:
    """(..., 3, 3) -> same points, opening mapped piecewise-linearly ``src`` -> ``dst`` anchors."""
    a, b = points[..., 1, :], points[..., 2, :]
    mid, gap = (a + b) / 2, np.linalg.norm(a - b, axis=-1)
    axis = (a - b) / np.maximum(gap, 1e-6)[..., None]
    half = (np.interp(gap, src, dst) / 2)[..., None]
    return np.stack([points[..., 0, :], mid + axis * half, mid - axis * half], axis=-2)


def hold_offset(points: np.ndarray) -> float:
    """Hand's holding width minus ROBOT_HOLD_CM, cm (mode of still openings in 3-8 cm)."""
    opening = np.linalg.norm(points[:, 1] - points[:, 2], axis=-1)
    still = (np.abs(np.diff(opening, prepend=opening[0])) < 0.1) & (opening > 3) & (opening < OPEN_MAX_CM)
    if still.sum() < 50:
        return 0.0
    counts, edges = np.histogram(opening[still], bins=np.arange(3, OPEN_MAX_CM + 0.01, 0.25))
    return float(edges[counts.argmax()] + 0.125 - ROBOT_HOLD_CM)


def split_ranges(n: int, eval_frac: float) -> dict[str, tuple[int, int]]:
    """Train/eval frame ranges; the last ``eval_frac`` is eval."""
    n_eval = int(np.ceil(n * eval_frac))
    return {"train": (0, n - n_eval), "eval": (n - n_eval, n)}


def robot_episodes(root: Path) -> list[str]:
    meta = json.loads((root / "meta.json").read_text())
    return sorted(k for k, v in meta.items() if v["agent"].startswith("robot"))


# --- model -------------------------------------------------------------------

class IDM(nn.Module):
    def __init__(self, past: int, future: int, images: bool, d: int = 192, layers: int = 4,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        window = past + 1 + future
        self.past, self.future, self.centre, self.images = past, future, past, images
        self.skel = nn.Sequential(nn.Linear(SKEL_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.img = nn.Sequential(nn.LayerNorm(IMG_DIM), nn.Linear(IMG_DIM, d)) if images else None
        self.pos = nn.Parameter(torch.zeros(1, window, d))
        nn.init.normal_(self.pos, std=0.02)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, OUT_DIM))
        # Input/target normalisation, saved with the weights.
        self.register_buffer("x_mean", torch.zeros(SKEL_DIM))
        self.register_buffer("x_std", torch.ones(SKEL_DIM))
        self.register_buffer("y_mean", torch.zeros(OUT_DIM))
        self.register_buffer("y_std", torch.ones(OUT_DIM))

    def forward(self, skel: torch.Tensor, img: torch.Tensor | None = None,
                img_keep: torch.Tensor | None = None) -> torch.Tensor:
        """(B, W, 6), (B, W, 512), (B,) -> normalised (B, 4) prediction."""
        h = self.skel((skel - self.x_mean) / self.x_std)
        if self.img is not None and img is not None:
            hi = self.img(img)
            if img_keep is not None:
                hi = hi * img_keep.view(-1, 1, 1)
            h = h + hi
        h = self.encoder(h + self.pos)
        return self.head(h[:, self.centre])

    def predict_cm(self, *args, **kw) -> torch.Tensor:
        """Same inputs -> the (B, 4) target in cm; ``cmd_points`` turns it into points."""
        return self(*args, **kw) * self.y_std + self.y_mean
