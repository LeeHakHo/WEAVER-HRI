"""Image-quality metrics for rendered frames: sharpness, LPIPS and per-entity pixel masks.

Frames are RGB uint8 (H, W, 3). Entity masks are in the 320x192 stage-2 frame and
cover the robot and the person's arm out to the image edge, so a region score
sees the whole arm, not only the gripper or the hand.

    .venv/bin/python -m pytest tests/test_quality_metrics.py -q
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_mask import IMG_H, IMG_W, Projector       # noqa: E402
from weaver.utils.metrics import lpips_model           # noqa: E402

ENTITIES = ("robot", "hand", "cube")
# The robot arm comes in from its mount, off the right edge: the mask is the hull of
# the gripper points and the mount seen at the arm's lowest and highest reach. The
# mount is the least-squares meeting point of the gripper approach axes over the
# train states (base frame, m).
ROBOT_MOUNT_XY = (0.039, -0.503)
ROBOT_MOUNT_Z = (0.0, 0.35)
# The person's forearm runs on from the wrist, away from the thumb and index tips, to
# the left edge; when that direction points right it is taken as horizontal.
HAND_ARM_HALF_W = 14                                # px, half-width of the forearm band
PAD = {"robot": 16, "hand": 14, "cube": 18}         # px grown around the entity's points


def sharpness(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian of the grey image, over ``mask`` (H, W) bool if given."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    lap = cv2.Laplacian(g.astype(np.float64), cv2.CV_64F)
    return float((lap[mask] if mask is not None else lap).var())


@functools.cache
def _lpips(device: str):
    return lpips_model("lpips", device)


def lpips_score(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> float:
    """Mean LPIPS (VGG) between RGB uint8 frames (H, W, 3) or (N, H, W, 3); lower is closer."""
    def t(x):
        x = np.asarray(x)
        return torch.from_numpy(x.reshape(-1, *x.shape[-3:])).float().permute(0, 3, 1, 2).to(device) / 127.5 - 1
    with torch.no_grad():
        return float(_lpips(device)(t(a), t(b)).mean())


@functools.cache
def _projector() -> Projector:
    return Projector()


def entity_masks(state: np.ndarray, pj: Projector | None = None) -> dict[str, np.ndarray]:
    """Raw-metre state (S,) -> {robot, hand, cube: (192, 320) bool}; robot and hand include the arm."""
    pj = pj or _projector()
    out = {}
    for e in ENTITIES:
        m = np.zeros((IMG_H, IMG_W), np.uint8)
        uv = pj.pixels(state, e)
        if not np.isfinite(uv).all():          # entity not tracked in this frame
            out[e] = m.astype(bool)
            continue
        hull = uv
        if e == "robot":
            mount = np.array([[*ROBOT_MOUNT_XY, z] for z in ROBOT_MOUNT_Z])
            hull = np.concatenate([uv, (pj.cam.project(pj.cam.base_to_cam(mount)) - pj.offset) * pj.scale])
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(hull).astype(np.int32)), 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PAD[e] + 1,) * 2))
        if e == "hand":
            d = uv[0] - uv[1:].mean(0)
            if d[0] >= 0:
                d = np.array([-1.0, 0.0])
            end = uv[0] + d / np.linalg.norm(d) * 2 * IMG_W
            cv2.line(m, tuple(np.round(uv[0]).astype(int)), tuple(np.round(end).astype(int)), 1,
                     thickness=2 * HAND_ARM_HALF_W)
        out[e] = m.astype(bool)
    return out


def colour_mask(rgb, e):
    """Masks relative to brightness: decoded frames are dim (table ~120), so fixed thresholds miss."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    cube = (r > 40) & (g < 0.25 * r) & (b < 0.3 * r)
    if e == "cube":
        return cube
    if e == "robot":
        return np.maximum(np.maximum(r, g), b) < 40
    return (r > 35) & (g > 0.3 * r) & (g < 0.8 * r) & (b < g) & ~cube


KEY_R = 6                                           # px, disk around each projected point checked for colour


def occluded(state: np.ndarray, pj: Projector | None = None, masks: dict | None = None) -> set[str]:
    """Entities with at least half their projected points inside the robot's or the hand's mask (the arm
    included): the other agent may cover them, so their colour can be missing without any smear."""
    pj = pj or _projector()
    masks = masks or entity_masks(state, pj)
    out = set()
    for e in ENTITIES:
        uv = pj.pixels(state, e)
        if not np.isfinite(uv).all():
            continue
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, IMG_W - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, IMG_H - 1)
        if any(masks[o][v, u].mean() >= 0.5 for o in ("robot", "hand") if o != e):
            out.add(e)
    return out


def state_consistency(img: np.ndarray, state: np.ndarray, pj: Projector | None = None) -> dict[str, float]:
    """How well a rendered frame draws each entity where ``state`` puts it, without a recorded frame.

    precision: share of the entity-coloured pixels near the entity (its mask grown by 2 PAD) that fall
    inside its mask: a ghost or a smear spreading away from the points lowers it.
    coverage: share of its projected points with that colour within KEY_R px: a missing part lowers it.
    -> {entity: (precision + coverage) / 2}, nan for an entity not tracked or not seen at all.
    """
    pj = pj or _projector()
    masks = entity_masks(state, pj)
    out = {}
    for e in ENTITIES:
        m = masks[e]
        c = colour_mask(img, e)
        near = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * PAD[e] + 1,) * 2))
        seen = (c & near.astype(bool)).sum()
        uv = pj.pixels(state, e)
        if not m.any() or seen < 20 or not np.isfinite(uv).all():
            out[e] = np.nan
            continue
        hits = []
        for u, v in np.round(uv).astype(int):
            y0, y1, x0, x1 = max(v - KEY_R, 0), v + KEY_R + 1, max(u - KEY_R, 0), u + KEY_R + 1
            hits.append(bool(c[y0:y1, x0:x1].any()))
        out[e] = ((c & m).sum() / seen + np.mean(hits)) / 2
    return out
