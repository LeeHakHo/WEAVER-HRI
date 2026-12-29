"""Restore the cube's, the gripper's and the hand's look from a sharp reference frame.

Each entity is cut out of the reference by colour near its projected points,
moved to its pose in the target state (translation for the cube, a similarity
fit on the 3 points for the robot and the hand), and pasted into the SD3
latent grid (24 x 40 cells of 8 px, 16 channels). The decoder then holds the
pasted cells for its first denoising steps only, so the shape comes from the
reference and the details are still generated.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from einops import rearrange

from region_mask import IMG_H, IMG_W, Projector
from skel_decoder import CH, GRID_H, GRID_W, SRC_P, to_tokens

LAT_PX = 8
LAT_H, LAT_W = IMG_H // LAT_PX, IMG_W // LAT_PX      # 24, 40
REACH = {"robot": 28, "hand": 28, "cube": 20}        # px around the points searched for the entity
MAX_OPEN_CHANGE = 0.01                                 # m; skip robot/hand when the opening changed more
OPEN_DIM = {"robot": 14, "hand": 15}
ORDER = ("robot", "hand", "cube")                      # later entities are pasted on top


def to_grid(z: np.ndarray) -> np.ndarray:
    """(60, 256) dataset latent -> (24, 40, 16)."""
    return rearrange(z, '(h w) (c s1 s2) -> (h s1) (w s2) c', h=GRID_H, w=GRID_W, c=CH, s1=SRC_P, s2=SRC_P)


def from_grid(g: np.ndarray) -> np.ndarray:
    return rearrange(g, '(h s1) (w s2) c -> (h w) (c s1 s2)', s1=SRC_P, s2=SRC_P)


def colour_mask(rgb: np.ndarray, entity: str) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    if entity == "cube":
        return (r > 90) & (r - g > 50) & (r - b > 40)
    if entity == "robot":
        return np.maximum(np.maximum(r, g), b) < 70
    return (r - b > 25) & (g > 60) & (r < 250) & ~((r - g > 50) & (r - b > 40))   # skin, not the cube


class Restorer:
    def __init__(self, projector: Projector, ref_latent: np.ndarray, ref_rgb: np.ndarray, ref_state: np.ndarray,
                 colour=None):
        """ref_latent (60, 256) raw, ref_rgb (192, 320, 3) uint8, ref_state (S,) metres.
        colour(rgb, entity) -> bool mask; default this module's colour_mask (absolute thresholds)."""
        colour = colour or colour_mask
        self.pj, self.ref_state = projector, ref_state
        self.ref_grid = to_grid(ref_latent).astype(np.float32)
        self.masks = {}
        for e in ORDER:
            uv = projector.pixels(ref_state, e)
            near = np.zeros((IMG_H, IMG_W), np.uint8)
            if len(uv) == 1:
                cv2.circle(near, tuple(int(x) for x in uv[0]), REACH[e], 1, -1)
            else:
                cv2.fillConvexPoly(near, cv2.convexHull(uv.astype(np.int32)), 1)
                near = cv2.dilate(near, np.ones((2 * REACH[e] + 1,) * 2, np.uint8))
            m = (colour(ref_rgb, e) & near.astype(bool)).astype(np.float32)
            m = cv2.resize(m, (LAT_W, LAT_H), interpolation=cv2.INTER_AREA) > 0.25
            self.masks[e] = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)

    def _warp(self, state: np.ndarray, e: str):
        src, dst = self.pj.pixels(self.ref_state, e), self.pj.pixels(state, e)
        if len(src) == 1:
            dx, dy = dst[0] - src[0]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
        else:
            M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32))
        M = M.astype(np.float32).copy()
        M[:, 2] /= LAT_PX                                   # pixels -> latent cells
        g = cv2.warpAffine(self.ref_grid, M, (LAT_W, LAT_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = cv2.warpAffine(self.masks[e], M, (LAT_W, LAT_H), flags=cv2.INTER_LINEAR) > 0.5
        return g, m

    def paste(self, state: np.ndarray, entities=ORDER):
        """-> (60, 256) pasted latent (raw), (24, 40) bool cells that were pasted."""
        out = np.zeros_like(self.ref_grid)
        mask = np.zeros((LAT_H, LAT_W), bool)
        for e in ORDER:
            if e not in entities or not self.masks[e].any():
                continue
            if e in OPEN_DIM and abs(state[OPEN_DIM[e]] - self.ref_state[OPEN_DIM[e]]) > MAX_OPEN_CHANGE:
                continue
            g, m = self._warp(state, e)
            out[m] = g[m]
            mask |= m
        return from_grid(out), mask

    def fix(self, states: np.ndarray, l_mean, l_std, entities=ORDER, device="cuda"):
        """states (B, S) metres -> fix_mask (B, 240, 64) bool, fix_value (B, 240, 64) normalised tokens."""
        vals, masks = zip(*(self.paste(s, entities) for s in states))
        z = torch.from_numpy(np.stack(vals)).float().to(device)
        m = torch.from_numpy(np.stack([from_grid(np.repeat(x[..., None], CH, -1)) for x in masks])).to(device)
        return to_tokens(m.float()) > 0.5, to_tokens((z - l_mean) / l_std)
