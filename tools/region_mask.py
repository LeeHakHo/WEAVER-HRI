"""Base-frame state -> pixels and stage-2 decoder token masks for the cube task.

The planar state drops z, so each point is projected at its median height from
the 3-D dataset (weaver_hri_cube_v3). Frames are cam_high cropped to
CAMERA_CROP and resized to 320x192; decoder tokens tile that image 12 x 20,
16 px each, in the (h w) order of ``skel_decoder.to_tokens``.
"""
from __future__ import annotations

import numpy as np

from hri_common import CAMERA_CROP, CameraCalib, load_calibration

CAM_KEY = "observation.images.cam_high"
CALIB_REPO = "LeeHakHo/play_hri_cube_hr_1_eef"   # all cube episodes share one calibration
IMG_W, IMG_H = 320, 192
TOK_PX = 16
GRID_H, GRID_W = IMG_H // TOK_PX, IMG_W // TOK_PX

# median z (m) per point: origin, contact_a, contact_b
Z = {"robot": (0.107, 0.082, 0.081), "hand": (0.134, 0.085, 0.086), "cube": (0.098,)}
POINT_IDX = {"robot": (0, 1, 2), "hand": (3, 4, 5), "cube": (6,)}


class Projector:
    def __init__(self, point_dim: int = 2, calib_repo: str = CALIB_REPO):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(calib_repo, "meta/camera_calibration.json", repo_type="dataset")
        self.cam = CameraCalib.from_json(load_calibration(path), CAM_KEY)
        x0, y0, x1, y1 = CAMERA_CROP[CAM_KEY]
        self.offset = np.array([x0, y0], float)
        self.scale = np.array([IMG_W / (x1 - x0), IMG_H / (y1 - y0)])
        self.d = point_dim

    def pixels(self, state: np.ndarray, entity: str) -> np.ndarray:
        """state (S,) raw metres -> (n_points, 2) pixel (u, v) in the 320x192 frame."""
        pts = np.stack([state[i * self.d:i * self.d + 2] for i in POINT_IDX[entity]])
        p = np.concatenate([pts, np.asarray(Z[entity])[:, None]], axis=1)
        uv = self.cam.project(self.cam.base_to_cam(p))
        return (uv - self.offset) * self.scale

    def image_dir_to_base(self, state: np.ndarray, entity: str, dir_img) -> np.ndarray:
        """Unit image-plane direction (du, dv) at the entity -> unit base-frame (dx, dy)."""
        p = np.append(state[POINT_IDX[entity][0] * self.d:POINT_IDX[entity][0] * self.d + 2], Z[entity][0])
        uv0 = self.cam.project(self.cam.base_to_cam(p))
        J = np.stack([self.cam.project(self.cam.base_to_cam(p + e)) - uv0
                      for e in (np.array([1e-3, 0, 0]), np.array([0, 1e-3, 0]))], axis=1) * self.scale[:, None]
        v = np.linalg.solve(J, np.asarray(dir_img, float))
        return v / np.linalg.norm(v)

    def token_mask(self, state: np.ndarray, entity: str, margin: int = 1) -> np.ndarray:
        """(240,) bool: tokens covering the entity's points' bounding box, grown by ``margin`` tokens."""
        uv = self.pixels(state, entity)
        c0, r0 = np.floor(uv.min(0) / TOK_PX).astype(int) - margin
        c1, r1 = np.floor(uv.max(0) / TOK_PX).astype(int) + margin
        m = np.zeros((GRID_H, GRID_W), bool)
        m[max(r0, 0):min(r1, GRID_H - 1) + 1, max(c0, 0):min(c1, GRID_W - 1) + 1] = True
        return m.reshape(-1)
