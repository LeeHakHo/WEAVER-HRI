"""Point layout of HRI state/action vectors, d = 3 or 2 (planar), from <dataset>/layout.json.

    state   robot 3 pts | hand 3 pts | cube | [robot_open, hand_open]     (no cube slot when "cube": false)
    action  robot 3 pts | hand 3 pts |        [robot_open, hand_open]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LAYOUT_PATH = "layout.json"      # resolved under the dataset root


class Layout:
    def __init__(self, point_dim: int = 3, cube: bool = True):
        if point_dim not in (2, 3):
            raise ValueError(f"point_dim must be 2 or 3, got {point_dim}")
        d = self.d = point_dim
        self.agents = {"robot": slice(0, 3 * d), "hand": slice(3 * d, 6 * d)}
        self.n_pose = 6 * d                       # both agents' points
        self.has_cube = cube
        self.cube = slice(6 * d, 7 * d) if cube else slice(6 * d, 6 * d)
        self.n_points = 7 if cube else 6          # 6 agent points (+ the cube)
        self.open = slice(self.cube.stop, self.cube.stop + 2)

    @classmethod
    def load(cls, root: str | Path) -> "Layout":
        p = Path(root) / LAYOUT_PATH
        if not p.exists():
            return cls(3)
        m = json.loads(p.read_text())
        return cls(m["point_dim"], m.get("cube", True))

    def save(self, root: str | Path) -> None:
        (Path(root) / LAYOUT_PATH).write_text(json.dumps({"point_dim": self.d, "cube": self.has_cube}) + "\n")

    def points(self, x, n: int = 7):
        """(..., >= n*d) -> (..., n, d): the first ``n`` points."""
        return x[..., :n * self.d].reshape(*x.shape[:-1], n, self.d)

    def opening(self, x, agent: str):
        """(..., >= 6d) -> (...,) distance between the agent's two contacts."""
        pts = self.points(x[..., self.agents[agent]], 3)
        return np.linalg.norm(pts[..., 1, :] - pts[..., 2, :], axis=-1)

    def pose_to_model(self, pose: np.ndarray) -> np.ndarray:
        """(..., 18) 3-D control pose -> (..., 6d) the model's point layout."""
        if self.d == 3:
            return pose
        return pose.reshape(*pose.shape[:-1], 6, 3)[..., :2].reshape(*pose.shape[:-1], 12)

    def pose_from_model(self, x: np.ndarray) -> np.ndarray:
        """(..., >= 6d) model vector -> (..., 18) 3-D control pose, z = 0 when planar."""
        if self.d == 3:
            return np.asarray(x[..., :18])
        p = np.asarray(x[..., :12]).reshape(*x.shape[:-1], 6, 2)
        return np.concatenate([p, np.zeros_like(p[..., :1])], axis=-1).reshape(*x.shape[:-1], 18)
