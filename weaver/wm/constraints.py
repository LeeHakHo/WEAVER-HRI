"""Constraints on the generated states, applied while a chunk denoises.

With an x-prediction model every denoising step yields an estimate of the clean
future states. A constraint projects that estimate before the Euler step, so
the trajectory is pulled toward the constrained value and lands on it exactly
when each frame reaches t = 1. The unconstrained dimensions stay free and are
generated conditioned on the constrained ones.

All values are in the model's normalised state space.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch


class HoldDims:
    """Fix ``dims`` of the future states to ``value`` on ``frames``.

    ``value`` None holds the dims at their value in the last history frame.
    ``frames`` are indices into the chunk's future frames; None means all.
    """

    def __init__(self, dims: Sequence[int] | slice, value: Optional[torch.Tensor] = None,
                 frames: Optional[Sequence[int]] = None):
        self.dims = dims
        self.value = value
        self.frames = frames

    def project(self, pred: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        """pred (B, H, S) future-state estimate, hist (B, n_hist, S) clean history -> projected pred."""
        out = pred.clone()
        if self.value is None:
            target = hist[:, -1, self.dims].to(pred.dtype)                  # (B, D)
        else:
            target = torch.as_tensor(self.value, device=pred.device, dtype=pred.dtype)
            target = target.expand(pred.shape[0], -1)
        frames = slice(None) if self.frames is None else list(self.frames)
        sub = out[:, frames]
        sub[..., self.dims] = target[:, None]
        out[:, frames] = sub
        return out


class Relation:
    """Cube-agent relation on contiguous future ``frames``, from the frame before them onward.

        grasped  cube = agent contact midpoint + its offset at the reference frame
        pushed   cube = reference cube + the agent's displacement along ``direction`` (>= 0);
                 with no ``direction``, its whole displacement (the cube keeps its offset to the agent's centre)
        released cube = reference cube

    Geometry is computed in metres; ``mean``/``std`` undo the state normalisation.
    Point layout (planar, d = 2): robot 0-2, hand 3-5, cube 6.
    """

    AGENT_POINTS = {"robot": 0, "hand": 3}
    KINDS = ("grasped", "pushed", "released")

    def __init__(self, kind: str, agent: Optional[str], frames: Sequence[int],
                 mean: torch.Tensor, std: torch.Tensor, direction=None, d: int = 2):
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind}")
        frames = list(frames)
        if frames != list(range(frames[0], frames[0] + len(frames))):
            raise ValueError("frames must be contiguous and ascending")
        self.kind, self.agent, self.frames, self.d = kind, agent, frames, d
        self.mean, self.std = mean, std
        self.direction = None if direction is None else torch.as_tensor(direction, dtype=torch.float32)
        self.cube = slice(6 * d, 6 * d + 2)

    def _pt(self, x, i):
        return x[..., i * self.d:i * self.d + 2]

    def _centre(self, x):
        p0 = self.AGENT_POINTS[self.agent]
        return sum(self._pt(x, p0 + j) for j in range(3)) / 3

    def _grip(self, x):
        p0 = self.AGENT_POINTS[self.agent]
        return (self._pt(x, p0 + 1) + self._pt(x, p0 + 2)) / 2

    def project(self, pred: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        mean, std = self.mean.to(pred), self.std.to(pred)
        seq = torch.cat([hist.to(pred.dtype), pred], dim=1) * std + mean   # metres
        n_hist, f0 = hist.shape[1], self.frames[0]
        ref = seq[:, n_hist + f0 - 1]                                        # (B, S)
        cur = seq[:, n_hist + f0:n_hist + f0 + len(self.frames)]           # (B, F, S)
        cube_ref = ref[:, None, self.cube]
        if self.kind == "released":
            new = cube_ref.expand_as(cur[..., self.cube])
        elif self.kind == "grasped":
            new = self._grip(cur) + (cube_ref - self._grip(ref)[:, None])
        elif self.direction is None:
            new = cube_ref + self._centre(cur) - self._centre(ref)[:, None]
        else:
            u = self.direction.to(pred) / self.direction.norm()
            along = ((self._centre(cur) - self._centre(ref)[:, None]) @ u).clamp(min=0)
            new = cube_ref + along[..., None] * u
        out = seq.clone()
        out[:, n_hist + f0:n_hist + f0 + len(self.frames), self.cube] = new
        return ((out - mean) / std)[:, n_hist:]


class KeepShape:
    """Let an agent's points move only together: each keeps its offset from their centroid in the
    last history frame, so a moving gripper or hand cannot open, close or turn on its own.

    ``dims``: the agent's point dims (3 points x ``d``); ``mean``/``std`` undo the state normalisation,
    since a rigid shift in metres is not one in the per-dim normalised space.
    """

    def __init__(self, dims: slice, mean, std, d: int = 2):
        self.dims, self.d = dims, d
        self.mean = torch.as_tensor(mean, dtype=torch.float32)[dims]
        self.std = torch.as_tensor(std, dtype=torch.float32)[dims]

    def project(self, pred: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        m, s = self.mean.to(pred), self.std.to(pred)
        B, H = pred.shape[:2]
        ref = (hist[:, -1, self.dims].to(pred) * s + m).view(B, 1, 3, self.d)
        cur = (pred[..., self.dims] * s + m).view(B, H, 3, self.d)
        new = cur.mean(-2, keepdim=True) + ref - ref.mean(-2, keepdim=True)
        out = pred.clone()
        out[..., self.dims] = (new.reshape(B, H, 3 * self.d) - m) / s
        return out


class ImageHold:
    """Fix image tokens to ``value`` while a chunk denoises: the image counterpart of HoldDims.

    ``mask`` (B, N) bool, or one per future frame (B, H, N); ``value`` (B, N, D) or
    (B, H, N, D), in the model's token space. The clean estimate of the masked tokens
    is overwritten for the first ``n_steps`` denoising steps (rows of the schedule;
    all if None). Held to the end, the tokens land on ``value``; released early, they
    keep its layout and the model fills in the detail.
    """

    def __init__(self, mask: torch.Tensor, value: torch.Tensor, n_steps: Optional[int] = None):
        self.mask = mask if mask.dim() == 3 else mask[:, None]
        self.value = value if value.dim() == 4 else value[:, None]
        self.n_steps = n_steps

    def project(self, pred: torch.Tensor, step: int) -> torch.Tensor:
        """pred (B, H, N, D) clean-image estimate at denoising step ``step`` -> projected pred."""
        if self.n_steps is not None and step >= self.n_steps:
            return pred
        return torch.where(self.mask[..., None].to(pred.device), self.value.to(pred), pred)


def apply_image_constraints(pred: torch.Tensor, step: int, constraints) -> torch.Tensor:
    for c in constraints:
        pred = c.project(pred, step)
    return pred


def apply_constraints(pred: torch.Tensor, hist: torch.Tensor, constraints) -> torch.Tensor:
    if not constraints:
        return pred
    for c in constraints:
        pred = c.project(pred, hist)
    return pred
