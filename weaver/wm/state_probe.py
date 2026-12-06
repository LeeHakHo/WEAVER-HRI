"""Frozen state probe: SD3 latent frame -> normalised planar state.

Trained on recorded frames (tools/train_state_probe.py), then used by a
stage-2 WEAVER (``model.state_probe``) to score its own clean-frame estimate
against the skeleton it was asked to draw.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

LAT_C, LAT_H, LAT_W = 16, 24, 40


def tokens_to_latent(x: torch.Tensor, spatial: int) -> torch.Tensor:
    """(..., N, 16*s*s) patch tokens -> (..., 16, 24, 40) latent grid."""
    return rearrange(x, '... (h w) (c s1 s2) -> ... c (h s1) (w s2)',
                     h=LAT_H // spatial, w=LAT_W // spatial, c=LAT_C, s1=spatial, s2=spatial)


class StateProbe(nn.Module):
    def __init__(self, n_states: int = 16, width: int = 128):
        super().__init__()
        self.register_buffer('mean', torch.zeros(LAT_C, 1, 1))
        self.register_buffer('std', torch.ones(LAT_C, 1, 1))
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(LAT_C, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(),      # 12 x 20
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.GELU(),
            nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1), nn.GELU(),  # 6 x 10
            nn.Flatten(),
            nn.Linear(2 * w * 6 * 10, 512), nn.GELU(),
            nn.Linear(512, n_states),
        )

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        """lat (..., 16, 24, 40) raw SD3 latent -> (..., n_states)."""
        lead = lat.shape[:-3]
        x = (lat.reshape(-1, LAT_C, LAT_H, LAT_W) - self.mean) / self.std
        return self.net(x).reshape(*lead, -1)


class KeypointProbe(nn.Module):
    """Full-resolution CNN; one heatmap per point, spatial-softmax (u, v) + pooled features -> state."""

    def __init__(self, n_states: int = 16, n_points: int = 7, width: int = 128):
        super().__init__()
        self.register_buffer('mean', torch.zeros(LAT_C, 1, 1))
        self.register_buffer('std', torch.ones(LAT_C, 1, 1))
        w = width
        blk = lambda i, o, d=1: [nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.GELU()]  # noqa: E731
        self.body = nn.Sequential(*blk(LAT_C + 2, w), *blk(w, w), *blk(w, w, 2), *blk(w, w, 4), *blk(w, w, 8), *blk(w, w))
        self.heat = nn.Conv2d(w, n_points, 1)
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.head = nn.Sequential(nn.Linear(n_points * 2 + 2 * w, 512), nn.GELU(), nn.Linear(512, n_states))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, LAT_H), torch.linspace(-1, 1, LAT_W), indexing='ij')
        self.register_buffer('grid', torch.stack([xs, ys]))                       # (2, H, W)

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        lead = lat.shape[:-3]
        x = (lat.reshape(-1, LAT_C, LAT_H, LAT_W) - self.mean) / self.std
        f = self.body(torch.cat([x, self.grid.expand(len(x), -1, -1, -1)], 1))
        a = torch.softmax(self.heat(f).flatten(2) * self.temp, -1)                 # (B, P, HW)
        uv = torch.einsum('bpn,cn->bpc', a, self.grid.flatten(1))                  # (B, P, 2)
        pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
        return self.head(torch.cat([uv.flatten(1), pooled], 1)).reshape(*lead, -1)


PROBES = {'cnn': StateProbe, 'kp': KeypointProbe}


def load_probe(path: str, device='cpu') -> nn.Module:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    p = PROBES[ck.get('kind', 'cnn')](**ck['kwargs'])
    p.load_state_dict(ck['model'])
    p.eval().requires_grad_(False)
    return p.to(device)
