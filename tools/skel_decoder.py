#!/usr/bin/env python3
"""Stage-2 decoder: anchor latent + anchor state + target state -> target latent.

    anchor latent  z_t        (60, 256) SD3 features, as the dataset stores them
    anchor state   s_t        (7 d + n_scalars,)  robot 3 pts, hand 3 pts, cube
                                     (d = point_dim, 3 or 2), then any scalar
                                     channels (the openings)
    target state   s_{t+k}    (7 d + n_scalars,)  stage 1's prediction
    k              1 .. H
                -> z_{t+k}

Transformer over 240 2x2-patch tokens, one token per point and per scalar
channel (x {anchor, target}); rectified flow, adaLN on flow time and k.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange

GRID_H, GRID_W, CH, SRC_P = 6, 10, 16, 4      # dataset layout: (h w) (c s1 s2)
P = 2                                         # this model's patch
N_TOK = (GRID_H * SRC_P // P) * (GRID_W * SRC_P // P)   # 240
TOK_DIM = CH * P * P                          # 64
N_POINTS = 7


def to_tokens(z: torch.Tensor) -> torch.Tensor:
    """(..., 60, 256) dataset latent -> (..., 240, 64) 2x2-patch tokens."""
    x = rearrange(z, '... (h w) (c s1 s2) -> ... (h s1) (w s2) c', h=GRID_H, w=GRID_W, c=CH, s1=SRC_P, s2=SRC_P)
    return rearrange(x, '... (h p1) (w p2) c -> ... (h w) (p1 p2 c)', p1=P, p2=P)


def from_tokens(x: torch.Tensor) -> torch.Tensor:
    """Inverse of ``to_tokens``."""
    h, w = GRID_H * SRC_P // P, GRID_W * SRC_P // P
    x = rearrange(x, '... (h w) (p1 p2 c) -> ... (h p1) (w p2) c', h=h, w=w, p1=P, p2=P, c=CH)
    return rearrange(x, '... (h s1) (w s2) c -> ... (h w) (c s1 s2)', s1=SRC_P, s2=SRC_P)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000 * freqs[None]
    return torch.cat([a.cos(), a.sin()], dim=-1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class SkelDecoder(nn.Module):
    def __init__(self, d: int = 512, depth: int = 8, heads: int = 8, horizon: int = 8,
                 n_scalars: int = 0, point_dim: int = 3):
        super().__init__()
        self.n_scalars, self.point_dim = n_scalars, point_dim
        if n_scalars:
            self.sc_in = nn.Linear(1, d)
            self.sc_type = nn.Embedding(2 * n_scalars, d)
        self.patch_in = nn.Linear(2 * TOK_DIM, d)          # noisy target | anchor
        self.pos = nn.Parameter(torch.randn(1, N_TOK, d) * 0.02)
        self.pt_in = nn.Linear(point_dim, d)
        self.pt_type = nn.Embedding(2 * N_POINTS, d)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.k_emb = nn.Embedding(horizon + 1, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_out = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, TOK_DIM)
        for m in (self.ada_out, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x_noisy, tau, anchor, s_anchor, s_target, k):
        """x_noisy, anchor: (B, 240, 64); s_*: (B, 21 + n_scalars) normalised; tau (B,); k (B,) long."""
        B = x_noisy.shape[0]
        x = self.patch_in(torch.cat([x_noisy, anchor], dim=-1)) + self.pos
        n_pt = self.point_dim * N_POINTS
        pts = torch.cat([s_anchor[:, :n_pt], s_target[:, :n_pt]], dim=1).view(B, 2 * N_POINTS, self.point_dim)
        p = self.pt_in(pts) + self.pt_type.weight[None]
        toks = [x, p]
        if self.n_scalars:
            sc = torch.cat([s_anchor[:, n_pt:n_pt + self.n_scalars],
                            s_target[:, n_pt:n_pt + self.n_scalars]], dim=1)[..., None]
            toks.append(self.sc_in(sc) + self.sc_type.weight[None])
        h = torch.cat(toks, dim=1)
        c = self.t_mlp(timestep_embedding(tau, 256)) + self.k_emb(k)
        for blk in self.blocks:
            h = blk(h, c)
        sh, sc = self.ada_out(c)[:, None].chunk(2, dim=-1)
        h = self.norm_out(h[:, :N_TOK]) * (1 + sc) + sh
        return self.out(h)                                  # velocity, (B, 240, 64)

    def loss(self, target, anchor, s_anchor, s_target, k):
        noise = torch.randn_like(target)
        tau = torch.rand(target.shape[0], device=target.device)
        xt = (1 - tau[:, None, None]) * noise + tau[:, None, None] * target
        v = self(xt, tau, anchor, s_anchor, s_target, k)
        return ((v - (target - noise)) ** 2).mean()

    @torch.no_grad()
    def predict_mean(self, anchor, s_anchor, s_target, k):
        """One-step conditional mean: noise + velocity at tau = 0."""
        x = torch.randn_like(anchor)
        tau = torch.zeros(x.shape[0], device=x.device)
        return x + self(x, tau, anchor, s_anchor, s_target, k)

    @torch.no_grad()
    def sample(self, anchor, s_anchor, s_target, k, steps: int = 20, fix_mask=None, fix_value=None,
               fix_steps=None):
        """``fix_mask`` (B, 240) tokens or (B, 240, 64) entries forced to ``fix_value`` (B, 240, 64) for the
        first ``fix_steps`` steps (all if None); the rest is generated around them."""
        x = torch.randn_like(anchor)
        if fix_mask is not None and fix_mask.dim() == 2:
            fix_mask = fix_mask[..., None]
        for i in range(steps):
            tau = torch.full((x.shape[0],), i / steps, device=x.device)
            v = self(x, tau, anchor, s_anchor, s_target, k)
            if fix_mask is not None and (fix_steps is None or i < fix_steps):
                # project the clean estimate x + (1 - tau) v, then back to a velocity
                left = 1 - i / steps
                x1_hat = torch.where(fix_mask, fix_value.to(x.dtype), x + left * v)
                v = (x1_hat - x) / left
            x = x + v / steps
        return x
