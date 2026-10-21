#!/usr/bin/env python3
"""Stage-2 WEAVER (``model.skel_cond``): draws frames for stage 1's predicted skeleton.

``load_stage2`` shares frozen weights with the stage-1 model; ``stage2_chunk``
draws one chunk of a ``StreamingRollout`` and writes it back to its buffer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402


def load_stage2(checkpoint: str, base, checkpoint_name: str = "checkpoint.pt",
                overrides: list[str] | None = None, device: str = "cuda"):
    """-> (stage-2 WEAVER, cfg), its frozen weights shared with ``base``."""
    cfg = load_eval_config(checkpoint, list(overrides or []))
    if not getattr(cfg.model, "skel_cond", False):
        raise ValueError(f"{checkpoint} is not a skel_cond model")
    model, _ = build_model(cfg, "cpu")
    ck = load_finetuned(model, checkpoint, cfg, checkpoint_name=checkpoint_name, device="cpu")
    own = {k.removeprefix("_orig_mod.").removeprefix("module.") for k in ck["model"]}

    base_params = dict(base.named_parameters())
    shared, checked = 0, 0
    for name, p in list(model.named_parameters()):
        q = base_params.get(name)
        if name in own or q is None or q.shape != p.shape:
            continue
        if checked < 8:                     # sanity-check that the bases match
            if not torch.equal(p.data, q.data.to(p.device, p.dtype)):
                raise RuntimeError(f"frozen tensor {name} differs between the two models")
            checked += 1
        mod_name, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(mod_name), attr, q)
        shared += p.numel()
    model.to(device)
    model.ema.to(device)
    model.device = device
    model.eval()
    model._use_precomputed_features = True
    own_n = sum(p.numel() for n, p in model.named_parameters() if n in own)
    print(f"[stage2] shares {shared / 1e6:.0f}M frozen parameters with stage 1; "
          f"{own_n / 1e6:.1f}M of its own")
    return model, cfg


@torch.no_grad()
def stage2_chunk(roll, model, head0: int) -> dict:
    """Draw the chunk stage 1 just stepped from ``head0`` (``roll.head`` before ``step()``).

    Writes the first ``bootstrap`` frames into ``roll.frame_buffer``; returns them (B, bootstrap, ...).
    """
    n_hist, H, b = roll.n_hist, roll.horizon, roll.bootstrap
    idx = roll._buf(range(head0 - n_hist, head0 + H))
    x1 = {}
    for k, buf in roll.frame_buffer.items():
        x1[k] = torch.zeros(roll._B, n_hist + H, *buf.shape[2:], device=buf.device, dtype=buf.dtype)
        x1[k][:, :n_hist] = buf[:, idx[:n_hist]]
    actions = roll.action_buffer[:, idx]
    skel = roll.last_chunk["states"].to(x1["states"].dtype)

    mem = None
    if roll.n_memory:
        m_idx = roll._buf([head0 - (roll.n_memory - j) * roll.t_memory for j in range(roll.n_memory)])
        mem_obs = {f"{k}_features": roll.frame_buffer[k][:, m_idx] for k in model._img_keys}
        mem_obs["states"] = roll.frame_buffer["states"][:, m_idx]
        mem = model.encode_memory_obs(mem_obs)

    xt = model.generate_latent_rollouts_cached(x1, actions, memory_tokens=mem, skel=skel, two_pass=False)
    store = roll._buf(range(head0, head0 + b))
    new = {k: xt[k][:, n_hist:n_hist + b] for k in model._img_keys}
    for k, v in new.items():
        roll.frame_buffer[k][:, store] = v.to(roll.frame_buffer[k].dtype)
    new["states"] = skel[:, n_hist:n_hist + b]
    return new
