#!/usr/bin/env python3
"""Stage-2 WEAVER (``model.skel_cond``): draws frames for stage 1's predicted skeleton.

``load_stage2`` shares frozen weights with the stage-1 model; ``stage2_chunk``
draws one chunk of a ``StreamingRollout`` and writes it back to its buffer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.wm.constraints import ImageHold                 # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_mask import GRID_H, GRID_W, TOK_PX              # noqa: E402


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
def stage2_chunk(roll, model, head0: int, image_constraints=None) -> dict:
    """Draw the chunk stage 1 just stepped from ``head0`` (``roll.head`` before ``step()``).

    ``image_constraints``: ``weaver.wm.constraints.ImageHold`` list applied while it denoises.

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

    xt = model.generate_latent_rollouts_cached(x1, actions, memory_tokens=mem, skel=skel, two_pass=False,
                                               image_constraints=image_constraints)
    store = roll._buf(range(head0, head0 + b))
    new = {k: xt[k][:, n_hist:n_hist + b] for k in model._img_keys}
    for k, v in new.items():
        roll.frame_buffer[k][:, store] = v.to(roll.frame_buffer[k].dtype)
    new["states"] = skel[:, n_hist:n_hist + b]
    return new


def chunk_scores(cands: list[list[np.ndarray]], states_m: np.ndarray, sharp_w: float = 0.5) -> list[float]:
    """B3-c score of each candidate chunk (list of RGB frames) for the states it was drawn from, (b, S) metres:
    mean state_consistency + sharp_w * (its entity-region sharpness / the candidates' mean - 1)."""
    from quality_metrics import entity_masks, sharpness, state_consistency
    cons, sharp = [], []
    for frames in cands:
        cons.append(np.nanmean([list(state_consistency(f, st).values()) for f, st in zip(frames, states_m)]))
        sharp.append(np.mean([sharpness(f, np.logical_or.reduce(list(entity_masks(st).values())))
                              for f, st in zip(frames, states_m)]))
    return [float(c + sharp_w * (s / np.mean(sharp) - 1)) for c, s in zip(cons, sharp)]


def best_of_n(roll, draw, render, states_m: np.ndarray, n: int, head0: int, score=chunk_scores):
    """B3-c: draw the chunk n times and keep the best.

    ``draw()`` is one ``stage2_chunk`` call for this chunk (new noise each time); ``render(new)`` -> its RGB
    frames; ``score(list of frame lists, states_m)`` -> one number per candidate, higher is better.
    Writes the winner into ``roll.frame_buffer``; -> (winner's ``new`` dict, its frames, all scores).
    """
    news, frames = [], []
    for _ in range(n):
        news.append(draw())
        frames.append(render(news[-1]))
    scores = score(frames, states_m)
    i = int(np.argmax(scores))
    store = roll._buf(range(head0, head0 + roll.bootstrap))
    for k, v in news[i].items():
        if k != "states":
            roll.frame_buffer[k][:, store] = v.to(roll.frame_buffer[k].dtype)
    return news[i], frames[i], scores


def restore_hold(future_m: np.ndarray, restorer, model, key: str, s_mean: np.ndarray, s_std: np.ndarray,
                 n_steps: int | None, entities=("robot", "hand", "cube")) -> ImageHold:
    """B3-d: start each future frame's entities from a sharp reference (``appearance.Restorer``).

    ``future_m`` (H, S) metres: the chunk's skeleton. The restorer pastes each entity of its
    reference frame at that frame's pose into the raw SD3 latent grid (24 x 40 cells); the
    paste goes through ``model.encode_obs`` into stage-2 tokens (12 x 20, 2 x 2 cells each),
    and a token is held only when all 4 of its cells were pasted, for the first ``n_steps``.
    """
    vals, cells = zip(*(restorer.paste(s, entities) for s in future_m))
    dev = model.device
    z = torch.from_numpy(np.stack(vals)).float()[None].to(dev)
    st = torch.from_numpy((future_m - s_mean) / s_std).float()[None].to(dev)
    tok = model.encode_obs({f"{key}_features": z, "states": st})[key]
    mask = np.stack([c.reshape(GRID_H, 2, GRID_W, 2).all(axis=(1, 3)).reshape(-1) for c in cells])
    return ImageHold(torch.from_numpy(mask)[None].to(dev), tok, n_steps)


def idle_hold(future_m: np.ndarray, last_m: np.ndarray, last_tokens: torch.Tensor, idle, margin: int = 1,
              n_steps: int | None = None, whole: bool = False) -> ImageHold | None:
    """Keep the agents with no key (``idle``: names from ``AGENTS``) at the last frame's look (D1).

    A1 holds their points; this holds their pixels, so stage 2 stops redrawing a still hand. Held:
    tokens touching an idle agent in the last frame (state ``last_m``, tokens ``last_tokens`` (B, 240, D)).
    Free: tokens touching anything else (the moving agent, the cube) in the last frame or in that future
    frame, grown by ``margin``, so a moving agent can still pass over the idle one.
    ``whole``: hold every token but the free ones. The hand's mask is a straight band; a forearm drawn at
    another angle leaves it, and holding the band alone lets a second arm grow beside it.
    ``idle`` may name "cube" too, for a cube that stays: else the fingers beside it are redrawn every chunk.
    """
    from quality_metrics import entity_masks

    def tok(m):
        return m.reshape(GRID_H, TOK_PX, GRID_W, TOK_PX).any(axis=(1, 3))

    if not idle:
        return None
    last = entity_masks(last_m)
    held = tok(np.logical_or.reduce([last[a] for a in idle])) | whole
    k = np.ones((2 * margin + 1,) * 2, np.uint8)
    others = [e for e in last if e not in idle]
    mask = []
    for s in future_m:
        fut = entity_masks(s)
        busy = cv2.dilate(tok(np.logical_or.reduce([last[e] | fut[e] for e in others] or [last["cube"] & False])).astype(np.uint8), k)
        mask.append((held & ~busy.astype(bool)).reshape(-1))
    mask = torch.from_numpy(np.stack(mask)).to(last_tokens.device)
    return ImageHold(mask[None].expand(last_tokens.shape[0], -1, -1), last_tokens, n_steps)


def entity_tokens(state_m: np.ndarray) -> np.ndarray:
    """(S,) metres -> (12, 20) bool: tokens touching the robot, the hand (arms included) or the cube."""
    from quality_metrics import entity_masks
    m = np.logical_or.reduce(list(entity_masks(state_m).values()))
    return m.reshape(GRID_H, TOK_PX, GRID_W, TOK_PX).any(axis=(1, 3))


def background_hold(future_m: np.ndarray, seed_state_m: np.ndarray, seed_tokens: torch.Tensor,
                    margin: int = 2, n_steps: int | None = None) -> ImageHold:
    """Keep each future frame's background at the last seed frame's tokens (B3-b).

    ``future_m`` (H, S) metres: the chunk's skeleton from stage 1; ``seed_state_m`` (S,) the
    seed frame's state; ``seed_tokens`` (B, 240, D) its image tokens. Tokens touching an entity
    in the seed frame or in that future frame stay free, grown by ``margin`` tokens: the
    seed's own entities have to be redrawn where they moved away from, and the free ring
    around each entity lets the model blend the seam.
    """
    k = np.ones((2 * margin + 1,) * 2, np.uint8)
    seed = entity_tokens(seed_state_m)
    free = np.stack([cv2.dilate((seed | entity_tokens(s)).astype(np.uint8), k) for s in future_m]).astype(bool)
    mask = torch.from_numpy(~free.reshape(len(future_m), -1)).to(seed_tokens.device)
    return ImageHold(mask[None].expand(seed_tokens.shape[0], -1, -1), seed_tokens, n_steps)
