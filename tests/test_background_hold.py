"""tools/stage2_weaver.background_hold: which tokens the B3-b background lock holds.

    .venv/bin/python -m pytest tests/test_background_hold.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage2_weaver import background_hold, entity_tokens  # noqa: E402
from test_quality_metrics import STATE  # noqa: E402


def test_entities_and_ring_free_far_background_held():
    seed_tok = torch.randn(1, 240, 64)
    h = background_hold(np.stack([STATE] * 3), STATE, seed_tok, margin=1)
    held = h.mask[0, 0].numpy().reshape(12, 20)
    ent = entity_tokens(STATE)
    assert h.mask.shape == (1, 3, 240) and torch.equal(h.value[:, 0], seed_tok)
    assert not (held & ent).any()                               # no entity token is held
    r, c = np.argwhere(ent)[0]
    assert not held[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].any()   # nor the 1-token ring around it
    assert held[0, 0] and held.sum() > 60                       # the empty table corner is held


def test_cube_moving_frees_both_its_old_and_new_place():
    moved = STATE.copy()
    moved[12:14] += [0.0, -0.15]                                # cube moves across the table
    held = background_hold(np.stack([moved]), STATE, torch.zeros(1, 240, 64), margin=0).mask[0, 0].numpy()
    assert not (held.reshape(12, 20) & (entity_tokens(STATE) | entity_tokens(moved))).any()
