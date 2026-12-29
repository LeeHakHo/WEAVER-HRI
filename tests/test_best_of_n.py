"""B3-c: tools/stage2_weaver.best_of_n keeps the best-scoring draw, and the GT-free score prefers an entity
drawn where its state puts it.

    .venv/bin/python -m pytest tests/test_best_of_n.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_metrics import entity_masks, state_consistency  # noqa: E402
from stage2_weaver import best_of_n  # noqa: E402
from test_quality_metrics import STATE  # noqa: E402


def test_winner_is_returned_and_written_back():
    b, head0 = 2, 3
    roll = SimpleNamespace(frame_buffer={"img": torch.zeros(1, 10, 4)}, bootstrap=b, _buf=lambda r: list(r))
    cands = iter([torch.full((1, b, 4), float(i)) for i in range(3)])

    def draw():                                   # like stage2_chunk: writes its own draw into the buffer
        v = next(cands)
        roll.frame_buffer["img"][:, head0:head0 + b] = v
        return {"img": v, "states": torch.zeros(1, b, 16)}

    new, frames, scores = best_of_n(roll, draw, lambda nw: [nw["img"][0, 0, 0].item()] * b, None, 3, head0,
                                    score=lambda fr, _: [-abs(f[0] - 1) for f in fr])   # candidate 1 wins
    assert scores == [-1, 0, -1] and frames == [1.0, 1.0]
    assert torch.equal(new["img"], torch.full((1, b, 4), 1.0))
    assert torch.equal(roll.frame_buffer["img"][:, head0:head0 + b], new["img"])   # not the last draw (2)
    assert roll.frame_buffer["img"][:, :head0].abs().sum() == 0                     # history untouched


def test_consistency_prefers_the_entity_where_its_state_is():
    img = np.full((192, 320, 3), 200, np.uint8)                    # bright table
    img[entity_masks(STATE)["cube"]] = (200, 20, 20)                # red cube drawn at its state
    moved = STATE.copy()
    moved[12:14] += [0.0, 0.05]                                     # state 5 cm off
    assert state_consistency(img, STATE)["cube"] > state_consistency(img, moved)["cube"]


def test_restore_hold_holds_only_fully_pasted_tokens():
    from stage2_weaver import restore_hold
    cells = np.zeros((24, 40), bool)
    cells[0:2, 0:2] = True                        # token (0, 0): all 4 cells pasted -> held
    cells[2, 2] = True                            # token (1, 1): 1 of 4 cells -> free
    restorer = SimpleNamespace(paste=lambda s, e=None: (np.full((60, 256), s[0], np.float32), cells))
    model = SimpleNamespace(device="cpu", encode_obs=lambda obs: {
        "img": obs["img_features"].reshape(1, -1, 240, 64) + obs["states"][..., :1, None]})
    fut = np.stack([STATE, STATE + 1.0])          # 2 future frames
    h = restore_hold(fut, restorer, model, "img", np.zeros(16), np.ones(16), n_steps=5)
    assert h.mask.shape == (1, 2, 240) and h.n_steps == 5
    held = h.mask[0, 0].numpy().reshape(12, 20)
    assert held[0, 0] and held.sum() == 1
    assert torch.allclose(h.value[0, 1], torch.full((240, 64), 2 * (STATE[0] + 1.0)))   # frame 1's own paste
