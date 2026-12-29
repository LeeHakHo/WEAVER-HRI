"""D1 idle_hold: an idle hand is held at its last look, but never where the moving robot or the cube is."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quality_metrics import entity_masks          # noqa: E402
from region_mask import GRID_H, GRID_W, TOK_PX     # noqa: E402
from stage2_weaver import idle_hold                # noqa: E402

STATES = Path(__file__).resolve().parents[1] / "data/weaver_hri_cube_v3p/annotation_rewards/val/11900.json"


def tok(m):
    return m.reshape(GRID_H, TOK_PX, GRID_W, TOK_PX).any(axis=(1, 3)).reshape(-1)


def test_idle_hand_held_off_the_robot_and_cube():
    last = np.asarray(json.load(open(STATES))["states"][30], float)
    fut = np.repeat(last[None], 5, axis=0)
    fut[:, 0:6:2] += np.linspace(0.01, 0.05, 5)[:, None]          # the robot's 3 points move 1-5 cm in x
    value = torch.randn(1, GRID_H * GRID_W, 64)
    h = idle_hold(fut, last, value, ["hand"])
    assert h.mask.shape == (1, 5, GRID_H * GRID_W) and h.value.shape == (1, 1, GRID_H * GRID_W, 64)
    assert h.mask.any()
    for t, s in enumerate(fut):
        busy = tok(entity_masks(s)["robot"] | entity_masks(last)["robot"] | entity_masks(last)["cube"])
        assert not (h.mask[0, t].numpy() & busy).any()
        assert not (h.mask[0, t].numpy() & ~tok(entity_masks(last)["hand"])).any()
    assert idle_hold(fut, last, value, []) is None


def test_whole_holds_everything_but_the_moving_robot_and_the_cube():
    last = np.asarray(json.load(open(STATES))["states"][30], float)
    fut = np.repeat(last[None], 5, axis=0)
    fut[:, 0:6:2] += np.linspace(0.01, 0.05, 5)[:, None]
    value = torch.randn(1, GRID_H * GRID_W, 64)
    band, whole = (idle_hold(fut, last, value, ["hand"], whole=w).mask[0].numpy() for w in (False, True))
    hand = tok(entity_masks(last)["hand"])
    assert (whole[:, hand] == band[:, hand]).all()                 # the same on the hand and its band
    assert whole.sum() > band.sum()                                # and the table beside it is held too
    for t, s in enumerate(fut):
        assert not (whole[t] & tok(entity_masks(s)["robot"] | entity_masks(last)["cube"])).any()


def test_nothing_moves_when_the_cube_stays_too():
    last = np.asarray(json.load(open(STATES))["states"][30], float)
    fut = np.repeat(last[None], 5, axis=0)
    value = torch.randn(1, GRID_H * GRID_W, 64)
    assert idle_hold(fut, last, value, ["robot", "hand", "cube"], whole=True).mask.all()
    h = idle_hold(fut, last, value, ["hand", "cube"], whole=True).mask[0, 0].numpy()
    assert not (h & tok(entity_masks(last)["robot"])).any()        # a moving robot is still free
