import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from two_stage_keyboard import jaw_slide  # noqa: E402

LIM = {"robot": {"open_lo": 0.0, "open_hi": 0.08}}


def _side_and_opening(pose):
    o, a, b = pose[:9].reshape(3, 3)
    m, v = (a + b) / 2 - o, a - b
    return m[0] * v[1] - m[1] * v[0], np.linalg.norm(v)


def test_gripper_closes_to_zero_and_opens_again_on_its_own_sides():
    target = np.zeros(18)
    target[:9] = [0, 0, 0.1, -0.035, 0.117, 0, 0.035, 0.117, 0]     # origin, contacts 7 cm apart
    side0 = np.sign(_side_and_opening(target)[0])
    if side0 < 0:                                                    # recorded side is positive
        target[3:9] = np.concatenate([target[6:9], target[3:6]])
    for amt, want in ((-0.01, 0.0), (-0.01, 0.0), (0.01, 0.08)):
        chunk = jaw_slide(np.repeat(target[None], 8, 0), target, amt, LIM)
        for pose in chunk:
            side, op = _side_and_opening(pose)
            assert op < 1e-9 or side > 0
        assert np.isclose(_side_and_opening(chunk[-1])[1], want)
        assert np.allclose(chunk[:, 9:], 0)                          # the hand is untouched
        target = chunk[-1]


def test_closing_stops_at_the_cube_between_the_jaws():
    target = np.zeros(18)
    target[:9] = [0, 0, 0.1, -0.04, 0.117, 0, 0.04, 0.117, 0]
    close = lambda cube: _side_and_opening(       # noqa: E731
        jaw_slide(np.repeat(target[None], 8, 0), target, -0.01, LIM, np.array(cube))[-1])[1]
    assert np.isclose(close([0.01, 0.10]), 0.043)       # between the jaws
    assert close([0.0, 0.20]) < 1e-9                    # ahead of the tips
    assert close([0.08, 0.10]) < 1e-9                   # beside the gripper


def test_hand_stops_at_the_cube_and_does_not_reopen_on_a_second_close():
    lim = {"hand": LIM["robot"]}
    target = np.zeros(18)
    target[9:] = [0, 0.3, 0.1, 0.035, 0.2, 0, -0.035, 0.2, 0]
    gap = lambda p: np.linalg.norm(p[12:15] - p[15:18])                 # noqa: E731
    held = jaw_slide(np.repeat(target[None], 8, 0), target, -0.01, lim, np.array([0.0, 0.21]), "hand")[-1]
    assert np.isclose(gap(held), 0.047)
    shut = jaw_slide(np.repeat(target[None], 8, 0), target, -0.01, lim, np.array([0.2, 0.2]), "hand")[-1]
    assert gap(shut) < 1e-9
    assert gap(jaw_slide(np.repeat(shut[None], 8, 0), shut, -0.01, lim, None, "hand")[-1]) < 1e-9


def test_a_second_close_chunk_keeps_a_cube_that_sits_aside():
    target = np.zeros(18)
    target[:9] = [0, 0, 0.1, -0.04, 0.117, 0, 0.04, 0.117, 0]
    for _ in range(3):                                   # 2.9 cm aside: inside 8 cm jaws, just outside 4.3 cm ones
        target = jaw_slide(np.repeat(target[None], 8, 0), target, -0.01, LIM, np.array([0.029, 0.11]))[-1]
    assert np.isclose(_side_and_opening(target)[1], 0.043)
