import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from two_stage_keyboard import CubeEye  # noqa: E402


class FlatCamera:
    """400 px per metre, y to the left, x up."""

    def pixels(self, s, e):
        return np.array([[160 - 400 * s[13], 96 - 400 * s[12]]])


def frame(u, v, half=11, cover=0):
    f = np.full((192, 320, 3), 120, np.uint8)
    f[v - half:v + half + 1, u - half:u + half + 1] = (150, 20, 25)
    f[v - half:v + half + 1, u - half:u - half + cover] = (120, 80, 60)
    return f


def test_gap_is_from_the_state_cube_to_the_drawn_one():
    s = np.zeros(16)
    eye = CubeEye(FlatCamera(), frame(164, 90), s, slice(12, 14))      # the seed's own offset is (4, -6) px
    assert np.allclose(eye.gap(frame(164, 90), s), 0, atol=1e-6)
    assert np.allclose(eye.gap(frame(124, 90), s), [0, 0.1], atol=1e-6)   # drawn 40 px further left: +y
    assert np.allclose(eye.gap(frame(164, 50), s), [0.1, 0], atol=1e-6)


def test_a_covered_cube_gives_no_gap():
    s = np.zeros(16)
    eye = CubeEye(FlatCamera(), frame(164, 90), s, slice(12, 14))
    assert eye.gap(frame(124, 90, cover=10), s) is None
    assert eye.gap(np.full((192, 320, 3), 120, np.uint8), s) is None


def test_clean_puts_the_seed_cube_back():
    from two_stage_keyboard import CubeEye
    table = np.full((192, 320, 3), 150, np.uint8)
    seed = table.copy()
    seed[80:110, 140:166] = (150, 20, 25)
    eye = CubeEye.__new__(CubeEye)
    eye.seed = seed
    now = table.copy()
    now[76:116, 170:206] = (150, 20, 25)             # drawn swollen and 34 px to the right
    now[90:116, 160:180] = (170, 110, 85)            # a finger over its corner
    out, keep = eye.clean(now)
    red = CubeEye.red(out)
    assert abs(int(red.sum()) - 30 * 26) < 130       # the seed's size again
    v, u = np.nonzero(red)
    assert abs(u.mean() - 188) < 6 and abs(v.mean() - 95) < 4
    assert keep[95 // 16, 188 // 16] and not keep[:, :9].any()
    assert np.array_equal(out[:, :140], now[:, :140])
    assert eye.clean(table) is None              # no cube in sight
