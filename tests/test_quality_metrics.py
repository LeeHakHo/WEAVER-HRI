"""tools/quality_metrics.py on synthetic images and one recorded state.

    .venv/bin/python -m pytest tests/test_quality_metrics.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quality_metrics import entity_masks, lpips_score, sharpness  # noqa: E402

# val episode 11900, frame 20 (raw metres): robot gripper mid-frame pointing left,
# hand reaching in from the left, cube top-centre
STATE = np.array([-0.028, 0.068, -0.069, 0.185, 0.011, 0.186, -0.004, 0.249, -0.03, 0.14,
                  -0.053, 0.113, 0.186, 0.005, 0.08, 0.036])


def textured(seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(0, 256, (48, 80, 3), dtype=np.uint8), (320, 192), interpolation=cv2.INTER_NEAREST)
    return img


def test_sharpness_drops_with_blur():
    img = textured()
    s = [sharpness(cv2.GaussianBlur(img, (0, 0), k)) if k else sharpness(img) for k in (0, 1, 3)]
    assert s[0] > s[1] > s[2]


def test_sharpness_mask_selects_region():
    img = textured()
    img[:, 160:] = cv2.GaussianBlur(img, (0, 0), 4)[:, 160:]
    left = np.zeros(img.shape[:2], bool)
    left[:, :150] = True
    assert sharpness(img, left) > 5 * sharpness(img, ~left & (np.arange(320) > 170))


def test_lpips_orders_blur():
    img = textured()
    assert lpips_score(img, img) < 1e-4
    assert lpips_score(img, cv2.GaussianBlur(img, (0, 0), 1)) < lpips_score(img, cv2.GaussianBlur(img, (0, 0), 3))


def test_entity_masks_cover_points_and_arms():
    m = entity_masks(STATE)
    assert set(m) == {"robot", "hand", "cube"}
    assert all(v.shape == (192, 320) and v.dtype == bool for v in m.values())
    assert m["robot"][131, 160] and m["robot"][157, 109]        # gripper origin, a jaw tip
    assert m["hand"][122, 73] and m["hand"][147, 142]           # wrist, index tip
    assert m["cube"][43, 191]
    assert m["robot"][:, -1].any() and not m["robot"][:, 0].any()   # arm reaches the right edge only
    assert m["hand"][:, 0].any() and not m["hand"][:, -1].any()     # forearm reaches the left edge only
    assert 0.005 < m["cube"].mean() < 0.03


def test_entity_masks_untracked_is_empty():
    s = STATE.copy()
    s[6:12] = np.nan
    assert not entity_masks(s)["hand"].any()
