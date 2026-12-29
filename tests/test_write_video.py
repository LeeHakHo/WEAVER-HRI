"""tools/hri_common.write_video: size, padding, PNG copies, and storage loss.

    .venv/bin/python -m pytest tests/test_write_video.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hri_common import write_video  # noqa: E402


def frames(n=5, h=192, w=320):
    """Smooth gradients with a moving box and text: compressible like a rendered frame."""
    y, x = np.mgrid[:h, :w]
    out = []
    for t in range(n):
        f = np.stack([x * 255 // w, y * 255 // h, np.full_like(x, 90)], -1).astype(np.uint8)
        cv2.rectangle(f, (20 + 10 * t, 40), (80 + 10 * t, 100), (30, 30, 30), -1)
        cv2.putText(f, f"t={t}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(f)
    return out


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a.astype(float) - b.astype(float)) ** 2))


def test_roundtrip_psnr(tmp_path):
    src = frames()
    write_video(tmp_path / "v.mp4", src)
    back = imageio.mimread(tmp_path / "v.mp4")
    assert len(back) == len(src) and back[0].shape == src[0].shape
    assert min(psnr(a, b) for a, b in zip(src, back)) > 40


def test_scale_odd_size_and_pngs(tmp_path):
    src = [f[:191, :319] for f in frames(3)]
    write_video(tmp_path / "v.mp4", src, scale=2, png_dir=tmp_path / "png")
    assert imageio.mimread(tmp_path / "v.mp4")[0].shape == (382, 638, 3)
    pngs = sorted((tmp_path / "png").glob("*.png"))
    assert len(pngs) == 3 and cv2.imread(str(pngs[0])).shape == (382, 638, 3)

    write_video(tmp_path / "odd.mp4", src)
    assert imageio.mimread(tmp_path / "odd.mp4")[0].shape == (192, 320, 3)    # padded to even
