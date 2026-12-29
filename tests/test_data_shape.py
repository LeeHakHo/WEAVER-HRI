import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from two_stage_keyboard import data_shape  # noqa: E402


def test_data_shape_keeps_origin_and_opening_takes_recorded_contacts():
    # two recorded hand shapes with a 6 cm opening: contacts across the wrist line, or along it
    across = np.array([[0.10, 0.03], [0.10, -0.03]])
    along = np.array([[0.07, 0.0], [0.13, 0.0]])
    bank = {"hand": (np.stack([across, along]), np.array([0.06, 0.06]))}
    prev = np.zeros(18)
    prev[9:18] = [0.2, 0.1, 0, 0.3, 0.13, 0, 0.3, 0.07, 0]      # wrist, contacts 6 cm apart across the wrist line
    cmd = prev[None].copy()
    cmd[0, 9:11] += 0.01                                       # the wrist moves 1 cm in x
    out = data_shape(cmd, prev, "hand", bank)
    p = out[0, 9:18].reshape(3, 3)
    assert np.allclose(p[0], cmd[0, 9:12])                     # origin as commanded
    assert np.allclose(p[1:, :2] - p[0, :2], across)           # nearest recorded shape
    assert np.allclose(out[0, :9], cmd[0, :9])                 # the robot is untouched


def test_key_hand_slides_contacts_on_the_recorded_wrist_and_opening():
    from copy_test import key_hand
    from weaver.hri_layout import Layout
    L = Layout(point_dim=2)
    S = np.zeros((4, 16))
    S[:, 6:12] = [0.2, 0.1, 0.3, 0.12, 0.3, 0.08]       # wrist, contacts 4 cm apart
    S[:, 15] = 0.04
    S[2:, 6] += 0.01                                    # recorded wrist moves 1 cm in x
    S[2:, 9], S[2:, 11] = 0.13, 0.07                    # recorded hand opens to 6 cm
    S[2:, 15] = 0.06
    K = key_hand(L, S, 0, 3)
    p = K[3, 6:12].reshape(3, 2)
    assert np.allclose(p[0], S[3, 6:8])                 # wrist as recorded
    assert np.isclose(np.linalg.norm(p[1] - p[2]), 0.06) and np.isclose(K[3, 15], 0.06)
    assert np.allclose(p[1:].mean(0) - p[0], [0.1, 0.0])   # contacts keep frame 0's offset and line (y)
    assert np.allclose(p[1:, 0], p[0, 0] + 0.1)
    assert np.allclose(np.delete(K, np.s_[6:12], 1), np.delete(S, np.s_[6:12], 1))
