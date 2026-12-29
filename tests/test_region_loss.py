"""B5-b: FlowWM.skel_proximity, the per-patch weight of the region loss, is 1 on the skeleton and 0 far from it."""
import types

import torch

from weaver.wm.model import SKEL_MAP_FINE_SIGMA, SKEL_MAP_FINE_SUB, FlowWM

GH, GW, PX = 12, 20, 16


def fake_wm():
    """The skeleton-map buffers of a 12x20-patch FlowWM, with an identity map from state to pixels."""
    sub = (torch.arange(SKEL_MAP_FINE_SUB) + 0.5) / SKEL_MAP_FINE_SUB
    cy, cx = (torch.arange(GH)[:, None] + sub) * PX, (torch.arange(GW)[:, None] + sub) * PX
    centres = torch.stack(torch.broadcast_tensors(cx[None, :, None, :], cy[:, None, :, None]), -1)
    wm = types.SimpleNamespace(skel_map_H=torch.eye(3).repeat(7, 1, 1), skel_map_centres=centres.reshape(GH * GW, -1, 2),
                               _skel_map_fine=True, _skel_map_sigma=SKEL_MAP_FINE_SIGMA)
    wm._skel_gauss = types.MethodType(FlowWM._skel_gauss, wm)
    return wm


def test_proximity_marks_the_patch_under_the_points():
    row, col = 5, 10
    skel = torch.zeros(1, 1, 16)
    skel[0, 0, :14] = torch.tensor([(col + 0.5) * PX, (row + 0.5) * PX]).repeat(7)
    prox = FlowWM.skel_proximity(fake_wm(), skel)
    assert prox.shape == (1, 1, GH * GW)
    assert prox[0, 0, row * GW + col] > 0.8      # sub-grid centres sit 1.4 px off the point: exp(-2 / 2σ²)
    assert prox[0, 0, 0] < 1e-3
