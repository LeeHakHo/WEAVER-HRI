"""ImageHold in WEAVER.generate_latent_rollouts_cached, with a stub network in place of the transformer.

The stub always predicts the same clean target, so free tokens end on the target and
held tokens must end on the ImageHold value instead.

    .venv/bin/python -m pytest tests/test_image_hold.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.wm.constraints import ImageHold  # noqa: E402
from weaver.wm.model import WEAVER  # noqa: E402

B, N_HIST, H, N, D, STEPS = 1, 2, 4, 6, 3, 5
KEY = "cam"


class StubNet:
    """Predicts ``target`` as the clean frame (x-pred) or the velocity toward it (v-pred)."""
    training = False
    self_attn_blocks = [None]

    def __init__(self, target: dict, flow_loss: str):
        self.target, self.flow_loss = target, flow_loss

    def forward_cached(self, xt, actions, t, memory_tokens, cache_k, cache_v, cache_meta, mode, n_hist,
                       t_state=None, skel=None):
        out = {}
        for k, x in xt.items():
            tt = (t_state if (k == "states" and t_state is not None) else t)
            tt = tt.view(*tt.shape, *([1] * (x.dim() - 2)))
            pred = self.target[k] if self.flow_loss == "x-pred" else (self.target[k] - x) / (1 - tt).clamp(min=1e-2)
            out[k] = pred if mode == "write" else pred[:, n_hist:]
        return out


def make(diff_forcing: bool, flow_loss: str, target: dict) -> WEAVER:
    m = WEAVER.__new__(WEAVER)
    nn.Module.__init__(m)
    m.wm = StubNet(target, flow_loss)
    m.device = "cpu"
    m._use_memory = m._skel_cond = m._state_lead = m._states_only = False
    m._n_history, m._diff_forcing, m._flow_loss = N_HIST, diff_forcing, flow_loss
    m._img_keys, m._inference_steps = [KEY], STEPS
    m._pyramid_stagger_width, m._pyramid_schedule_type, m._pyramid_schedule_kwargs = 1, "linear", {}
    m._pyramid_schedule_cache = {}
    return m.eval()


def run(m, image_constraints):
    torch.manual_seed(1)
    x1 = {KEY: torch.randn(B, N_HIST + H, N, D), "states": torch.randn(B, N_HIST + H, 4)}
    return m.generate_latent_rollouts_cached(x1, torch.zeros(B, N_HIST + H, 2), image_constraints=image_constraints)


CASES = [(df, fl) for df in (True, False) for fl in ("x-pred", "v-pred")]


@pytest.fixture
def target():
    g = torch.Generator().manual_seed(0)
    return {KEY: torch.randn(B, N_HIST + H, N, D, generator=g), "states": torch.randn(B, N_HIST + H, 4, generator=g)}


@pytest.mark.parametrize("diff_forcing,flow_loss", CASES)
def test_held_tokens_land_on_value(diff_forcing, flow_loss, target):
    m = make(diff_forcing, flow_loss, target)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, [1, 4]] = True
    value = torch.full((B, N, D), 7.0)
    out = run(m, [ImageHold(mask, value)])[KEY][:, N_HIST:]
    assert torch.allclose(out[:, :, mask[0]], value[:, None, mask[0]].expand(B, H, 2, D), atol=1e-4)
    assert torch.allclose(out[:, :, ~mask[0]], target[KEY][:, N_HIST:, ~mask[0]], atol=1e-4)


@pytest.mark.parametrize("diff_forcing,flow_loss", CASES)
def test_released_hold_returns_to_model(diff_forcing, flow_loss, target):
    m = make(diff_forcing, flow_loss, target)
    out = run(m, [ImageHold(torch.ones(B, N, dtype=torch.bool), torch.full((B, N, D), 7.0), n_steps=1)])[KEY]
    assert torch.allclose(out[:, N_HIST:], target[KEY][:, N_HIST:], atol=1e-4)


def test_per_frame_mask_and_value(target):
    m = make(True, "x-pred", target)
    mask = torch.zeros(B, H, N, dtype=torch.bool)
    mask[:, 2, 3] = True
    value = torch.arange(B * H * N * D, dtype=torch.float32).view(B, H, N, D)
    out = run(m, [ImageHold(mask, value)])[KEY][:, N_HIST:]
    assert torch.allclose(out[:, 2, 3], value[:, 2, 3], atol=1e-4)
    assert torch.allclose(out[:, 1, 3], target[KEY][:, N_HIST + 1, 3], atol=1e-4)


@pytest.mark.parametrize("diff_forcing,flow_loss", CASES)
def test_none_never_touches_images(diff_forcing, flow_loss, target, monkeypatch):
    m = make(diff_forcing, flow_loss, target)
    ref = run(m, None)
    monkeypatch.setattr(m, "_constrain_images", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    for cons in (None, []):
        out = run(m, cons)
        assert all(torch.equal(out[k], ref[k]) for k in ref)
