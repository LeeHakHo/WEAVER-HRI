"""C1 tools/agent_rollout.py: the verify -> rewind -> regenerate -> verify-again flow, on the stub
model of test_streaming with a scripted verifier, and the state rules.

    .venv/bin/python -m pytest tests/test_agent_rollout.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_rollout import RuleCheck, agent_chunk  # noqa: E402
from test_streaming import IMG_KEY, N_ACTIONS, N_DIM, N_TOKENS, StubModel  # noqa: E402
from weaver.hri_layout import Layout  # noqa: E402
from weaver.wm.constraints import Relation  # noqa: E402
from weaver.wm.streaming import StreamingRollout  # noqa: E402

L = Layout(2, cube=True)
FIX = Relation("released", None, range(8), torch.zeros(16), torch.ones(16))


def seeded_roll():
    roll = StreamingRollout(StubModel(), horizon=8, bootstrap=5)
    T0 = 16
    roll.seed({f"{IMG_KEY}_features": torch.zeros(1, T0, N_TOKENS, N_DIM), "states": torch.zeros(1, T0, 3)},
              torch.zeros(1, T0, N_ACTIONS))
    return roll


def run(verdicts, n_retry=2):
    """agent_chunk on a real StreamingRollout; ``verdicts`` = what the verifier says on each try."""
    roll, calls = seeded_roll(), []
    head0 = roll.head
    act = torch.full((1, 5, N_ACTIONS), 7.0)

    def step(cons, redo):
        calls.append(("step", len(cons), redo))
        if redo:
            roll.rewind()
        roll.step(act, state_constraints=cons or None)

    def render(restore):
        calls.append(("render", sorted(restore)))
        return roll.head

    said = iter(verdicts)
    out, tries = agent_chunk(step, render, lambda o: next(said), [], n_retry)
    return roll, head0, out, tries, calls


def test_clean_chunk_is_kept_after_one_try():
    roll, head0, out, tries, calls = run([([], set())])
    assert len(tries) == 1 and calls == [("step", 0, False), ("render", [])]
    assert roll.head == head0 + 5


def test_cube_fix_rewinds_regenerates_and_checks_again():
    roll, head0, out, tries, calls = run([([FIX], set()), ([], set())])
    assert calls == [("step", 0, False), ("render", []), ("step", 1, True), ("render", [])]
    assert len(tries) == 2 and tries[0]["fixes"] == ["released none f0-7"] and tries[1]["fixes"] == []
    assert roll.head == head0 + 5 == out                       # rewound, not stacked on top
    assert len(roll.model.calls) == 2                           # the chunk was generated twice


def test_smear_redraws_stage_2_only():
    roll, head0, out, tries, calls = run([([], {"hand"}), ([], set())])
    assert calls == [("step", 0, False), ("render", []), ("render", ["hand"])]
    assert tries[1]["restored"] == ["hand"]


def test_retries_stop_at_n_retry():
    bad = ([FIX], {"cube"})
    roll, head0, out, tries, calls = run([bad] * 10, n_retry=2)
    assert len(tries) == 3 and sum(c[0] == "step" for c in calls) == 3
    assert calls[-1] == ("render", ["cube"]) and roll.head == head0 + 5


def states(cube, agent_x=0.5, n=5):
    s = np.zeros((n, 16))
    s[:, 0:12:2] = agent_x                     # every agent point at x = agent_x, y = 0
    s[:, 12:14] = cube
    return s


def test_rule_flags_a_cube_sliding_with_no_agent_near(monkeypatch):
    import agent_rollout
    monkeypatch.setattr(agent_rollout, "state_consistency", lambda f, s, pj: {e: 1.0 for e in agent_rollout.ENTITIES})
    rc = RuleCheck(L, torch.zeros(16), torch.ones(16), 8)
    last = states([0.0, 0.0])[0]
    slide = states([[0.0, 0.01 * k] for k in range(5)])          # 4 cm, agents 50 cm away
    fixes, smeared = rc(last, slide, [None] * 5)
    assert [f.kind for f in fixes] == ["released"] and smeared == set()
    assert rc(last, states([0.0, 0.0]), [None] * 5)[0] == []      # still cube
    near = states([[0.0, 0.01 * k] for k in range(5)], agent_x=0.03)
    assert rc(last, near, [None] * 5)[0] == []                    # pushed: an agent is within FREE_DIST


def test_rule_flags_a_smear_against_the_last_committed_chunk(monkeypatch):
    import agent_rollout
    score = {"robot": 0.95, "hand": 0.95, "cube": 0.95}
    monkeypatch.setattr(agent_rollout, "state_consistency", lambda f, s, pj: dict(score))
    rc = RuleCheck(L, torch.zeros(16), torch.ones(16), 8)
    s = states([0.0, 0.0])
    assert rc(s[0], s, [None] * 5)[1] == set()                    # first chunk: nothing to compare with
    rc.commit()
    score["hand"] = 0.7
    assert rc(s[0], s, [None] * 5)[1] == {"hand"}
    rc.commit()                                                   # the new level is the reference now
    assert rc(s[0], s, [None] * 5)[1] == set()
