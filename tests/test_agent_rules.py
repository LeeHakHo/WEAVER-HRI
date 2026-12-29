"""weaver/wm/agent_rules.py: which dims each rule holds, checked on random states.

    .venv/bin/python -m pytest tests/test_agent_rules.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.hri_layout import Layout  # noqa: E402
from weaver.interactive import CONTROLS, accumulate  # noqa: E402
from weaver.wm.agent_rules import cube_rule, input_gating  # noqa: E402
from weaver.wm.constraints import apply_constraints  # noqa: E402

L = Layout(2, cube=True)          # robot 0:6, hand 6:12, cube 12:14, openings 14, 15
N_HIST, H = 2, 8


def held_dims(keys: list[str]) -> set[int]:
    """Dims whose future values equal the last history frame after the gating constraints."""
    torch.manual_seed(0)
    hist, pred = torch.randn(1, N_HIST, 16), torch.randn(1, H, 16)
    out = apply_constraints(pred, hist, input_gating(accumulate(keys), L))
    same = (out == hist[:, -1:]).all(dim=1)[0]
    changed = ~(out == pred).all(dim=1)[0]
    assert torch.equal(same, changed), "a constraint touched a dim without holding it"
    return set(torch.nonzero(same).flatten().tolist())


def test_no_keys_holds_both_agents_and_openings():
    assert held_dims([]) == set(range(12)) | {14, 15}         # the cube stays free


def test_robot_move_frees_only_the_robot_points():
    assert held_dims(["w"]) == set(range(6, 12)) | {14, 15}


def test_hand_open_frees_contacts_and_opening_keeps_wrist():
    assert held_dims(["["]) == set(range(6)) | {6, 7} | {14}


def test_robot_turn_frees_robot_points_keeps_its_opening():
    turn = next(k for k, (a, kind, _) in CONTROLS.items() if a == "robot" and kind == "turn")
    assert held_dims([turn]) == set(range(6, 12)) | {14, 15}


def test_both_agents_moving_and_opening_holds_nothing():
    assert held_dims(["w", "2", "ArrowUp", "["]) == set()


# cube_rule: metres, identity norm stats so normalised == metres
MEAN, STD = torch.zeros(16), torch.ones(16)
ROBOT_GRIP = [0.05, 0.0, 0.0, 0.02, 0.0, -0.02]          # origin, contacts 4 cm apart around (0, 0)


def state(robot, hand=(-0.3, 0.0, -0.32, 0.02, -0.32, -0.02), cube=(0.0, 0.0)):
    s = np.zeros(16)
    s[0:6], s[6:12], s[12:14] = robot, hand, cube
    return s


def rule(last, commanded):
    return cube_rule(last, np.repeat(commanded[None, :12], H, 0), L, MEAN, STD, H)


def test_cube_far_from_everyone_is_released():
    s = state([0.3, 0.0, 0.25, 0.02, 0.25, -0.02])
    rels = rule(s, s)
    assert [r.kind for r in rels] == ["released"]
    hist = torch.from_numpy(np.stack([s, s])).float()[None]
    out = apply_constraints(torch.randn(1, H, 16), hist, rels)
    assert torch.allclose(out[0, :, 12:14], hist[0, -1, 12:14].expand(H, 2))


def test_commanded_approach_leaves_cube_free():
    s = state([0.3, 0.0, 0.25, 0.02, 0.25, -0.02])
    assert rule(s, state([0.06, 0.0, 0.03, 0.02, 0.03, -0.02])) == []


def test_closed_grip_around_cube_is_left_free():
    s = state(ROBOT_GRIP)                       # a grasp and a push look the same here: no constraint
    assert rule(s, s) == []


def test_grip_told_to_open_leaves_cube_free():
    s = state(ROBOT_GRIP)
    assert rule(s, state([0.05, 0.0, 0.0, 0.05, 0.0, -0.05])) == []


def chunk(*states):
    return np.stack(states)


def test_contact_rule_robot_grasp_starts_at_contact():
    from weaver.wm.agent_rules import contact_rule
    far = state([0.3, 0.0, 0.25, 0.02, 0.25, -0.02])
    far[14] = 0.04                                                    # robot opening 4 cm
    grip = state(ROBOT_GRIP)
    grip[14] = 0.04
    rels = contact_rule(far, chunk(far, far, grip, grip, grip), L, MEAN, STD, H)
    assert [(r.kind, r.agent, r.frames[0]) for r in rels] == [("grasped", "robot", 2)]
    assert contact_rule(far, chunk(far, far, far, far, far), L, MEAN, STD, H) == []
    held = contact_rule(far, chunk(far, far, far, far, far), L, MEAN, STD, H, held="robot")
    assert [(r.kind, r.frames[0]) for r in held] == [("grasped", 0)]


def test_contact_rule_hand_push_along_its_motion():
    from weaver.wm.agent_rules import contact_rule
    s = [state([0.3, 0.0, 0.25, 0.02, 0.25, -0.02], hand=(-0.1 + 0.01 * k, 0.0, -0.06 + 0.01 * k, 0.01,
                                                          -0.06 + 0.01 * k, -0.01)) for k in range(6)]
    rels = contact_rule(s[0], chunk(*s[1:]), L, MEAN, STD, H)
    assert [(r.kind, r.agent) for r in rels] == [("pushed", "hand")]
    assert rels[0].frames[0] == 3                                    # fingertips at x = -0.03 at k = 3
    assert np.allclose(rels[0].direction.numpy(), [1, 0], atol=1e-6)
    away = s[::-1]                                                    # moving away from the cube: no push
    assert contact_rule(away[0], chunk(*away[1:]), L, MEAN, STD, H) == []


def test_grip_rule_grasps_on_a_close_command_around_the_cube():
    from weaver.wm.agent_rules import grip_rule
    act = lambda robot, open_r: np.concatenate([robot, [-0.3, 0.0, -0.32, 0.02, -0.32, -0.02], [open_r, 0.08]])  # noqa: E731
    s = state(ROBOT_GRIP)
    close = np.repeat(act(ROBOT_GRIP, 0.0)[None], 5, 0)
    rels = grip_rule(s, close, L, MEAN, STD, H)
    assert [(r.kind, r.agent, r.frames) for r in rels] == [("grasped", "robot", list(range(H)))]
    assert grip_rule(s, np.repeat(act(ROBOT_GRIP, 0.08)[None], 5, 0), L, MEAN, STD, H) == []   # told to open
    away = state([0.3, 0.0, 0.25, 0.02, 0.25, -0.02])                                          # cube not inside
    assert grip_rule(away, close, L, MEAN, STD, H) == []
    shut = np.reshape(ROBOT_GRIP, (3, 2)).astype(float)
    shut[1:] = shut[1:].mean(0)                                                                # shut before it got there
    for r, want in ((ROBOT_GRIP, 1), (shut.reshape(-1), 0)):
        last = state(list(r), cube=tuple((shut[0] + shut[1]) / 2))
        assert len(grip_rule(last, close, L, MEAN, STD, H)) == 1
        assert len(grip_rule(last, close, L, MEAN, STD, H, min_open=0.03)) == want
    hist = torch.from_numpy(np.stack([s, s])).float()[None]
    pred = torch.from_numpy(np.repeat(state(np.add(ROBOT_GRIP, [0.1, 0] * 3), cube=(0.5, 0.5))[None], H, 0)).float()[None]
    out = apply_constraints(pred, hist, rels)
    assert torch.allclose(out[0, :, 12:14], torch.tensor([0.1, 0.0]).expand(H, 2).float(), atol=1e-6)   # carried


def test_push_rule_moves_the_cube_with_the_hand_from_the_touch():
    from weaver.wm.agent_rules import push_rule
    far = [0.3, 0.3, 0.3, 0.32, 0.3, 0.28]
    hand = np.array([-0.08, 0.0, -0.04, 0.01, -0.04, -0.01])               # tips 4.1 cm from the cube
    s = state(far, hand)
    act = lambda h: np.concatenate([far, h, [0.08, 0.08]])                  # noqa: E731
    step = lambda k, dx: act(hand + [dx * k, 0] * 3)                        # noqa: E731
    rels = push_rule(s, np.stack([step(k, 0.01) for k in range(1, 6)]), L, MEAN, STD, H)
    assert [(r.kind, r.agent, r.frames) for r in rels] == [("pushed", "hand", list(range(1, H)))]   # touches at frame 1
    assert rels[0].direction is None                                        # follows the whole hand motion
    pulled = push_rule(s, np.stack([step(k, -0.01) for k in range(1, 6)]), L, MEAN, STD, H)
    assert pulled == []                                                     # moves away, never touches
    s_touch = state(far, hand + [0.02, 0] * 3)
    drag = push_rule(s_touch, np.stack([act(hand + [0.02 - 0.01 * k, 0] * 3) for k in range(1, 6)]), L, MEAN, STD, H)
    assert [r.frames[0] for r in drag] == [0]                                                         # drags it back
    assert push_rule(s, np.stack([step(k, 0.001) for k in range(1, 6)]), L, MEAN, STD, H) == []      # hand barely moves
    hist = torch.from_numpy(np.stack([s, s])).float()[None]
    pred = torch.from_numpy(np.stack([state(far, hand + [0.01 * (f + 1), 0.005 * (f + 1)] * 3) for f in range(H)])).float()[None]
    out = apply_constraints(pred, hist, rels)
    assert torch.allclose(out[0, :, 12], torch.tensor([0.01 * f for f in range(H)]).float(), atol=1e-6)
    assert torch.allclose(out[0, :, 13], torch.tensor([0.005 * f for f in range(H)]).float(), atol=1e-6)   # turns with it


def test_leave_rule_leaves_the_cube_behind_an_open_agent_that_backs_off():
    from weaver.wm.agent_rules import leave_rule
    # gripper 8 cm open around the cube, reach along -x (origin at +5 cm)
    grip = lambda o, dx=0.0, dy=0.0: np.array([0.05 + dx, dy, dx, dy + o / 2, dx, dy - o / 2])      # noqa: E731
    act = lambda p, o: np.concatenate([p, [-0.3, 0.0, -0.32, 0.02, -0.32, -0.02], [o, 0.08]])       # noqa: E731
    go = lambda o0, o1, dx, dy=0.0: leave_rule(state(list(grip(o0))), np.stack(                      # noqa: E731
        [act(grip(o1, dx * k / 5, dy * k / 5), o1) for k in range(1, 6)]), L, MEAN, STD, H)
    assert [r.kind for r in go(0.08, 0.08, 0.024)] == ["released"]      # open, backs off
    assert [r.kind for r in go(0.08, 0.08, 0.0)] == ["released"]        # open, still
    assert [r.kind for r in go(0.043, 0.08, 0.0)] == ["released"]       # opens in place
    assert [r.kind for r in go(0.01, 0.01, 0.024)] == ["released"]      # shut empty, backs off
    assert go(0.08, 0.08, -0.024) == []                                 # comes on
    assert go(0.08, 0.08, 0.0, 0.024) == []                             # sideways: a jaw may push it
    assert go(0.08, 0.043, 0.0) == []                                   # closes on it
    assert go(0.043, 0.043, 0.024) == []                                # holds it
