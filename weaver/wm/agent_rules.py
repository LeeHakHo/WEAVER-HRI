"""Fast per-chunk rules that turn the keys held for a chunk into state constraints.

These run before a chunk is generated, so they see only the keys and the
current state, never the future one. All constraints act in the model's
normalised state space (see ``weaver.wm.constraints``).
"""
from __future__ import annotations

import numpy as np

from .constraints import HoldDims, Relation

FREE_DIST = 0.05       # m, nothing this close to the cube: it stays where it is
GRASP_OPEN = 0.06      # m, an opening below this around the cube holds it (relation_eval's event labels)
GRIP_MIN = 0.03       # m, a gripper closed further than the cube is wide (recorded grasps: never under 3.5 cm) is empty
IN_GRIP = 0.01         # m, cube within this of the origin-contact triangle is between the contacts


def input_gating(cmd: dict, layout) -> list[HoldDims]:
    """Holds for one chunk from ``weaver.interactive.accumulate(keys)``: an agent without a key stays put.

    No move or turn key: the agent's points are held, or only its origin while an
    open key is down, so the contacts can still open about it. No open key: its
    opening is held. Each held dim keeps its value in the last history frame.
    """
    holds = []
    for i, (agent, sl) in enumerate(layout.agents.items()):
        c = cmd[agent]
        if not (np.any(c["move"]) or c["turn"]):
            holds.append(HoldDims(slice(sl.start, sl.start + layout.d) if c["open"] else sl))
        if not c["open"]:
            holds.append(HoldDims([layout.open.start + i]))
    return holds


def tri_dist(p, o, a, b):
    """(N, 2) points p -> distance to the triangles (o, a, b), 0 inside."""
    def seg(p, a, b):
        ab = b - a
        t = np.clip(np.sum((p - a) * ab, 1) / np.maximum(np.sum(ab * ab, 1), 1e-12), 0, 1)
        return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    s1, s2, s3 = cross(a - o, p - o), cross(b - a, p - a), cross(o - b, p - b)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return np.where(inside, 0.0, np.minimum.reduce([seg(p, o, a), seg(p, a, b), seg(p, b, o)]))


def cube_rule(last_state_m: np.ndarray, commanded_m: np.ndarray, layout, mean, std,
              horizon: int) -> list[Relation]:
    """Cube relation for the next chunk, from the last state and the chunk's commanded agent points.

    ``last_state_m`` (S,) and ``commanded_m`` (F, 6d) are in metres, in the model's
    point layout; ``mean`` / ``std`` are the state norm stats. The future states are
    not known yet, so contact is predicted from where the agents are told to go:

        no agent point within FREE_DIST of the cube, now or commanded  -> released
        anything else (a grasp, a push, an approach)                   -> no constraint

    There is no geometric grasp test. A pushing hand's contacts sit around the cube
    with a small opening, just as a grasp's do, and a test that fires partway through
    a grasp locks in the generated cube-grip offset with its error. On recorded events
    such a test raised the cube error after contact. Telling a grasp
    from a push is left to the frame verifier (C1).
    """
    if not layout.has_cube:
        return []
    d, cube = layout.d, last_state_m[layout.cube][:2]
    pts = lambda x, a: x[..., layout.agents[a]].reshape(*x.shape[:-1], 3, d)[..., :2]   # noqa: E731
    near = min(np.linalg.norm(np.concatenate([pts(last_state_m, a)[None], pts(commanded_m, a)]) - cube, axis=-1).min()
               for a in layout.agents)
    if near > FREE_DIST:
        return [Relation("released", None, range(horizon), mean, std, d=d)]
    return []


def grip_rule(last_state_m: np.ndarray, commanded_m: np.ndarray, layout, mean, std,
              horizon: int, min_open: float = 0.0) -> list[Relation]:
    """Robot grasp for the next chunk, from the command: the cube inside the gripper's origin-contact
    triangle in the last state, and the chunk's commanded robot opening below GRASP_OPEN on average.
    ``min_open`` [m]: a gripper already closed further than this holds nothing (it shut before it reached
    the cube). Pass GRIP_MIN only where closing stops at the cube's width (``jaw_slide``).

    ``commanded_m`` (F, A) holds the chunk's actions in metres, robot opening at ``layout.n_pose``.
    Unlike the geometric test dropped from ``cube_rule``, a pushing hand never fires it (robot only),
    and the grasp ends when the gripper is told to open, not when the generated gripper opens.
    On recorded data it fires on 95 % of val robot-event frames (84 % train), and when it fires and
    the gripper moves, the cube stays behind in 1 % of frames.
    """
    if not layout.has_cube:
        return []
    d, cube = layout.d, last_state_m[layout.cube][None, :2]
    p = last_state_m[layout.agents["robot"]].reshape(3, d)[None, :, :2]
    if tri_dist(cube, p[:, 0], p[:, 1], p[:, 2])[0] < IN_GRIP and \
            commanded_m[:, layout.n_pose].mean() < GRASP_OPEN and \
            np.linalg.norm(p[0, 1] - p[0, 2]) >= min_open:
        return [Relation("grasped", "robot", range(horizon), mean, std, d=d)]
    return []


OPEN_FREE = 0.055      # m, an agent at least this open does not hold the cube
STILL = 0.01           # m, commanded motion (or closing) over the chunk below this moves nothing


def leave_rule(last_state_m: np.ndarray, commanded_m: np.ndarray, layout, mean, std, horizon: int) -> list[Relation]:
    """Cube stays for the next chunk though an agent is within FREE_DIST: every such agent is told to keep
    still (or only to open), or backs away along its reach with nothing held (opening over OPEN_FREE, or a
    gripper shut below GRIP_MIN).

    ``commanded_m`` (F, A) holds the chunk's actions in metres, openings from ``layout.n_pose``. Recorded: with an
    open agent backing off by over 1.5 cm in 8 frames and the other agent away, the cube moves 0.5 cm in the median
    and 1.9 (robot, n 180) / 1.4 cm (hand, n 264) at the 90th percentile, about the label noise; coming on or going
    sideways it moves up to 6 cm, so those stay free. Run it after ``grip_rule`` and before ``push_rule``.
    """
    if not layout.has_cube:
        return []
    d, cube, near = layout.d, last_state_m[layout.cube][:2], False
    for i, (a, sl) in enumerate(layout.agents.items()):
        seq = np.concatenate([last_state_m[None, sl], commanded_m[:, sl]]).reshape(-1, 3, d)[..., :2]    # 0 = now
        if np.linalg.norm(seq - cube, axis=-1).min() > FREE_DIST:
            continue
        near = True
        op0, op = np.linalg.norm(seq[0, 1] - seq[0, 2]), commanded_m[:, layout.n_pose + i]
        move = seq[-1].mean(0) - seq[0].mean(0)
        if np.linalg.norm(move) < STILL and op0 - op.min() < STILL:
            continue
        r = seq[0, 1:].mean(0) - seq[0, 0]
        back = -move @ r / max(np.linalg.norm(r), 1e-9)
        empty = min(op0, op.min()) > OPEN_FREE or (a == "robot" and max(op0, op.max()) < GRIP_MIN)
        if not (empty and back > STILL and back >= np.linalg.norm(move) * 0.7):
            return []
    return [Relation("released", None, range(horizon), mean, std, d=d)] if near else []


PUSH_DIST = 0.03       # m, a hand point this close to the cube touches it
MIN_PUSH = 0.005       # m, the hand must move at least this far over the chunk to push
HAND_MOVE = 0.01       # m, push_rule: commanded hand motion over the chunk; below it the cube mostly stays


def push_rule(last_state_m: np.ndarray, commanded_m: np.ndarray, layout, mean, std,
              horizon: int) -> list[Relation]:
    """Hand moves the cube for the next chunk, from the command: the hand is told to move HAND_MOVE or
    more, and a hand point is within PUSH_DIST of the cube now or at a commanded frame.

    ``commanded_m`` (F, A) holds the chunk's actions in metres (hand points at ``layout.agents["hand"]``).
    From the first frame the hand touches, the cube keeps its offset to the hand's centre (``pushed`` with no
    direction), so the approach does not move it. The motion need not point at the cube: in half the recorded
    hand events the hand drags the cube behind it at a steady 2-3 cm. Deciding before generation means no
    late firing and no redraw, unlike ``contact_rule``'s push. Moving the cube only along the hand's chunk
    direction instead leaves the same chunk-end error but drifts when the hand turns: chained over 24 frames
    after the 4 val pushes, 2.15 cm at the end against 0.96 cm following the whole hand motion.

    On the recorded train + val data (each chunk decided from the recorded last state and command, after
    ``cube_rule`` and ``grip_rule``) it fires on 21 % of chunks with the hand and cube tracked, and the cube
    stays within 1 cm in 21 % of those. The chunk-end cube error is 1.4 cm with it against 2.5 cm holding
    the cube. Chained over the 12 recorded hand events it leaves 0.67 cm (train) / 0.34 cm (val) during
    contact, against 0.60 / 0.36 for the recorded direction and 2.9 / 2.2 for a still cube.
    """
    if not layout.has_cube:
        return []
    d, cube, sl = layout.d, last_state_m[layout.cube][:2], layout.agents["hand"]
    seq = np.concatenate([last_state_m[None, sl], commanded_m[:, sl]]).reshape(-1, 3, d)[..., :2]  # 0 = now
    centre = seq.mean(1)
    move = centre[-1] - centre[0]
    if np.linalg.norm(move) < HAND_MOVE:
        return []
    hit = np.nonzero(np.linalg.norm(seq - cube, axis=-1).min(1) < PUSH_DIST)[0]
    if not len(hit):
        return []
    f0 = max(hit[0] - 1, 0)                         # seq frame k = chunk frame k - 1
    return [Relation("pushed", "hand", range(f0, horizon), mean, std, d=d)]

def contact_rule(last_state_m: np.ndarray, chunk_m: np.ndarray, layout, mean, std, horizon: int,
                 held: str | None = None) -> list[Relation]:
    """Cube relation read from a chunk already generated without one; the caller rewinds and redraws it.

    ``last_state_m`` (S,) is the frame before the chunk and ``chunk_m`` (F, S) its generated states, in
    metres. Unlike ``cube_rule`` this sees the contact in the chunk itself, so it can start the relation
    at the frame where the contact starts. On the recorded events 43 of 50 robot contacts are grasps and
    11 of 12 hand contacts are pushes, so the agent decides the kind:

        robot: the cube inside its origin-contact triangle with its opening below GRASP_OPEN
               -> grasped by the robot, from that frame on
        hand:  a hand point within PUSH_DIST of the cube while the hand moves MIN_PUSH or more
               towards it -> pushed by the hand along that motion (rounded to 45 deg), from that frame on

    ``held``: the agent that grasped in the last chunk. While its opening stays below GRASP_OPEN the
    grasp goes on from the first frame, whether or not the redrawn cube is still inside.
    """
    if not layout.has_cube:
        return []
    d = layout.d
    seq = np.concatenate([last_state_m[None], chunk_m])                  # frame 0 = last history frame
    cube = seq[:, layout.cube][:, :2]
    pts = lambda a: seq[:, layout.agents[a]].reshape(len(seq), 3, d)[..., :2]   # noqa: E731
    opening = lambda a: seq[:, layout.open.start + list(layout.agents).index(a)]   # noqa: E731

    if held == "robot" and opening("robot")[0] < GRASP_OPEN:
        return [Relation("grasped", "robot", range(horizon), mean, std, d=d)]
    p = pts("robot")
    inside = (tri_dist(cube, p[:, 0], p[:, 1], p[:, 2]) < IN_GRIP) & (opening("robot") < GRASP_OPEN)
    hit = np.nonzero(inside[1:])[0]
    if len(hit):
        return [Relation("grasped", "robot", range(hit[0], horizon), mean, std, d=d)]

    p = pts("hand")
    move = p[-1].mean(0) - p[0].mean(0)
    if np.linalg.norm(move) >= MIN_PUSH and move @ (cube[0] - p[0].mean(0)) > 0:
        touch = np.nonzero(np.linalg.norm(p[1:] - cube[1:, None], axis=-1).min(1) < PUSH_DIST)[0]
        if len(touch):
            ang = np.round(np.arctan2(move[1], move[0]) / (np.pi / 4)) * (np.pi / 4)
            return [Relation("pushed", "hand", range(touch[0], horizon), mean, std,
                             direction=[np.cos(ang), np.sin(ang)], d=d)]
    return []
