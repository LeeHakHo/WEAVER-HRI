import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from two_stage_web import CONTROLS, S2Demo, SWAP  # noqa: E402

B = 4


class StubRollout:
    """``chunk`` sleeps, advances ``c.target`` by 1 and returns frames tagged (serial, keys, target before, j)."""

    def __init__(self, gen_s=0.03):
        self.cfg, self.key, self.traj_id, self.gen_s = SimpleNamespace(eval_bootstrap=B), "img", 0, gen_s
        self.s_std, self.s_mean = np.ones(2), np.zeros(2)
        self.layout = SimpleNamespace(opening=lambda st, a: 0.0, has_cube=False)
        self.serial, self.dropped = 0, []

    def begin(self):
        r = self

        class Roll:
            def rewind(self):
                r.dropped.append(r.serial - 1)

        return SimpleNamespace(roll=Roll(), target=np.zeros(1))

    def chunk(self, c, keys, gain):
        time.sleep(self.gen_s)
        t0, s = float(c.target[0]), self.serial
        c.target = c.target + 1
        self.serial += 1
        return None, torch.zeros(1, B, 2), [(s, "+".join(keys), t0, j) for j in range(B)]


def start(fps, redo=True, gen_s=0.03):
    r = StubRollout(gen_s)
    d = S2Demo(r, fps, 1, Path("."), redo=redo)
    shown = []
    d._publish = shown.append
    for f in (d.generate, d.run):
        threading.Thread(target=f, daemon=True).start()
    return r, d, shown


def chunks(shown):
    """Shown frames -> per chunk (serial, keys, target before), checking each chunk shows its frames in order."""
    out = []
    for k in range(0, len(shown) - len(shown) % B, B):
        c = shown[k:k + B]
        assert [f[3] for f in c] == list(range(B)) and len({f[0] for f in c}) == 1
        out.append(c[0][:3])
    return out


def test_no_key_change_no_redo():
    r, d, shown = start(fps=200)
    time.sleep(0.4)
    cs = chunks(list(shown))
    assert len(cs) >= 3 and r.dropped == [] and [s for s, _, _ in cs] == list(range(len(cs)))


def test_key_change_remakes_the_pending_chunk_from_the_shown_frames():
    r, d, shown = start(fps=20)          # 200 ms to play a chunk, 30 ms to make one: the next chunk waits
    time.sleep(0.3)
    d.set_keys(["w"])
    time.sleep(0.7)
    cs = chunks(list(shown))
    assert r.dropped, "the waiting chunk was not remade"
    assert not set(r.dropped) & {s for s, _, _ in cs}, "a chunk was dropped after it was shown"
    assert [t for _, _, t in cs] == list(range(len(cs))), "the commanded pose was not restored"
    assert "w" in {k for _, k, _ in cs} and d.lat and d.lat[0] < 0.3


def test_tap_survives_the_remake():
    r, d, shown = start(fps=20)
    time.sleep(0.3)
    d.set_keys(["["])
    d.set_keys([])
    time.sleep(0.7)
    assert "[" in {k for _, k, _ in chunks(list(shown))}


def test_off_keeps_the_old_queueing():
    r, d, shown = start(fps=20, redo=False)
    time.sleep(0.3)
    d.set_keys(["w"])
    time.sleep(0.7)
    cs = chunks(list(shown))
    assert r.dropped == [] and "w" in {k for _, k, _ in cs}


def test_swap_keys_gives_the_hand_the_left_keys():
    assert set(SWAP) == set(CONTROLS)
    for a, b in SWAP.items():            # the same motion, the other agent
        (ag, kind, v), (ag2, kind2, v2) = CONTROLS[a], CONTROLS[b]
        assert ag != ag2 and kind == kind2 and np.array_equal(v, v2), (a, b)
    d = S2Demo(StubRollout(), 5, 1, Path("."), swap=True)
    d.set_keys(["w", "[", "q", "PageUp", "z", ","])       # height and turn keys do nothing
    assert d.held == {"ArrowUp", "1"}
    assert "hand</td><td>W" in d.page and "robot</td><td>&uarr;" in d.page
    assert "robot</td><td>W" in S2Demo(StubRollout(), 5, 1, Path(".")).page


def test_native_stream_sends_small_frames():
    f, size = torch.rand(3, 192, 320), {}
    for native in (False, True):
        d = S2Demo(StubRollout(), 5, 2, Path("."), native=native)
        d._publish(f)
        size[native] = cv2.imdecode(np.frombuffer(d.jpeg, np.uint8), 1).shape[:2]
        assert ("pixelated" in d.page) != native
    assert size == {False: (384, 640), True: (192, 320)}
