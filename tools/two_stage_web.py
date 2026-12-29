#!/usr/bin/env python3
"""D1: the browser keyboard demo of ``weaver.interactive_web``, on the two-stage model.

Stage 1 under A1 (--idle-hold) and A2 (--cube-rule, --grip-rule, --push-rule), stage 2 with the B3-b background lock, no VLM,
8 denoising steps (B3-a). One thread makes chunks with the keys held at that moment; another plays
them at --fps. The stream keeps moving while a chunk takes less than its play time (bootstrap / fps).
With --redo-on-keys (on) a finished chunk waits until the player needs it and is remade, the rollout rewound one
chunk, if a key is pressed or released meanwhile; the server prints each key -> screen time.

    .venv/bin/python tools/two_stage_web.py --checkpoint runs/weaver_cube_s1p --checkpoint-name checkpoint40000.pt \
        --s2 runs/weaver_cube_s1p_s2map_fine/logs/chkpts_hri --s2-name checkpoint20000.pt

Then open http://<host>:8420; from JS2: ``ssh -L 8420:localhost:8420 <instance>``, then localhost:8420.
``--bench N --out x.mp4`` makes N chunks of --script without a server and writes the time per chunk to x.json.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.interactive import AGENTS, CONTROLS             # noqa: E402
from weaver.interactive_web import Demo, make_handler      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import write_video                          # noqa: E402
from two_stage_keyboard import Rollout, build_parser, check_args, cube_from_tips, parse_script  # noqa: E402


# --swap-keys: the hand is on the left of the picture, so it gets the left-hand keys and the robot the arrows.
SWAP = dict(zip(["w", "s", "a", "d", "q", "e", "1", "2", "z", "x"],
                ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "[", "]", ",", "."]))
SWAP |= {v: k for k, v in SWAP.items()}
# The states are 2-D points on the table: no height, and no turn key in this demo.
KEYS = {k for k, (_, kind, v) in CONTROLS.items() if kind == "open" or (kind == "move" and not v[2])}
TABLE = """<table>
<tr><th></th><th>up</th><th>down</th><th>left</th><th>right</th><th>open / close</th></tr>
<tr><td class=k>%s</td><td>W</td><td>S</td><td>A</td><td>D</td><td>1 / 2</td></tr>
<tr><td class=k>%s</td><td>&uarr;</td><td>&darr;</td><td>&larr;</td><td>&rarr;</td><td>[ / ]</td></tr>
</table>"""


class S2Demo(Demo):
    """``Demo``'s browser side (held keys, commands, JPEG stream, recording) over a two-stage ``Rollout``."""

    def __init__(self, r: Rollout, fps: float, scale: int, record_dir: Path, gain: float = 1.0,
                 redo: bool = False, swap: bool = False, native: bool = False):
        self.r, self.cfg, self.img_keys, self.cam, self.traj_id = r, r.cfg, [r.key], 0, r.traj_id
        self.fps, self.scale, self.record_dir = fps, scale, record_dir
        self.lock, self.held, self.jpeg, self.frame_event = threading.Lock(), set(), None, threading.Event()
        self.status, self.hud, self.recording, self.is_recording, self._reseed = "starting", "", [], False, False
        self.frames: queue.Queue = queue.Queue(maxsize=r.cfg.eval_bootstrap)   # at most 1 chunk ahead
        self.pressed: set[str] = set()      # keys down at any time since the last chunk began
        self.gain = gain
        self.redo, self.redos = redo, 0     # --redo-on-keys: remake a finished chunk not yet queued when keys change
        self.key_t: float | None = None     # first change of the held keys since the last chunk that showed one
        self.lat: list[float] = []          # key -> screen, s
        self.native = native
        if native:
            self.page = self.page.replace("image-rendering:pixelated;", "")
        self.swap = SWAP if swap else {}    # browser key <-> CONTROLS key
        a, b = self.page.index("<table>"), self.page.index("</table>") + len("</table>")
        self.page = self.page[:a] + TABLE % (("hand", "robot") if swap else ("robot", "hand")) + self.page[b:]

    def set_keys(self, keys):
        keys = [k for k in (self.swap.get(k, k) for k in keys) if k in KEYS]
        with self.lock:
            if set(keys) != self.held and self.key_t is None:
                self.key_t = time.time()
            self.held = set(keys)
            self.pressed |= self.held       # a tap shorter than a chunk still counts

    def _sample(self, last: list[str]) -> tuple[list[str], set[str]]:
        """-> keys for the next chunk, keys held now; resets the taps. With --redo-on-keys a key held for
        ``last`` and released since no longer counts, so a release stops the motion at the next chunk."""
        with self.lock:
            keys = self.held | (self.pressed - set(last)) if self.redo else self.pressed | self.held
            held, self.pressed = set(self.held), set(self.held)
            return sorted(keys), held

    def _changed(self, held: set[str]) -> bool:
        """A key pressed or released since the keys ``held`` were read."""
        with self.lock:
            return self.held != held or bool(self.pressed - held)

    def generate(self):
        try:
            self._generate()
        except Exception as e:              # a dead thread leaves the last frame up; say why
            self.status = f"stopped: {e!r}"
            raise

    def _generate(self):
        c, i, last = self.r.begin(), 0, []
        while True:
            if self._reseed:
                c, self._reseed, self.status = self.r.begin(), False, "re-seeded"
            keys, held = self._sample(last)
            snap = dict(vars(c))            # chunk() rebinds what it changes
            t0 = time.time()
            _, new_s, fr = self.r.chunk(c, keys, self.gain)
            gen = time.time() - t0
            if self.redo:
                # Hold the chunk while the player still has the previous one, and remake it if the keys change:
                # the rollout goes back one chunk, so the next one is conditioned on shown frames only. A chunk
                # that finds the queue empty is queued at once, so a redo stalls the stream by one chunk at most.
                dropped = False
                while not self.frames.empty():
                    if self._reseed or self._changed(held):
                        dropped = True
                        break
                    time.sleep(0.02)
                if dropped:
                    if not self._reseed:
                        c.roll.rewind()
                        vars(c).update(snap)
                        self.redos += 1
                        with self.lock:             # the dropped chunk's taps go into the remake
                            self.pressed |= set(keys) - held
                    continue
            st = new_s[0, -1].cpu().numpy() * self.r.s_std + self.r.s_mean
            self.hud = "\n".join(f"{a:5s} opening {self.r.layout.opening(st, a) * 100:5.1f} cm" for a in AGENTS)
            if self.r.layout.has_cube:
                for a, sl in AGENTS.items():
                    al, side = cube_from_tips(self.r.layout.pose_from_model(st)[sl].reshape(3, 3), st[self.r.layout.cube])
                    self.hud += f"\ncube from the {a} tips: {al * 100:+.1f} cm ahead, {side * 100:+.1f} cm aside"
            lat = f"   key->screen {self.lat[-1]:.1f} s" if self.lat else ""
            self.status = (f"chunk {i}   {gen:.2f} s   keys {'+'.join(self.swap.get(k, k) for k in keys) or '-'}"
                           + (f"   redo {self.redos}" if self.redo else "") + lat)
            stamp = None
            with self.lock:
                if keys != last:
                    stamp, self.key_t = self.key_t, None
            for j, f in enumerate(fr):
                self.frames.put((f, stamp if j == 0 else None))
            last, i = keys, i + 1

    def run(self):
        period = 1.0 / self.fps
        while True:
            f, stamp = self.frames.get()
            t0 = time.time()
            self._publish(f)
            if stamp is not None:
                self.lat.append(t0 - stamp)
                print(f"key->screen {self.lat[-1]:.2f} s  (mean {np.mean(self.lat):.2f}, n {len(self.lat)}, "
                      f"redo {self.redos})", flush=True)
            time.sleep(max(0.0, period - (time.time() - t0)))


def bench(r: Rollout, args) -> None:
    """--bench chunks of --script (cycled), timed one by one; frames to --out, times to --out .json."""
    keys = [k for n, k in parse_script(args.script) for _ in range(n)]
    c, frames, times = r.begin(), [], []
    if args.profile:
        r.prof = {}
    for i in range(args.bench):
        if r.dev == "cuda":
            torch.cuda.synchronize()
        if i == 1 and r.prof is not None:
            r.prof = {}                     # leave out the first chunk's warm-up
        t0 = time.time()
        _, _, fr = r.chunk(c, keys[i % len(keys)], args.gain)
        times.append(time.time() - t0)
        frames.append(fr)
        print(f"chunk {i:3d}  {'+'.join(keys[i % len(keys)]) or '-':>14}  {times[-1]:.2f} s", flush=True)
    play = r.cfg.eval_bootstrap / args.fps
    warm = times[1:] or times
    res = {"chunks": len(times), "val_steps": args.val_steps, "play_s": play, "first_s": times[0],
           "mean_s": float(np.mean(warm)), "max_s": float(np.max(warm)), "realtime": float(np.mean(warm)) <= play,
           "gain": args.gain}
    if r.prof is not None:
        res["per_chunk_s"] = {k: round(v / max(len(times) - 1, 1), 4) for k, v in r.prof.items()}
    print(json.dumps(res))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res | {"times": times}, open(args.out.with_suffix(".json"), "w"), indent=1)
    vid = (torch.cat(frames).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    write_video(args.out, list(vid), fps=args.fps, scale=2)


def main() -> None:
    ap = build_parser(__doc__)
    ap.set_defaults(idle_hold=True, cube_rule=True, grip_rule=True, push_rule=True, bg_lock=True, idle_image_hold=True, idle_hold_whole=True, keep_shape=True, track=True, data_shape=True, jaw_slide=True, cube_sync=True, leave_rule=True, cube_still=2, val_steps=6,
                    traj_index=6)    # val clip 0 starts with the hand gripping the gripper, where it does not open
    next(a for a in ap._actions if a.dest == "out").required = False     # only --bench writes a video
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve beyond this machine")
    ap.add_argument("--record-dir", type=Path, default=Path("data/interactive"))
    ap.add_argument("--bench", type=int, default=0, help="time this many chunks of --script, no server")
    ap.add_argument("--profile", action="store_true", help="with --bench: time each part of a chunk (syncs the GPU)")
    ap.add_argument("--gain", type=float, default=1.0, help="each held key moves this many times its usual step")
    ap.add_argument("--redo-on-keys", action=argparse.BooleanOptionalAction, default=True,
                    help="remake a finished chunk the player has not reached when the held keys change (the "
                         "rollout rewinds one chunk); the server prints key->screen times")
    ap.add_argument("--swap-keys", action=argparse.BooleanOptionalAction, default=True,
                    help="browser keys: WASD, 1/2 drive the hand and the arrows, [/] the robot (--script keeps the "
                         "CONTROLS keys); --no-swap-keys for the other way round")
    ap.add_argument("--native-stream", action=argparse.BooleanOptionalAction, default=True,
                    help="stream 320x192 frames and let the browser enlarge them: about 55 KB/s against 254, which a "
                         "slow link cannot carry (frames then queue in the SSH tunnel and every key looks late)")
    ap.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True,
                    help="commit all 8 frames of a chunk and denoise them in lockstep (eval_bootstrap=8, "
                         "inference.pyramid_stagger_width=0 in both stages): 1.2 s per chunk at 6 steps on an A100 "
                         "against 2.5 s, same error vs recorded")
    args = ap.parse_args()
    if args.fast:    # first, so --overrides given on the command line still win
        args.overrides = ["eval_bootstrap=8", "inference.pyramid_stagger_width=0", *args.overrides]
        args.s2_overrides = ["inference.pyramid_stagger_width=0", *args.s2_overrides]
    check_args(args)
    if args.s2 is None:
        raise SystemExit("two_stage_web needs --s2")
    if args.bench and args.out is None:
        raise SystemExit("--bench needs --out")
    r = Rollout(args)
    if args.bench:
        return bench(r, args)

    demo = S2Demo(r, args.fps, int(args.scale), args.record_dir, args.gain, args.redo_on_keys,
                  args.swap_keys, args.native_stream)
    threading.Thread(target=demo.generate, daemon=True).start()
    threading.Thread(target=demo.run, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(demo))
    print(f"\n  open  http://{args.host}:{args.port}\n  keys: {' '.join(sorted(KEYS))}\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
