#!/usr/bin/env python3
"""C1: the agent loop over the two-stage keyboard rollout, offline.

Per chunk:
    plan    A1 input gating + A2 cube rule (``two_stage_keyboard --idle-hold --cube-rule``, on here)
    act     stage 1 under those constraints, then stage 2 (with the B3-b background lock, on here)
    verify  state rules (``RuleCheck``) and, unless --no-vlm, Claude on the frames (``ClaudeVerifier``)
    repair  cube fixes: rewind stage 1 and regenerate under them; smeared entities: redraw stage 2
            from the seed frame's look (B3-d ``restore_hold``); then verify again, at most --n-retry times
    commit  keep the last try's frames; one JSONL line per chunk in --log

Unlike ``relation_eval --modes claude``: the image history is the generated frames (a true rollout),
the renderer is the stage-2 WEAVER, and a repaired chunk is checked again.

    .venv/bin/python tools/agent_rollout.py --checkpoint runs/weaver_cube_s1p --checkpoint-name checkpoint40000.pt \
        --s2 runs/weaver_cube_s1p_s2map_fine/logs/chkpts_hri --s2-name checkpoint20000.pt \
        --script "2:,3:w,2:e,4:" --seed 0 --no-vlm --log results/C1/verdicts.jsonl --out results/C1/agent.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.wm.agent_rules import cube_rule   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import write_video                              # noqa: E402
from quality_metrics import ENTITIES, _projector, colour_mask, entity_masks, occluded, state_consistency  # noqa: E402
from stage2_weaver import restore_hold                          # noqa: E402
from two_stage_keyboard import Rollout, build_parser, check_args, grid, single  # noqa: E402

MOVE_TOL = 0.01     # m, cube motion within a chunk that no agent came near: it slid on its own
SMEAR_DROP = 0.2    # fall of an entity's state_consistency from the last committed chunk that counts as a smear
                    # (0.4% false alarms per entity pair on recorded frames; 0.1 gave 2.1%)
# ponytail: both thresholds are guesses (a 2 cm misplacement costs about 0.1 consistency); set them from C2


def describe(r) -> str:
    return f"{r.kind} {r.agent or 'none'} f{r.frames[0]}-{r.frames[-1]}"


def agent_chunk(step, render, verify, cons: list, n_retry: int):
    """One chunk of the loop. -> (render's output for the kept try, one dict per try).

    ``step(cons, redo)``: stage 1 under ``cons``, rewinding the last chunk first when ``redo``.
    ``render(restore)``: stage 2 for the chunk stage 1 holds, entities in the set ``restore`` redrawn.
    ``verify(out)`` -> (Relation fixes, set of smeared entities); nothing wrong = ([], set()).
    """
    step(cons, False)
    restore: set = set()
    out = render(restore)
    tries = []
    for k in range(n_retry + 1):
        fixes, smeared = verify(out)
        tries.append({"fixes": [describe(f) for f in fixes], "smeared": sorted(smeared),
                      "restored": sorted(restore)})
        if k == n_retry or not (fixes or smeared):
            break
        if fixes:
            cons = list(cons) + list(fixes)
            step(cons, True)
        restore |= set(smeared)
        out = render(restore)
    return out, tries


class RuleCheck:
    """The checks that need no VLM, on a chunk's states (metres) and frames (uint8).

    cube: it moved more than MOVE_TOL while no agent point came within FREE_DIST of it, in the
    last committed state or any new one -> ``released`` over the whole chunk (``cube_rule``'s test
    on the generated points instead of the commanded ones).
    smear: an entity's mean ``state_consistency`` fell more than SMEAR_DROP below the last
    committed chunk's (entity IoU dropping sharply).
    """

    def __init__(self, layout, mean, std, horizon: int, projector=None, smear_drop: float = SMEAR_DROP,
                 skip_occluded: bool = False):
        self.L, self.mean, self.std, self.horizon = layout, mean, std, horizon
        self.pj, self.smear_drop, self.skip_occluded = projector, smear_drop, skip_occluded
        self.prev = self.cur = None

    def _scores(self, frame, state) -> dict:
        sc = state_consistency(frame, state, self.pj)
        if self.skip_occluded:     # an entity the other agent covers can lose its colour without a smear
            for e in occluded(state, self.pj, entity_masks(state, self.pj)):
                sc[e] = np.nan
        return sc

    def __call__(self, last_m: np.ndarray, states_m: np.ndarray, frames) -> tuple[list, set]:
        L, fixes = self.L, []
        if L.has_cube:
            moved = np.linalg.norm(states_m[:, L.cube][:, :2] - last_m[L.cube][:2], axis=1).max()
            if moved > MOVE_TOL:
                fixes = cube_rule(last_m, states_m, L, self.mean, self.std, self.horizon)
        scores = [self._scores(f, s) for f, s in zip(frames, states_m)]
        self.cur = {e: np.nanmean([sc[e] for sc in scores]) if any(np.isfinite(sc[e]) for sc in scores) else np.nan
                    for e in ENTITIES}
        smeared = {e for e in ENTITIES if self.prev is not None and self.prev[e] - self.cur[e] > self.smear_drop}
        return fixes, smeared

    def commit(self) -> None:
        self.prev = self.cur


def to_uint8(frames) -> list[np.ndarray]:
    """(T, 3, H, W) float tensor in [0, 1] -> T RGB uint8 frames."""
    return list((frames.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))


class AgentRollout(Rollout):
    def __init__(self, args):
        super().__init__(args)
        self.pj = _projector()
        self.verifier, self.vlm_calls = None, 0
        if args.vlm:
            from claude_verifier import ClaudeVerifier
            self.verifier = ClaudeVerifier(model=args.vlm_model)
        self.log = open(args.log, "a") if args.log else None
        self.n_run = 0

    def run(self, script, names=None):
        self.restorer, self.n_chunk, self.n_run = None, 0, self.n_run + 1
        self.rules = RuleCheck(self.layout, self.norm.s_mean, self.norm.s_std, self.cfg.horizon, self.pj,
                               self.args.smear_drop, self.args.skip_occluded)
        return super().run(script, names)

    def _first_chunk(self, start, seed_tok):
        from appearance import Restorer
        key = self.key
        ref = to_uint8(self.s2.decode_obs({key: seed_tok[:, None], "states": self.obs["states"][:, -1:]},
                                          chunk_size=16)[key][0].float().cpu())[0]
        self.restorer = Restorer(self.pj, self.obs[f"{key}_features"][0, -1].float().cpu().numpy(), ref, start,
                                 colour=colour_mask)
        self.hist = [ref]
        self.checklist = None
        if self.verifier is not None and self.vlm_calls < self.args.vlm_limit:
            self.vlm_calls += 1
            self.checklist = self.verifier.checklist(ref)

    def _act(self, roll, act, cons, anchor, start, seed_tok, raw):
        a, b, s_mean, s_std = self.args, roll.bootstrap, self.s_mean, self.s_std
        if self.restorer is None:
            self._first_chunk(start, seed_tok)
        last_m = roll.frame_buffer["states"][0, roll._buf([anchor])[0]].float().cpu().numpy() * s_std + s_mean

        def step(c, redo):
            if redo:
                roll.rewind()
            roll.step(act.view(1, b, -1), state_constraints=c or None)

        def render(restore):
            new_s = roll.frame_buffer["states"][:, roll._buf(range(anchor + 1, anchor + 1 + b))].float()
            extra = []
            if restore:
                sk = roll.last_chunk["states"][0, roll.n_hist:].float().cpu().numpy() * s_std + s_mean
                extra.append(restore_hold(sk, self.restorer, self.s2, self.key, s_mean, s_std, a.restore_steps,
                                          tuple(e for e in ENTITIES if e in restore)))
            return new_s, self._s2_frames(roll, anchor, start, seed_tok, new_s, extra)

        vlm, consistency = [], []    # Claude's raw verdict and the rule's entity scores, per try

        def verify(out):
            new_s, fr = out
            st, imgs = new_s[0].cpu().numpy() * s_std + s_mean, to_uint8(fr)
            fixes, smeared = self.rules(last_m, st, imgs)
            consistency.append({e: round(float(x), 4) for e, x in self.rules.cur.items()})
            if self.checklist is not None and self.vlm_calls < a.vlm_limit:
                from claude_verifier import to_relations
                self.vlm_calls += 1
                v = self.verifier.verify(self.checklist, self.hist[-2:], imgs)
                vlm.append(v.model_dump(mode="json"))
                fixes = fixes + to_relations(v, last_m, self.pj, self.norm.s_mean, self.norm.s_std, roll.horizon)
                smeared = smeared | {x.entity for x in v.smeared}
            return fixes, smeared

        (new_s, fr), tries = agent_chunk(step, render, verify, cons or [], a.n_retry)
        self.rules.commit()
        self.hist = to_uint8(fr)[-2:]
        ok = not (tries[-1]["fixes"] or tries[-1]["smeared"])
        print(f"  chunk {self.n_chunk}: {len(tries)} tr{'y' if len(tries) == 1 else 'ies'}, "
              f"{'ok' if ok else 'still failing'}" + "".join(
                  f"  [{'; '.join(t['fixes'] + ['smeared ' + e for e in t['smeared']]) or 'ok'}]" for t in tries),
              flush=True)
        if self.log:
            self.log.write(json.dumps({"run": self.n_run, "chunk": self.n_chunk, "plan": [type(c).__name__ for c in cons or []],
                                       "tries": tries, "ok": ok, "vlm_calls": self.vlm_calls,
                                       "consistency": consistency, "vlm": vlm}) + "\n")
            self.log.flush()
        self.n_chunk += 1
        return new_s, fr


def main() -> None:
    ap = build_parser(__doc__)
    ap.set_defaults(idle_hold=True, cube_rule=True, bg_lock=True)
    ap.add_argument("--vlm", action=argparse.BooleanOptionalAction, default=False,
                    help="also check each chunk with Claude (off: state rules only; C2/C2b found no gain)")
    ap.add_argument("--vlm-limit", type=int, default=40, help="most Claude calls in the whole run (checklist included)")
    ap.add_argument("--vlm-model", default="claude-haiku-5-5")
    ap.add_argument("--n-retry", type=int, default=2, help="regenerations of a chunk that fails its checks")
    ap.add_argument("--restore-steps", type=int, default=5, help="denoising steps a smeared entity is held (B3-d)")
    ap.add_argument("--log", type=Path, default=None, help="append one JSON line per chunk here")
    ap.add_argument("--smear-drop", type=float, default=SMEAR_DROP,
                    help="fall of an entity's state_consistency that counts as a smear")
    ap.add_argument("--skip-occluded", action="store_true",
                    help="no smear check for an entity the other agent covers (quality_metrics.occluded)")
    args = ap.parse_args()
    check_args(args)
    if args.s2 is None:
        raise SystemExit("agent_rollout needs --s2")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    r = AgentRollout(args)
    out = grid(r, args) if args.grid else single(r, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_video(args.out, out, fps=5)
    if r.verifier is not None:
        print(f"claude: {r.vlm_calls} calls, tokens {r.verifier.usage}")
    print(f"\nwrote {args.out} ({len(out)} frames)")


if __name__ == "__main__":
    main()
