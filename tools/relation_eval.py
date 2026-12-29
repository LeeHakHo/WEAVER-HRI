#!/usr/bin/env python3
"""Stage-1 cube error through recorded pushes and grasps, with and without relation constraints.

Events are found in the val recordings: frames where the cube moves together
with the robot or the hand. Each is labelled grasped (cube between the agent's
contacts, opening below GRASP_OPEN) or pushed (direction = recorded cube motion
snapped to 8 directions), standing in for a verifier's verdict. Stage 1 is
seeded just before the event and rolled out on the recorded actions, with
recorded frames as image history, once plain and once with the relation.

    .venv/bin/python tools/relation_eval.py --checkpoint runs/weaver_cube_s1p/logs/chkpts_hri \
        --checkpoint-name checkpoint40000.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weaver.datasets.droid import PrecomputedDroid          # noqa: E402
from weaver.finetune_utils import load_finetuned          # noqa: E402
from weaver.generate_views import build_model, load_eval_config  # noqa: E402
from weaver.hri_layout import Layout                       # noqa: E402
from weaver.wm.agent_rules import (FREE_DIST, GRASP_OPEN, IN_GRIP, contact_rule, cube_rule,  # noqa: E402
                                    grip_rule, push_rule, tri_dist)
from weaver.wm.constraints import Relation                 # noqa: E402
from weaver.wm.streaming import StreamingRollout           # noqa: E402

MIN_SPEED = 0.005      # m/frame, cube moving
MATCH = 0.5            # |v_cube - v_agent| < MATCH * |v_cube|
MIN_LEN = 4            # frames
AGENTS = {"robot": 0, "hand": 3}


def pt(s, i):
    return s[:, 2 * i:2 * i + 2]


def find_events(S, hv, ov):
    """-> list of (agent, kind, e0, e1, direction): cube moves with the agent over frames e0 -> e1."""
    c = pt(S, 6)
    vc = np.diff(c, axis=0)
    sp = np.linalg.norm(vc, axis=1)
    ok = ov[1:] & ov[:-1] & (sp > MIN_SPEED)
    lab = np.full(len(vc), None, dtype=object)
    best = np.full(len(vc), np.inf)
    for ag, p0 in AGENTS.items():
        cen = sum(pt(S, p0 + j) for j in range(3)) / 3
        mis = np.linalg.norm(vc - np.diff(cen, axis=0), axis=1)
        m = ok & (mis < MATCH * sp) & (mis < best)
        if ag == "hand":
            m &= hv[1:] & hv[:-1]
        lab[m], best[m] = ag, mis[m]
    events, t = [], 0
    while t < len(lab):
        if lab[t] is None:
            t += 1
            continue
        u = t
        while u + 1 < len(lab) and lab[u + 1] == lab[t]:
            u += 1
        if u - t + 1 >= MIN_LEN:
            ag, p0 = lab[t], AGENTS[lab[t]]
            seg = slice(t, u + 2)
            inside = tri_dist(c[seg], pt(S, p0)[seg], pt(S, p0 + 1)[seg], pt(S, p0 + 2)[seg]) < IN_GRIP
            opening = S[seg, 14 if ag == "robot" else 15]
            kind = "grasped" if np.median(inside) > 0.5 and np.median(opening) < GRASP_OPEN else "pushed"
            d = c[u + 1] - c[t]
            ang = np.round(np.arctan2(d[1], d[0]) / (np.pi / 4)) * (np.pi / 4)
            events.append((ag, kind, t, u + 1, np.array([np.cos(ang), np.sin(ang)])))
        t = u + 1
    return events


def find_free(S, hv, min_len, dist=FREE_DIST):
    """-> first frames of windows where no robot/hand point comes within ``dist`` of the cube."""
    c = pt(S, 6)
    d = np.stack([np.linalg.norm(pt(S, i) - c, axis=1) for i in range(6)], 1)
    d[~hv, 3:] = np.inf
    free = d.min(1) > dist
    starts, t = [], 0
    while t + min_len <= len(S):
        if free[t:t + min_len].all():
            starts.append(t)
            t += min_len
        else:
            t += 1
    return starts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-name", default="checkpoint.pt")
    ap.add_argument("--val-steps", type=int, default=16)
    ap.add_argument("--lead", type=int, default=0, help="seed this many frames before the event")
    ap.add_argument("--max-len", type=int, default=24, help="frames scored after the seed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["plain", "oracle"],
                    choices=["plain", "oracle", "oracle_rel", "claude", "rule", "post", "grip", "push"],
                    help="oracle_rel: oracle, then the cube held after the event until it moves again; "
                         "claude: verify each chunk with Claude and regenerate it under the relations it names; "
                         "rule: agent_rules.cube_rule on each chunk's recorded (commanded) actions; "
                         "post: rule, then agent_rules.contact_rule on the generated chunk, redrawn once if it fires; "
                         "grip: rule, else agent_rules.grip_rule (robot grasp from the commanded opening); "
                         "push: grip, else agent_rules.push_rule (the hand moves the cube, from the commanded hand path)")
    ap.add_argument("--overrides", nargs="*", default=[], help="config overrides, e.g. dataset.path=...")
    ap.add_argument("--no-latch", action="store_true",
                    help="claude: don't hold the cube after a fix until Claude names the next relation")
    ap.add_argument("--decoder", default=None, help="skeleton decoder, renders the frames Claude sees")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--fix-steps", type=int, default=8,
                    help="claude: denoising steps a smeared object is held to its restored look")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--log", default=None, help="append Claude's verdicts here (JSONL)")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many events")
    ap.add_argument("--traj", type=int, nargs="*", default=None, help="only these trajectory ids")
    ap.add_argument("--video", default=None, help="claude: write recorded | plain | fixed clips here")
    ap.add_argument("--s2", default=None,
                    help="stage-2 checkpoint dir: stage 2 draws the image history instead of the recorded frames, "
                         "and the cube is also scored in the drawn frames (px from the recorded frame's cube)")
    ap.add_argument("--s2-name", default="checkpoint.pt")
    ap.add_argument("--s2-overrides", nargs="*", default=[], help="stage-2 config overrides")
    ap.add_argument("--free", action="store_true",
                    help="score windows where nothing touches the cube instead of pushes and grasps; "
                         "the oracle there is 'released', the truth the window's median cube")
    args = ap.parse_args()
    if "claude" in args.modes and not args.decoder:
        raise SystemExit("--modes claude needs --decoder")
    if args.s2 and "claude" in args.modes:
        raise SystemExit("--s2 does not support --modes claude")
    dev = args.device

    cfg = load_eval_config(args.checkpoint, list(args.overrides) + [f"model.val_steps={args.val_steps}"])
    L = Layout.load(cfg.dataset.path)
    model, img_keys = build_model(cfg, dev)
    load_finetuned(model, args.checkpoint, cfg, checkpoint_name=args.checkpoint_name, device=dev)
    model.eval()
    model._use_precomputed_features = True
    key = img_keys[0]
    enc = "sd3" if "stable-diffusion-3" in cfg.im_encoder.name else "svd"
    ds = PrecomputedDroid(
        root=cfg.dataset.path, split="val", horizon=cfg.horizon, img_keys=img_keys,
        relabel_actions=cfg.dataset.relabel_actions, normalize=cfg.dataset.normalize,
        norm_stats_path=getattr(cfg.dataset, "norm_stats_path", None),
        cache_trajectories=False, return_language=True, return_video_frames=False,
        encoder_type=enc, n_memory_frames=cfg.n_memory_frames, t_memory=cfg.t_memory,
        n_history=cfg.n_history, eval_mode=True, annotation_dir=cfg.dataset.annotation_dir,
    )
    nd = ds.norm_dict
    s_mean, s_std = nd["states"]["mean"].numpy(), nd["states"]["std"].numpy()
    a_mean, a_std = nd["actions"]["mean"].numpy(), nd["actions"]["std"].numpy()
    sm, ss = torch.from_numpy(s_mean).to(dev), torch.from_numpy(s_std).to(dev)
    n_seed = max(cfg.n_history, cfg.n_memory_frames * cfg.t_memory + 1)
    tt = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0).to(dev)  # noqa: E731

    s2 = None
    if args.s2:
        from quality_metrics import colour_mask
        from stage2_weaver import load_stage2, stage2_chunk
        s2, _ = load_stage2(args.s2, model, args.s2_name,
                            list(args.s2_overrides) + [f"model.val_steps={args.val_steps}"], dev)

        def cube_xy(img):
            m = colour_mask(img, "cube")
            return np.argwhere(m).mean(0) if m.sum() > 20 else np.full(2, np.nan)

    dec = verifier = pj = log = None
    if args.decoder and ("claude" in args.modes or args.video):
        from skel_decoder import SkelDecoder, from_tokens, to_tokens
        ck = torch.load(args.decoder, map_location=dev, weights_only=False)
        da = ck["args"]
        dec = SkelDecoder(d=da["d"], depth=da["depth"], horizon=da["horizon"], n_scalars=da.get("n_scalars", 0),
                          point_dim=da.get("point_dim", 3)).to(dev).eval()
        dec.load_state_dict(ck["model"])
        l_mean, l_std = (torch.from_numpy(np.asarray(x)).float().to(dev) for x in (ck["lat_mean"], ck["lat_std"]))
    if "claude" in args.modes:
        from appearance import Restorer
        from claude_verifier import ClaudeVerifier, to_relations
        from region_mask import Projector
        verifier, pj = ClaudeVerifier(effort=args.effort, model=args.model), Projector()
        log = open(args.log, "a") if args.log else None

    def rgb(z, s):
        """dataset-layout latents (T, 60, 256), normalised states (T, S) -> list of RGB uint8 frames."""
        e = model.encode_obs({f"{key}_features": z[None], "states": s[None]})
        img = model.decode_obs({key: e[key], "states": s[None]}, chunk_size=16)[key][0].float().clamp(0, 1)
        return [(x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in img]

    def run(mode, ag, kind, direction, S, A, lat, lo, t0, n, r1, traj_id, e0):
        """-> cube error during / at release / window end / after release, agent error (cm)."""
        torch.manual_seed(args.seed)
        roll = StreamingRollout(model, horizon=cfg.horizon, bootstrap=cfg.eval_bootstrap)
        roll.seed({f"{key}_features": tt(lat[lo:t0 + 1]), "states": tt((S[lo:t0 + 1] - s_mean) / s_std)},
                  tt((A[lo:t0 + 1] - a_mean) / a_std))
        b = roll.bootstrap
        n_roll = -(-n // b) * b
        fut_m = A[t0:t0 + n_roll]
        fut_m = np.concatenate([fut_m, np.repeat(fut_m[-1:], n_roll - len(fut_m), 0)])
        fut = tt((fut_m - a_mean) / a_std)
        pred, clip, gen_rgb = [], [], []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if mode == "claude":
                lz = torch.from_numpy(np.ascontiguousarray(lat[t0 - 1:t0 + 1])).float().to(dev)
                hist = rgb(lz, tt((S[t0 - 1:t0 + 1] - s_mean) / s_std)[0])
                checklist = verifier.checklist(hist[-1])
                restorer = Restorer(pj, lat[t0], hist[-1], S[t0])
            segs = []                                    # (kind, agent, first row, last row)
            if mode.startswith("oracle"):
                segs.append((kind, ag, args.lead, r1))
            if mode == "oracle_rel" and r1 + 1 < n_roll:
                rest = np.linalg.norm(np.diff(S[t0 + 1 + r1:t0 + 1 + n_roll, 12:14], axis=0), axis=1)
                moving = np.nonzero(rest > MIN_SPEED)[0]
                hold_end = r1 + (moving[0] if len(moving) else n_roll - 1 - r1)
                if hold_end > r1:
                    segs.append(("released", None, r1 + 1, hold_end))
            latched, held = False, None
            for i in range(0, n_roll, b):
                cons = []
                for k_, a_, f0, f1 in segs:
                    lo_f, hi_f = max(f0, i), min(f1, i + roll.horizon - 1)
                    if lo_f <= hi_f:
                        cons.append(Relation(k_, a_, range(lo_f - i, hi_f - i + 1), sm, ss,
                                             direction=direction if k_ == "pushed" else None))
                if latched:
                    cons = [Relation("released", None, range(roll.horizon), sm, ss)]
                if mode in ("rule", "post", "grip", "push"):
                    last = roll.frame_buffer["states"][0, roll._buf([roll.head - 1])[0]].float().cpu().numpy()
                    cons = cube_rule(last * s_std + s_mean, fut_m[i:i + b, :L.n_pose], L, sm, ss, roll.horizon)
                    if mode in ("grip", "push") and not cons:
                        cons = grip_rule(last * s_std + s_mean, fut_m[i:i + b], L, sm, ss, roll.horizon)
                    if mode == "push" and not cons:
                        cons = push_rule(last * s_std + s_mean, fut_m[i:i + b], L, sm, ss, roll.horizon)
                    print(f"  rule chunk {i // b}: {cons[0].kind + ' ' + (cons[0].agent or '') if cons else '-'}", flush=True)
                cons = cons or None
                anchor = roll.head - 1
                roll.step(fut[:, i:i + b], state_constraints=cons)
                rel = list(range(roll.head - b, roll.head))
                if mode == "post" and not cons:
                    gen = roll.frame_buffer["states"][0, roll._buf(rel)].float().cpu().numpy() * s_std + s_mean
                    fix = contact_rule(last * s_std + s_mean, gen, L, sm, ss, roll.horizon, held=held)
                    held = fix[0].agent if fix and fix[0].kind == "grasped" else None
                    print(f"  post chunk {i // b}: " + (f"{fix[0].kind} {fix[0].agent} from {fix[0].frames[0]}"
                                                        if fix else "-"), flush=True)
                    if fix:
                        roll.rewind()
                        roll.step(fut[:, i:i + b], state_constraints=fix)
                def render(restore=()):
                    new_s = roll.frame_buffer["states"][0, roll._buf(rel)].float()
                    anc = to_tokens(((torch.from_numpy(np.ascontiguousarray(lat[lo + anchor])).float().to(dev)
                                      - l_mean) / l_std)[None]).expand(b, -1, -1)
                    s_anc = roll.frame_buffer["states"][:, roll._buf([anchor])[0]].float().expand(b, -1)
                    kw = {}
                    if restore:
                        fm, fv = restorer.fix(new_s.cpu().numpy() * s_std + s_mean, l_mean, l_std, restore, dev)
                        kw = dict(fix_mask=fm, fix_value=fv, fix_steps=args.fix_steps)
                    out = dec.sample(anc, s_anc, new_s, torch.arange(1, b + 1, device=dev), steps=20,
                                     **kw).float()
                    return rgb(from_tokens(out) * l_std + l_mean, new_s)
                if dec is not None and args.video and mode != "claude":
                    clip.append((render(), None, mode))
                if mode == "claude":
                    frames = render()
                    first = frames
                    verdict = verifier.verify(checklist, hist[-2:], frames)
                    ref = roll.frame_buffer["states"][0, roll._buf([anchor])[0]].float().cpu().numpy() * s_std + s_mean
                    fixes = to_relations(verdict, ref, pj, sm, ss, roll.horizon)
                    if fixes and not args.no_latch:
                        # hold the cube from the end of the last fix on, here and in later chunks
                        last = max(fixes, key=lambda r: r.frames[-1])
                        if last.kind != "released" and last.frames[-1] + 1 < roll.horizon:
                            fixes.append(Relation("released", None, range(last.frames[-1] + 1, roll.horizon), sm, ss))
                        latched = True
                    if log:
                        log.write(json.dumps({"traj": traj_id, "event": [ag, kind, e0], "chunk": i,
                                              "verdict": verdict.model_dump(), "n_fixes": len(fixes),
                                              "checklist": checklist.model_dump() if i == 0 else None}) + "\n")
                        log.flush()
                    smeared = tuple({x.entity for x in verdict.smeared})
                    if fixes:
                        roll.rewind()
                        roll.step(fut[:, i:i + b], state_constraints=fixes)
                    if fixes or smeared:
                        frames = render(smeared)
                    hist = frames
                    if args.video:
                        note = "; ".join([f"{f.relation} {f.agent} {f.direction} f{f.start_frame}-{f.end_frame}"
                                          for f in verdict.fixes] + [f"smeared {e}" for e in smeared]) or "ok"
                        clip.append((first, frames, note))
                new_s = roll.frame_buffer["states"][:, roll._buf(rel)].float()
                if s2 is not None:                       # stage 2 draws the history, as in a real rollout
                    new = stage2_chunk(roll, s2, anchor + 1)
                    with torch.no_grad():
                        img = s2.decode_obs({key: new[key], "states": new_s}, chunk_size=16)[key][0].float()
                    gen_rgb += [(x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in img]
                else:
                    z = torch.from_numpy(np.ascontiguousarray(
                        lat[[min(lo + r, len(lat) - 1) for r in rel]])).float().to(dev)
                    roll.frame_buffer[key][:, roll._buf(rel)] = model.encode_obs(
                        {f"{key}_features": z[None], "states": new_s})[key].to(roll.frame_buffer[key].dtype)
                pred.append(new_s[0].cpu().numpy() * s_std + s_mean)
        if clip:
            write_clip(clip, lat[t0 + 1:t0 + 1 + n], S[t0 + 1:t0 + 1 + n], traj_id, e0, mode)
        P = np.concatenate(pred)[:n]
        R = S[t0 + 1:t0 + 1 + n].copy()
        if ag is None:                               # free window: tracking jitters, the cube is still
            R[:, 12:14] = np.median(S[t0:t0 + 1 + n, 12:14], axis=0)
        err = lambda j: np.linalg.norm(pt(P, j) - pt(R, j), axis=1) * 100  # noqa: E731
        ev = slice(args.lead, r1 + 1)
        after = err(6)[r1 + 1:]
        px = np.nan
        if gen_rgb:                                  # the drawn cube against the recorded frame's, event frames
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                rec = rgb(torch.from_numpy(np.ascontiguousarray(lat[t0 + 1:t0 + 1 + n])).float().to(dev),
                          torch.from_numpy((S[t0 + 1:t0 + 1 + n] - s_mean) / s_std).float().to(dev))
            d = [np.linalg.norm(cube_xy(g) - cube_xy(r)) for g, r in zip(gen_rgb[:n], rec)]
            px = np.nanmean(d[ev]) if np.isfinite(d[ev]).any() else np.nan
        return (err(6)[ev].mean(), err(6)[r1], err(6)[-1], after.mean() if len(after) else np.nan,
                np.mean([err(j)[ev].mean() for j in range(AGENTS[ag], AGENTS[ag] + 3)]) if ag else np.nan, px)

    def write_clip(clip, lat_rec, s_rec, traj_id, e0, mode):
        """claude: recorded | first render | after Claude's fixes, with each chunk's verdict;
        other modes: recorded | rendered."""
        import cv2
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            rec = rgb(torch.from_numpy(np.ascontiguousarray(lat_rec)).float().to(dev),
                      torch.from_numpy((s_rec - s_mean) / s_std).float().to(dev))
        out = Path(args.video) / (f"{traj_id}_{e0}.mp4" if mode == "claude" else f"{traj_id}_{e0}_{mode}.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        vw = None
        j = 0
        for first, final, note in clip:
            for a_, b_ in zip(first, final if final is not None else first):
                if j >= len(rec):
                    break
                panels = (rec[j], a_, b_) if final is not None else (rec[j], a_)
                labels = ["recorded", "plain", "claude-fixed"] if final is not None else ["recorded", note]
                tiles = [cv2.cvtColor(x, cv2.COLOR_RGB2BGR).copy() for x in panels]
                for t_, lab in zip(tiles, labels):
                    cv2.putText(t_, f"{lab} {j + 1}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                if final is not None:
                    cv2.putText(tiles[2], note[:52], (4, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
                im = np.concatenate(tiles, 1)
                if vw is None:
                    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 2, im.shape[1::-1])
                vw.write(im)
                j += 1
        if vw is not None:
            vw.release()
            import subprocess
            tmp = out.with_suffix(".h264.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "18", str(tmp)], check=True)
            tmp.replace(out)
            print(f"wrote {out}")

    rows = []
    for ti in ds.valid_trajectories:
        traj = ds.trajectories[ti]
        if args.traj and int(traj.traj_id) not in args.traj:
            continue
        traj.load()
        ann = json.loads((Path(cfg.dataset.path) / cfg.dataset.annotation_dir / "val" / f"{traj.traj_id}.json").read_text())
        S, A = ds._states[ti].numpy(), ds._actions[ti].numpy()
        hv = np.asarray(ann["hand_valid"], bool)[:len(S)]
        ov = np.asarray(ann["object_valid"])[:len(S), 0].astype(bool)
        lat = traj.latents[key]
        if args.free:
            events = [(None, "released", t, t + args.max_len, None)
                      for t in find_free(S, hv, args.max_len + 1) if ov[t:t + args.max_len + 1].all()]
        else:
            events = find_events(S, hv, ov)
        for ag, kind, e0, e1, direction in events:
            if args.limit is not None and len(rows) >= args.limit:
                break
            t0 = e0 - args.lead                     # last seed frame
            lo = t0 - n_seed + 1
            n = min(args.max_len, len(S) - t0 - 1)
            r1 = min(e1 - t0 - 1, n - 1)             # relation covers future rows 0 .. r1
            if lo < 0 or r1 < args.lead:
                continue
            res = {m: run(m, ag, kind, direction, S, A, lat, lo, t0, n, r1, traj.traj_id, e0)
                   for m in args.modes}
            rows.append((traj.traj_id, ag, kind, e0, e1, res))
            print(f"{traj.traj_id} {ag or '-':5s} {kind:7s} frames {e0}-{e1}: " + "  ".join(
                f"{m} cube {v[0]:5.2f}/{v[1]:5.2f}/{v[2]:5.2f}/{v[3]:5.2f} agent {v[4]:4.2f} drawn cube {v[5]:4.1f} px"
                for m, v in res.items())
                + "  (cm: during / at release / window end / after release)", flush=True)

    print()
    for kind in ("grasped", "pushed", "released"):
        sel = [x for x in rows if x[2] == kind]
        if not sel:
            print(f"{kind}: no events")
            continue
        for m in args.modes:
            V = np.array([x[5][m] for x in sel])
            print(f"{kind:7s} n={len(sel):3d} {m:9s} cube during {V[:, 0].mean():5.2f}  at release {V[:, 1].mean():5.2f}  "
                  f"window end {V[:, 2].mean():5.2f}  after release {np.nanmean(V[:, 3]):5.2f}  "
                  f"agent {np.nanmean(V[:, 4]):4.2f} cm  drawn cube during {np.nanmean(V[:, 5]):4.1f} px")
    if verifier is not None:
        print(f"claude tokens: {verifier.usage}")

if __name__ == "__main__":
    main()
