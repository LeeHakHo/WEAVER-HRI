#!/usr/bin/env python3
"""B1: where image quality is lost. The same val frames at five stages:

    ⓪ camera crop, 520x312, from the source episode video
    ① dataset frame, 320x192 (the training target)
    ② recorded latent -> SD3 VAE decode, 320x192
    ③ stage-2 render from recorded states, 320x192 (``s2_eval.py --save-frames``, GPU)
    ④ ③ through ``write_video`` at 2x, read back, 640x384

Each stage is brought to 640x384 (Lanczos) and scored against ⓪ at that size:
PSNR, LPIPS, and sharpness over the frame and over each entity mask. Brightness
(grey mean / std) is taken at native size. ② and ③ are also scored against ① at
320x192, the model's own target. Frames are the s2_eval ones: the 40 after the
31-frame seed of the first 8 val clips.

    .venv/bin/python tools/quality_diag.py --out results/B1                                 # ⓪①②, CPU
    .venv/bin/python tools/quality_diag.py --out results/B1 --gen results/B1/s2_frames/<run>   # + ③④
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hri_common import CAMERA_CROP, VIDEO_PATH_TMPL, write_video       # noqa: E402
from quality_metrics import ENTITIES, entity_masks, lpips_score, sharpness  # noqa: E402

CAM = "observation.images.cam_high"
SD3 = "stabilityai/stable-diffusion-3-medium-diffusers"
OUT_W, OUT_H = 640, 384
STAGES = ["0 camera", "1 dataset", "2 vae", "3 stage2", "4 saved"]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-10)))


def read_frames(path: str, idx: list[int]) -> list[np.ndarray]:
    """RGB frames at sorted indices ``idx``: one seek, then sequential reads."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx[0])
    out, i = [], idx[0]
    want = set(idx)
    while len(out) < len(idx):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"{path}: ran out of frames at {i}")
        if i in want:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    return out


def camera_crops(ann: dict, ts: list[int]) -> list[np.ndarray]:
    from huggingface_hub import hf_hub_download
    repo = ann["episode_id_orig"].split("#")[0]
    path = hf_hub_download(repo, VIDEO_PATH_TMPL.format(cam=CAM), repo_type="dataset")
    x0, y0, x1, y1 = CAMERA_CROP[CAM]
    return [f[y0:y1, x0:x1] for f in read_frames(path, [ann["source_frame_index"][t] for t in ts])]


@torch.no_grad()
def vae_decode(vae, lat: np.ndarray, device: str, batch: int = 8) -> list[np.ndarray]:
    """Stored latents (T, 60, 256): 4x4 patches of the scaled SD3 latent -> RGB uint8 320x192."""
    s, (h, w) = 4, (192 // 8, 320 // 8)
    z = torch.from_numpy(lat.astype(np.float32))
    z = z.reshape(-1, h // s, w // s, 16, s, s).permute(0, 3, 1, 4, 2, 5).reshape(-1, 16, h, w)
    z = z / vae.config.scaling_factor + vae.config.shift_factor
    out = []
    for i in range(0, len(z), batch):
        x = vae.decode(z[i:i + batch].to(device)).sample.float().cpu()
        out += list(((x * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
    return out


def up(img: np.ndarray) -> np.ndarray:
    return img if img.shape[:2] == (OUT_H, OUT_W) else cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)


def score(stage: list[np.ndarray], ref: list[np.ndarray], target: list[np.ndarray] | None,
          masks: list[dict], device: str) -> dict:
    """Per-stage means; ref = ⓪ at 640x384, target = ① at 320x192 (None: not scored)."""
    u = [up(f) for f in stage]
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in stage]
    r = {"psnr_vs0": np.mean([psnr(a, b) for a, b in zip(u, ref)]),
         "lpips_vs0": lpips_score(np.stack(u), np.stack(ref), device),
         "sharp": np.mean([sharpness(f) for f in u]),
         "bright_mean": np.mean([g.mean() for g in grey]),
         "bright_std": np.mean([g.std() for g in grey])}
    for e in ENTITIES:
        r[f"sharp_{e}"] = np.nanmean([sharpness(f, cv2.resize(m[e].astype(np.uint8), (OUT_W, OUT_H),
                                                               interpolation=cv2.INTER_NEAREST).astype(bool))
                                      if m[e].any() else np.nan for f, m in zip(u, masks)])
    if target is not None:
        r["psnr_vs1"] = np.mean([psnr(a, b) for a, b in zip(stage, target)])
        r["lpips_vs1"] = lpips_score(np.stack(stage), np.stack(target), device)
    return {k: float(v) for k, v in r.items()}


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/weaver_hri_cube_v3p"))
    ap.add_argument("--gen", type=Path, default=None, help="dir of <clip>.npz from s2_eval --save-frames (③)")
    ap.add_argument("--n-traj", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--first", type=int, default=31, help="first scored frame: s2_eval's seed length")
    ap.add_argument("--video-clips", type=int, default=2, help="clips drawn into the comparison video")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(SD3, subfolder="vae").to(args.device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    per_clip, video = {}, []
    for p in sorted((args.data_root / "annotation_rewards/val").glob("*.json"))[:args.n_traj]:
        ann = json.loads(p.read_text())
        ts = list(range(args.first, args.first + args.n_steps))
        states = np.asarray(ann["states"], float)
        masks = [entity_masks(states[t]) for t in ts]
        f0 = camera_crops(ann, ts)
        f1 = read_frames(str(args.data_root / ann["video_path"]), ts)
        with np.load(args.data_root / ann["sd3_latent_path"]) as z:
            f2 = vae_decode(vae, z["latents"][0][ts], args.device)
        frames = {STAGES[0]: f0, STAGES[1]: f1, STAGES[2]: f2}
        if args.gen is not None:
            with np.load(args.gen / f"{p.stem}.npz") as g:
                f3 = list(g["frames"][:args.n_steps])
            write_video(tmp / "s.mp4", f3, fps=5, scale=2)
            frames[STAGES[3]], frames[STAGES[4]] = f3, imageio.mimread(tmp / "s.mp4")
        ref = [up(f) for f in f0]
        per_clip[p.stem] = {s: score(f, ref, f1 if s in (STAGES[2], STAGES[3]) else None, masks, args.device)
                            for s, f in frames.items()}
        print(p.stem, "  ".join(f"{s}: lpips {m['lpips_vs0']:.3f} sharp {m['sharp']:.0f}"
                                for s, m in per_clip[p.stem].items()), flush=True)
        if len(video) < args.video_clips * args.n_steps:
            blank = np.zeros((OUT_H, OUT_W, 3), np.uint8)
            for i in range(args.n_steps):
                tiles = [label(up(frames[s][i]), s) if s in frames else label(blank, f"{s}: not run")
                         for s in STAGES] + [blank]
                video.append(np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0))

    mean = {s: {k: float(np.mean([c[s][k] for c in per_clip.values()])) for k in next(iter(per_clip.values()))[s]}
            for s in next(iter(per_clip.values()))}
    json.dump({"mean": mean, "per_clip": per_clip, "args": {k: str(v) for k, v in vars(args).items()}},
              open(args.out / "metrics.json", "w"), indent=1)
    write_video(args.out / "stages.mp4", video, fps=5)

    cols = [("psnr_vs0", "PSNR vs ⓪", ".2f"), ("lpips_vs0", "LPIPS vs ⓪", ".4f"), ("sharp", "sharp", ".1f")] + \
           [(f"sharp_{e}", f"sharp {e}", ".1f") for e in ENTITIES] + \
           [("bright_mean", "bright mean", ".1f"), ("bright_std", "bright std", ".1f"),
            ("psnr_vs1", "PSNR vs ①", ".2f"), ("lpips_vs1", "LPIPS vs ①", ".4f")]
    lines = ["| stage | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for s, m in mean.items():
        lines.append(f"| {s} | " + " | ".join(format(m[k], f) if k in m and not (s == STAGES[0] and "vs0" in k)
                                             else "–" for k, _, f in cols) + " |")
    txt = "\n".join(lines)
    (args.out / "summary.md").write_text(txt + "\n")
    print("\n" + txt)


if __name__ == "__main__":
    main()
