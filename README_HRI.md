# WEAVER on HRI insertion: one world model, two agents

Finetunes WEAVER on `LeeHakHo/play_hri_insertion_{1..6}_eef` (eval episode held
out) so that the **human hand in the video is conditioned on in the same action
space as the robot**, and ships a keyboard demo that drives both.

The datasets are LeRobot v2.1 recordings of a Trossen stationary arm doing
"insert cube" while a person works alongside it — three RGB cameras plus depth,
30 fps, one long unsegmented episode each.  Stock WEAVER conditions on a single
robot's joints; here the world model is told what *both* agents do, so at
inference you can move either one and watch the consequences.

The document follows the order of the work: the insertion task and the shared
pipeline first, then the [cube task](#cube-task-two-stage-world-model) with its
two-stage model, the [skeleton map](#stage-2-with-a-skeleton-map) for stage 2, and
the [eggplant task](#eggplant-task).

---

## The 18-D action space: both agents as three points

A gripper and a hand have nothing in common at the joint level, and matching
them as "pose + aperture" still means reconciling a palm frame with a
parallel-jaw frame — two different conventions pretending to be one.  So each
agent is reduced to the same three points instead: an origin, and the two
surfaces that close on an object.

```
              origin            contact_a        contact_b
   robot      ee_position       jaw tip +        jaw tip -
   hand       wrist             thumb tip        index tip

idx  0.. 8    robot  origin(3)  contact_a(3)  contact_b(3)
idx  9..17    hand   origin(3)  contact_a(3)  contact_b(3)
```

Everything is a position in the **robot base frame**, in metres —
`meta/camera_calibration.json` states that frame is the one the episodes' own
FK/EEF features live in, which is what lets the two agents be compared at all.
`states[t]` holds the observed points at the 5 fps video rate.

`actions[t]` is the **commanded pose** of the same eighteen numbers, not a
delta (`build_actions` in `tools/lerobot_to_weaver.py`):

* **robot** — the recorded teleoperation command (`action_right_ee_*` and
  `action_right_gripper`) run through the same three-point geometry as the
  state. This is what a policy would emit, and the gap between commanded and
  observed jaws is the grasp: the jaws are commanded shut while the object
  holds them apart. The command leads the observed arm by a median of about
  1.2 cm.
* **hand** — there is no command to record, so it is defined as the hand's own
  next observed pose, `states[t+1]`.

An earlier version used `actions[t] = states[t+1] - states[t]` for both; its
annotations and statistics are kept as `*.delta_backup*`.

What this buys:

* **the same number means the same thing for both.**  `‖contact_a − contact_b‖`
  is the opening, in centimetres, for the gripper and for the hand alike; the
  origin is where the agent is; the triangle is how it is posed.
* **no angles**, so no Euler convention and no wrapping; the action lives in
  the same coordinates as the state.
* **no invented constants.**  The previous design normalised the hand's pinch
  onto [0, 1] with a hand-picked 3-14 cm range; there is nothing to pick here.
* **every channel is a point you can see in the image**, which is what a video
  world model can actually be held to.

The one thing three points cannot express is a rotation about the line through
the two contacts — and in this data there is nothing there to lose: the robot's
end-effector axes stay within 1.6° (p95) of their own mean for a whole episode,
with a roll spread of 0.1-0.8°.  It keeps a fixed wrist pose and moves in xyz.

The robot's jaw tips are not recorded, only `ee_position`, `ee_euler_xyz` and a
single `obs_right_gripper` value.  Overlaying candidates on cam_high pins the
geometry down (`jaw_tips` in `tools/hri_common.py`): the jaws separate along the
EEF y axis, the tips sit at the origin's x, and `obs_right_gripper` is the
*half* separation — at 0.0363 the two projected points land exactly on the two
fingertips, and at 0 they collapse onto the closed gripper.

---

## Pipeline

### Phase 1 — hand tracks (`tools/run_phase1.sh`)

`cam_high` (top-down) is the view where the hand is big and unoccluded, so the
whole hand track comes from it.

1. **`tools/run_wilor.py`** (runs in `.venv-wilor`) — WiLoR gives 21 metric MANO
   joints, their 2-D projections and a hand bounding box per frame, every 6th
   frame (30 fps → the 5 fps WEAVER was pretrained at).  The detector runs at a
   deliberately low threshold to catch frames where the hand is half-hidden
   behind the object it holds; `pick_hand()` then screens out what that lets in —
   the robot gripper (rejected by position: it lives on the right of the frame)
   and junk boxes (rejected by area).
2. **`tools/extract_hand_tracks.py`** (runs in `.venv`) — lifts the wrist, thumb
   tip and index tip to the base frame. All three take the identical path, 2-D
   keypoint plus depth, so nothing depends on MANO's 3-D pose fit:
   - *Scale* from MANO seeds the lookup: the wrist→middle-MCP segment has a
     known metric length and a measured pixel length. WiLoR's own `pred_cam_t`
     is unusable here — it assumes focal 5000 against this camera's real 604,
     so it reports the hand ~18 m away.
   - *Depth* then measures each point. The colour and depth streams have
     different intrinsics **and** different extrinsics, so each colour ray is
     walked into the depth camera, read, and re-intersected with the ray rather
     than indexing the depth image at the colour pixel. This corrects the
     monocular estimate by ~20 cm — it is not a refinement, it is the
     measurement.
   - *Cross-check*: MANO knows the metric thumb-index distance independently of
     the depth camera. The two disagree by a median of **1.1-1.5 cm** across
     episodes, which is what makes the depth-derived points believable.
   - *Handedness*: WiLoR's left/right call flickers on 10-20% of frames and a
     wrong call mirrors the joints, which can change which finger a joint index
     lands on. Those frames survive only when all three points stay within 5 cm
     of the confidently-tracked path — the test that separates a mirrored call
     of the same hand from the detector jumping to the person's other hand.
   - Frames with a point outside the workspace box are dropped, gaps
     interpolated and Savitzky-Golay smoothed.

   Result per episode: **70-89% of frames with all three points measured**,
   gaps median 1 frame.
3. **`tools/viz_hand_tracks.py`** — the check that matters. It draws *both*
   agents' three points, and the robot's come straight from the dataset without
   passing through this pipeline. When its two jaw points land on the two
   fingertips and collapse as the gripper closes, the calibration, the
   base-frame convention, the projection code and the jaw geometry are all
   confirmed at once — and the hand, which takes the identical path, is
   trustworthy too.

### Phase 2 — WEAVER dataset (`tools/run_phase2.sh`)

`tools/lerobot_to_weaver.py` writes the layout `datasets/README.md` specifies,
so the stock dataloader reads it unchanged:

```
data/weaver_hri/
  annotation_rewards/{train,val}/<id>.json    states, actions, text features
  videos/{train,val}/<id>.mp4                 192x960: cam_high|cam_low|cam_wrist
  latents/{train,val}/<id>_sd3.npz            (3, T, 60, 256) float16
  norm_stats_cmd.json                         statistics for the commanded-pose actions
```

Cameras map onto WEAVER's fixed slots as cam_high→`exterior_1_left`,
cam_low→`exterior_2_left`, cam_right_wrist→`wrist_left`. All three are
converted, but training uses the top-down view alone (see Phase 3).  Each
~3000-frame episode is cut into 200-frame segments — one trajectory per episode
would give the sampler nothing to shuffle.

Episodes 1-6 → `train` (90 segments, ids 1000-6xxx), the eval episode → `val`
(8 segments, ids 9000-9007).

**Object tracks.** `tools/extract_object_tracks.py` (SAM 3 with a text prompt,
depth sampled inside the mask) gives the cube and the bowl as one base-frame
point each. `lerobot_to_weaver.py --objects <npz>` writes them into the
annotation as `objects` / `object_valid`. They are a prediction target only and
never enter the state or the action.

Three things the driver scripts do not do yet, and were run by hand for the
current dataset:

* `run_phase2.sh` does not pass `--objects`;
* `compute_norm_stats_hri.py` writes `norm_stats_relabel.json` by default, so
  the file training reads needs `--out data/weaver_hri/norm_stats_cmd.json`;
* `rest_offset.npy` (the mean commanded-minus-observed offset on frames where
  the arm is still, read by `tools/test_action_following.py`) has no script.

Reward is a constant: this is play data with no success labels, and the reward
and critic heads are switched off for the finetune, so the RoboMeter labelling
step of the original pipeline is skipped entirely.

### Phase 3 — finetune (`scripts/finetune_local.sh`)

The released checkpoint is 8-D (Franka joints + gripper) and ~915 M parameters
in the world model alone; the target is 18-D on a 16 GB card.  `weaver/finetune_utils.py`
handles both:

- `load_state_dict_shape_filtered` loads every tensor whose shape still fits
  and reports the ones that do not — the first layer of each state/action MLP
  and the state read-out — leaving them at fresh init.
- `apply_lora` / `freeze_for_lora` wrap the 128 linears in the transformer
  blocks (rank 32) and train the projections densely: about **33 M of 1.16 B
  parameters trainable**. The re-initialised projections get 10x the adapter
  learning rate (`PROJ_LR_MULT`).
- Checkpoints save the trainable parameters only (~535 MB instead of ~5 GB);
  `load_finetuned` recovers the frozen remainder from the pretrained
  checkpoint.
- The checkpoint is loaded onto the CPU: `checkpoint.pt` carries model + EMA +
  optimiser (~8 GB) and will not fit beside the built model on a 16 GB card.
- The EMA is rebuilt, since it snapshots the trainable set at construction and
  that set has changed.

`n_states`/`n_actions` are deliberately excluded from the config keys inherited
from the pretrained run — changing them is the point.

Other choices in `scripts/finetune_local.sh`:

- **Top-down view only** (`IMG_KEYS=['exterior_1_left']`). The wrist camera
  rarely shows the person's hand, so half the image tokens had nothing for the
  hand action to explain.
- **Object head** (`N_OBJECTS=2`, loss scale 0.1). A linear read-out predicts
  the cube and bowl positions, masked by detector validity. Without it the cube
  faded out of long rollouts.
- Batch 2 with 4-step gradient accumulation, learning rate 3e-5, reward and
  critic losses off.

**What a training sample is.** Not a single transition: a window of 2 history
frames plus 8 future frames (1.6 s), with 6 sparse memory frames spaced 5
frames apart before it. The 8 future frames' image latents and states are
denoised jointly with a flow-matching loss, each frame at its own noise level
(`diff_forcing`). The state is therefore a generated output, not something
integrated from the action.

**Status.** The insertion run stopped at step 45,000; the cube task below is where the work continues.

### Phase 4 — evaluation (`scripts/eval_local.sh`)

FID / FVD / LPIPS on the held-out episode, plus the test those metrics cannot
do: `tools/counterfactual_rollout.py` replays the same clip from the same seed
four times, varying only which half of the action vector is live
(`full` / `robot` / `hand` / `frozen`), and tiles the results.  The action is a
commanded pose, so "hold still" means commanding the pose the agent currently
occupies; a zero action would send it to the base-frame origin.
A model that ignored the hand channels would still score well on FVD; it would
visibly fail here.

Two further checks replay or synthesise commands and compare the model's
predicted state with them:

- `tools/state_vs_action.py` — predicted vs commanded vs recorded trajectories
  under the recorded actions.
- `tools/test_action_following.py` — a key held in each direction from the same
  seed, reporting travel along and across the commanded direction.

### Phase 5 — keyboard demo (`weaver/interactive.py`, `weaver/interactive_web.py`)

Seeds from a few real validation frames, then imagines everything.
`weaver/wm/streaming.py` turns WEAVER's chunked memory rollout — which normally
wants the whole action sequence up front — into `seed()` / `step()`, so actions
can arrive from the keyboard. Generation runs on a worker thread so the window
stays responsive while a chunk denoises.

Because both agents are the same three points, they take the same five
controls — move it, open it, turn it:

```
             +X   -X   +Y   -Y   +Z    -Z     open/close   turn
 robot       W    S    A    D    Q     E      1 / 2        Z / X
 hand        Up   Down Left Rght PgUp  PgDn   [ / ]        , / .
 Tab focus   C camera   Backspace re-seed   V record   Esc quit
```

The demo owns the commanded pose: `target` starts at the seed's last state and
only the keys move it. (An earlier version re-read the model's predicted state
every chunk, which made "no key" mean "go to wherever you just ended up".) A
held key ramps the target by 0.3 cm per frame — 14.4 cm over 48 frames, just
above the training median for that window.

`weaver/interactive_web.py` is the same demo served to a browser as an MJPEG
stream, for use over a remote connection:

```bash
.venv/bin/python -m weaver.interactive_web \
    --checkpoint runs/weaver_hri/logs/chkpts_hri \
    --overrides dataset.path=data/weaver_hri      # then open http://<host>:8420
```

---

## Running it

```bash
uv venv --python 3.11 && uv sync                      # .venv
uv venv --python 3.10 .venv-wilor                     # WiLoR needs its own
uv pip install --python .venv-wilor/bin/python pip setuptools wheel
uv pip install --python .venv-wilor/bin/python --no-build-isolation "numpy<1.24" chumpy
uv pip install --python .venv-wilor/bin/python --no-build-isolation \
    "git+https://github.com/warmshao/WiLoR-mini" dill

.venv/bin/python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('arnavkj1995/WEAVER', allow_patterns=['WEAVER/*'], local_dir='checkpoints')"

bash tools/run_phase1.sh      # ~10 min/episode; review data/viz/*_overlay.mp4
bash tools/run_phase2.sh      # ~5 min/episode
bash scripts/finetune_local.sh
bash scripts/eval_local.sh
.venv/bin/python -m weaver.interactive \
    --checkpoint runs/weaver_hri/logs/chkpts_hri \
    --overrides dataset.path=data/weaver_hri
```

MANO is **not** a manual step: WiLoR-mini pulls `MANO_RIGHT.pkl` from its own
public HuggingFace repo. Note that mirror redistributes a model whose licence is
non-commercial research use.

Needs ~35 GB of free disk and a CUDA GPU with 16 GB.

---

## Cube task: two-stage world model

The cube collection is `play_hri_cube_hr_{1..9}_eef`
(a person and the robot both handling a red cube, hand tracked) and
`play_hri_cube_robot_{1..3}_eef` (robot alone, used to train the inverse-dynamics
model). Everything above still describes the pipeline the cube data goes through;
this section is what changed on top of it. `tools/run_cube_pipeline.sh` runs the
whole thing, skipping the steps whose outputs exist, and ends in `tools/run_two_stage.sh`.

### Data: planar, with the cube and the openings in the state

The cube task has no vertical motion worth modelling — the robot keeps a fixed
height and the hand's z is a measurement of the table's tilt — so the dataset is
reduced to the plane. `data/weaver_hri_cube_v3p` carries a **16-D state** and a
**14-D action** (`layout.json`: `point_dim 2`; `weaver/hri_layout.py` reads it):

```
state   robot origin/contact_a/contact_b (xy ×3)   hand (xy ×3)   cube xy   robot_open   hand_open
action  robot commanded (xy ×3)                    hand commanded (xy ×3)    robot_open   hand_open
```

* **Hand actions come from an inverse-dynamics model** (`tools/idm.py`, trained by
  `tools/train_idm.py --exp idm_skel --no-images` on the robot-only episodes, where
  observed and commanded points are both recorded). `tools/tag_hand_actions.py`
  runs it over each hand track, so the hand's action is an estimated command with
  the opening on the gripper's scale, rather than its own next pose as in the
  insertion data.
* **Cube position** from SAM 3 (`tools/extract_object_tracks.py --objects cube`)
  is appended to the state by `tools/add_cube_to_state.py`; untracked frames are
  interpolated.
* **Openings** (`‖contact_a − contact_b‖`) are added as explicit channels by
  `tools/add_opening.py --point-dim 2`, which also drops z. They get their own
  normalisation in the model.
* **Validation is the last minute of every recording** (`tools/resplit_tail.py`,
  300 frames at 5 fps), nine val segments with ids `1x900`, instead of holding out
  one whole episode.
* `tools/write_control_files.py` produces the `rest_offset.npy` and
  `control_limits.json` the keyboard demos read; these were written by hand before.

Order, as the driver runs it: Phase 1 → IDM dataset, training, tagging → Phase 2 →
object tracks (they need Phase 2's videos) → Phase 2 again for the annotations →
`resplit_tail` → `add_cube_to_state` → `write_control_files` → `add_opening` →
`compute_norm_stats_hri` after each dataset step.

### Model: states first, pixels second

Predicting pixels and states jointly let the cube fade out of long rollouts, so
the model is split in two.

**Stage 1** is WEAVER with `model.states_only=True`: the same LoRA finetune
(`scripts/finetune_local.sh`), but the flow-matching loss is on the states alone
and the image tokens are only read. 45,000 steps; `tools/run_two_stage.sh` then
evaluates every 5,000-step checkpoint on val (`tools/precompute_stage1.py`) and
selects the one with the lowest mean point/opening error. For run `s1p`:

| ckpt | robot | hand | cube | r_open | h_open | score (cm) |
|---|---|---|---|---|---|---|
| 20000 | 0.52 | 0.74 | 1.46 | 0.20 | 0.31 | 0.64 |
| 30000 | 0.49 | 0.64 | 1.26 | 0.19 | 0.26 | 0.57 |
| **40000** | 0.46 | 0.55 | 1.28 | 0.13 | 0.23 | **0.52** |
| 45000 | 0.52 | 0.57 | 1.26 | 0.14 | 0.24 | 0.54 |

**Stage 2** renders the predicted skeleton. Three renderers exist; the third is the
one the current results use (see *Stage 2 with a skeleton map* below):

* `tools/skel_decoder.py` — a small transformer (`tools/train_skel_decoder.py`,
  40,000 steps) from the anchor latent plus the predicted states to the next
  latents. Latent MSE 0.44 on val against 0.8–1.1 for copying the anchor frame.
* `tools/stage2_weaver.py` — a second LoRA WEAVER with `model.skel_cond=True`,
  trained 20,000 steps on stage 1's predictions (`RUN_S2=1`). The skeleton reaches
  it as one embedding added to each frame's action token.
* the same stage-2 WEAVER with `model.skel_map`, which also draws the skeleton
  onto the image patch tokens.

`tools/two_stage_rollout.py` replays recorded actions through both stages;
`tools/two_stage_keyboard.py` drives them from a key script and reports how far
each agent moved against what was commanded.

### Results and the open problem

On val segment 11900, errors of the predicted skeleton against the recording, in
cm, by 8-frame window (stage-1 history from the decoder's frames):

| frames | robot | hand | cube |
|---|---|---|---|
| 0–8 | 0.33 | 0.84 | 0.74 |
| 16–24 | 0.47 | 1.35 | 2.05 |
| 32–40 | 0.41 | 0.66 | 3.36 |

Both agents follow commands almost exactly in the keyboard test — a 15 cm key
script moves the robot 15.0 cm and the hand 16.0 cm, with under 1 cm of travel on
the agent not being driven — and this is the same with either renderer.

**The cube drifts.** Its error grows with the horizon (5–7 cm by 80 frames under
the recorded actions), it creeps 1–2 cm with no key held, and a robot move with
no contact can drag it several centimetres. The robot and hand do not have this
problem. `weaver/wm/constraints.py` can fix or relate state dimensions while a
chunk denoises (`HoldDims`, `Relation`: the cube grasped, pushed or released by an
agent); `tools/relation_eval.py` measures the cube error on recorded pushes and
grasps with and without them, and `tools/claude_verifier.py` asks a vision-language
model which relation should have held in the rendered frames.

Videos: `data/viz/s1p_dec_*.mp4`, `s1p_s2_*.mp4` (rollouts), `s1p_grid_dec.mp4`,
`s1p_grid_s2.mp4` (keyboard grids). Artefacts that exist only locally — the v3p
dataset with latents, hand/object tracks, the IDM, the selected stage-1
checkpoint, the decoder and the stage-2 checkpoint, about 2.7 GB — are mirrored
in the HF repo `LeeHakHo/weaver-hri-cube` (`data/` and `runs/` map onto the same
paths here).

---

## Stage 2 with a skeleton map

With the skeleton only on the action token, the stage-2 WEAVER has to work out
where each point lands in the image by itself, and the hand and the cube lose
their place after the first chunk. `model.skel_map` gives every image patch the
skeleton directly.

**Projection.** The planar state keeps (x, y) per point and each point sits at a
fixed height, so its pixel position is a homography of (x, y).
`tools/skel_map.py` writes one 3x3 matrix per point, from the normalised state to
pixels in the 320x192 frame, to `<dataset>/skel_map.json`:

```bash
.venv/bin/python tools/skel_map.py --data-root data/weaver_hri_cube_v3p
.venv/bin/python tools/skel_map.py --data-root data/weaver_hri_cube_v3p --check data/viz/skel_map_check.jpg
```

`--check` draws the projected skeleton on recorded frames. `--calib-repo` and
`--z-from` select another camera calibration and the 3-D dataset the point
heights are taken from.

**Map.** `FlowWM.add_skel_map` (`weaver/wm/model.py`) evaluates one Gaussian per
point on a sub-grid inside every patch, and a zero-initialised linear layer adds
the result to the patch tokens of the top-down camera, for history and future
frames alike. Two variants:

| | sub-grid per patch | sigma | channels |
|---|---|---|---|
| `skel_map` | 4x4 | 6 px | one per point |
| `skel_map_fine=True` | 8x8 | 2.5 px | one per point, plus the origin→contact and contact→contact segments of the robot and the hand |

**Training.** Same launcher, a larger adapter (110 M trainable parameters):

```bash
DATASET_PATH=$PWD/data/weaver_hri_cube_v3p EXP_NAME=weaver_cube_s1p_s2map_fine \
N_OBJECTS=0 DIAG_FREQ=0 TRAIN_STEPS=20000 LORA_RANK=128 LR=2e-4 PROJ_LR_MULT=1.5 \
EXTRA_OVERRIDES="dataset.n_states=16 dataset.n_actions=14 model.skel_cond=True \
  model.skel_map=$PWD/data/weaver_hri_cube_v3p/skel_map.json model.skel_map_fine=True \
  model.skel_drop_prob=0.0 model.skel_noise_max=0.0 model.loss_scale.states=0.0 \
  dataset.skel_preds=$PWD/<stage-1 predictions from tools/precompute_stage1.py>" \
bash scripts/finetune_local.sh
```

**Does it draw what the skeleton says?** `tools/s2_eval.py` feeds stage 2 the
recorded states instead of stage 1's, so only the renderer is measured: latent MSE
against the recorded frames, the IoU of each entity's colour mask near its
skeleton, and the cube centroid error. Eight val clips, 40 generated frames, step
20,000 of each run:

| stage 2 | latent MSE | robot IoU | hand IoU | cube IoU | cube error (px) |
|---|---|---|---|---|---|
| action token only | 0.132 | 0.78 | 0.51 | 0.50 | 18.6 |
| + skeleton map (4x4) | 0.093 | 0.89 | 0.81 | 0.83 | 1.9 |
| + fine skeleton map | 0.095 | 0.88 | 0.79 | 0.80 | 2.6 |

**Full model on the cube task** (stage 1 `s1p` step 40,000 + fine-map stage 2).
Errors are of stage 1's predicted states against the tracked labels:

* replay of recorded actions, three val clips, 40 generated frames: robot 0.56 cm,
  hand 0.94 cm, cube 1.77 cm;
* keyboard, 15 cm commanded per axis: robot 14.9 / 14.6 cm (x / y), hand
  15.4 / 14.9 cm, with 0.5–1.4 cm of travel on the agent not being driven.

`weaver/wm/state_probe.py` (trained by `tools/train_state_probe.py`) is an optional
frozen network that reads the states back from stage 2's clean-frame estimate and
adds a loss against the skeleton it was asked to draw (`model.state_probe`,
`model.loss_scale.probe`). It is off by default and not used in the numbers above.

---

## Eggplant task

`play_hri_eggplant_bucket_robot_human_{1..12}_eef`: the robot carries an eggplant
and the person holds the bucket it goes into. Twelve 10-minute recordings, cut
into 168 train and 12 val clips of 40 s (the last minute of each recording is
val). The pipeline is the cube task's, with three differences:

* **No tracked object.** The state is the two agents only: a **14-D state** and a
  **14-D action** (`layout.json`: `{"point_dim": 2, "cube": false}`).
  `weaver/hri_layout.py` drops the cube slot, and the tools that report a cube
  error skip it.
* **The hand's actions come from the cube task's inverse-dynamics model**; no
  robot-only eggplant recordings are needed for it.
* **`HAND_OPENING=shift`** when tagging and building annotations: the hand's
  opening is shifted so its holding width matches the gripper's, without the
  stretch onto the gripper's stroke used for the cube (the hand's grip is
  constant in this task).

```bash
export HAND_OPENING=shift
REPO_PREFIX=play_hri_eggplant_bucket_robot_human_ TAG_PREFIX=egghr bash tools/run_phase1.sh 1 2 3 4 5 6 7 8 9 10 11 12
for n in $(seq 1 12); do
  .venv/bin/python tools/tag_hand_actions.py --hand data/hand_tracks/dsegghr$n.npz --out data/hand_actions/dsegghr$n.npz
done
OUT=data/weaver_hri_eggplant REPO_PREFIX=play_hri_eggplant_bucket_robot_human_ TAG_PREFIX=egghr \
  TASK="put eggplant in bucket" VAL="12" BASE_OFFSET=20000 bash tools/run_phase2.sh 1 2 3 4 5 6 7 8 9 10 11 12
.venv/bin/python tools/resplit_tail.py --src data/weaver_hri_eggplant --out data/weaver_hri_eggplant_v3
.venv/bin/python tools/write_control_files.py --data-root data/weaver_hri_eggplant_v3
.venv/bin/python tools/add_opening.py --point-dim 2 --src data/weaver_hri_eggplant_v3 --out data/weaver_hri_eggplant_v3p
.venv/bin/python tools/compute_norm_stats_hri.py --data-root data/weaver_hri_eggplant_v3p \
    --out data/weaver_hri_eggplant_v3p/norm_stats_cmd.json
```

**Training.** Stage 1 is the states-only WEAVER for 40,000 steps
(`dataset.n_states=14 dataset.n_actions=14 model.states_only=True
model.loss_scale.states=1.0`, `N_OBJECTS=0`); `tools/precompute_stage1.py` then
writes its predictions for both splits. Stage 2 is the fine skeleton map above with
six points (`dataset.n_states=14`, the eggplant dataset's `skel_map.json`), LoRA
rank 128.

**Results so far.** Stage 2 was stopped at step 17,000 of 20,000; the numbers are
from that checkpoint, measured as for the cube task:

* replay, three val clips, 40 generated frames: robot 0.67 cm, hand 0.57 cm;
* keyboard, 15 cm commanded: robot 15.9 / 15.0 cm (x / y); hand 14.2 cm in x, and
  8.4 cm of the 8.8 cm its y command is limited to; 0.9–2.0 cm of travel on the
  agent not being driven;
* the hand's open/close key has no visible effect yet.

---

## Changes to the upstream repo

| file | change |
|---|---|
| `weaver/datasets/droid.py` | use `states`/`actions` from the annotation when present; reward handling split into `_preprocess_rewards` |
| `weaver/finetune.py` | shape-filtered checkpoint load, LoRA flags, EMA rebuild, `n_states`/`n_actions` no longer inherited |
| `weaver/generate_views.py` | load through `load_finetuned`, which rebuilds the LoRA wrappers |
| `weaver/wm/model.py` | auxiliary object-position head and its masked loss |
| `weaver/utils/tools.py` | trainable-only checkpoints; EMA moved back to the model's device on resume |
| `weaver/finetune_utils.py` | *new* — filtered loading, LoRA, EMA rebuild |
| `weaver/wm/streaming.py` | *new* — `StreamingRollout` |
| `weaver/interactive.py`, `weaver/interactive_web.py` | *new* — keyboard demo, pygame and browser |
| `tests/test_streaming.py` | *new* — index bookkeeping of `StreamingRollout` against a stub model |
| `tools/`, `scripts/*_local.sh` | *new* — the data pipeline, diagnostics and single-GPU launchers |
| `weaver/hri_layout.py` | *new* — 2-D/3-D state and action layout read from `layout.json` |
| `weaver/wm/model.py` (cube) | `states_only` stage-1 mode, `skel_cond` stage-2 mode, per-channel opening normalisation, invalid-state masking |
| `weaver/wm/model.py` (stage 2) | `skel_map` / `skel_map_fine` skeleton map, state constraints during sampling, optional state-probe loss |
| `weaver/wm/constraints.py` | *new* — `HoldDims` and `Relation` constraints on the generated states |
| `weaver/wm/state_probe.py` | *new* — frozen network reading states from a latent frame |
| `weaver/finetune.py` | `--init_from`: start a run from another finetune's weights |

Everything else, including `generate_videos_full_memory`, is untouched: it is
what evaluation runs on, and the streaming path is additive rather than a
refactor of it.

---

## Known limits

- **Fixed: the keyboard demo used to drag the robot toward the dataset's mean
  pose.** `StreamingRollout.step()` left the action in the last slot of each
  chunk at zero. The batch rollout that evaluation uses has the real next
  action there, which is why replay looked fine and the keyboard did not. The
  model reads a frame's own slot when it generates that frame, and a zero in
  normalised commanded-pose space is an order to go to the mean pose, so the
  8th frame of every chunk jumped 4-5 cm toward it and then became the next
  chunk's history. The slot now repeats the last action. On the step-45,000
  checkpoint, seed 9000, 96 frames:

  | | before | after |
  |---|---|---|
  | robot travel with no key held | 6.5 cm | 0.4 cm |
  | robot +x, fraction of command followed | 0.67 | 0.99 |
  | robot +y, fraction of command followed | 0.81 | 0.97 |
  | replayed commands, mean error of predicted origin (48 frames) | 1.6 cm | 0.4 cm |

  These are the predicted state, not pixels. EMA versus raw weights made no
  difference to any of it.
- **The demos do not apply the rig's rest offset.** At rest the recorded robot
  command sits about 0.6 cm below the observed origin with the jaws about 1 cm
  wider. `tools/test_action_following.py` adds that offset; the two demos do
  not, and its effect has not been measured since the fix above.
- **One hour of data, one task, one scene.** Long rollouts will drift; the
  demo is meant for the few-second horizon.
- **Domain gap.** The pretrained model saw Franka arms in DROID scenes; the
  Trossen arm's appearance has to be learned almost from scratch by 34 M
  adapter parameters.
- **The hand track is a reconstruction, not ground truth.** 70-89% of frames per
  episode have all three points measured; the rest is interpolation.
  `hand_valid` is kept in every annotation for anyone who wants to mask the
  loss on it.
- **Only one hand is tracked.** In stretches where the person uses both hands,
  `pick_hand` takes the largest box in the region of interest, which can
  alternate between them. The position-continuity test removes those frames
  rather than following the wrong hand, so they become gaps. Carrying *every*
  detection through to `extract_hand_tracks.py` and tracking by continuity from
  the start would do better; it would cost a full re-run of Phase 1.
- **A fingertip's depth is harder to read than a wrist's.** The patch median can
  catch the grasped object instead; a reading more than 20 cm from the wrist's
  falls back to the wrist's depth, which costs at most the hand's own depth
  extent under this top-down camera.
