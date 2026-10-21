#!/bin/bash
# Stage 1 -> best checkpoint -> stage-2 renderers -> evaluation.
#
#   DATA=data/weaver_hri_cube_v3p TAG=s1p bash tools/run_two_stage.sh
#
#   DATA      dataset root (layout.json + norm stats give state/action sizes)
#   TAG       names runs/weaver_cube_$TAG[_s2], data/$TAG, data/viz/${TAG}_*
#   TRAIN_S1  1: train stage 1; 0: wait for a running stage-1 job
#   S1_STEPS / S2_STEPS  training steps (45000 / 20000)
#   RUN_S2    1: also train and evaluate stage-2 WEAVER; 0: stop after the decoder
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
: "${DATA:?set DATA}" "${TAG:?set TAG}"
TRAIN_S1=${TRAIN_S1:-1}; S1_STEPS=${S1_STEPS:-45000}; S2_STEPS=${S2_STEPS:-20000}; RUN_S2=${RUN_S2:-1}
E1=weaver_cube_$TAG; E2=weaver_cube_${TAG}_s2
S1=runs/$E1/logs/chkpts_hri; S2=runs/$E2/logs/chkpts_hri
L=runs/$E1; P=data/$TAG
mkdir -p $L
log() { echo "== $* $(date '+%m-%d %T')"; }
read N_STATES N_ACTIONS < <($PY -c "import json;n=json.load(open('$DATA/norm_stats_cmd.json'))['norm_stats'];print(len(n['state']['mean']),len(n['actions']['mean']))")
log "data $DATA: $N_STATES-D state, $N_ACTIONS-D action, $(cat $DATA/layout.json 2>/dev/null || echo 3-D)"

# 1. stage 1
if [ "$TRAIN_S1" = 1 ]; then
  log "stage-1 training $E1 ($S1_STEPS steps)"
  DATASET_PATH=$PWD/$DATA EXP_NAME=$E1 N_OBJECTS=0 DIAG_FREQ=0 TRAIN_STEPS=$S1_STEPS \
    EXTRA_OVERRIDES="dataset.n_states=$N_STATES dataset.n_actions=$N_ACTIONS model.states_only=True model.loss_scale.states=1.0" \
    bash scripts/finetune_local.sh > $L/train.log 2>&1 || log "   stage-1 training exited non-zero"
else
  while pgrep -f "weaver.finetune.*${E1}( |$)" > /dev/null; do sleep 60; done
fi
[ -f $S1/checkpoint$S1_STEPS.pt ] || { log "stage 1 did not reach $S1_STEPS steps; stopping"; exit 1; }
log "stage 1 done"

# 2. post-hoc val; pick the checkpoint with the lowest mean point/opening error
CKS=$(seq 20000 5000 $S1_STEPS)
for ck in $CKS; do
  log "val ckpt $ck"
  $PY tools/precompute_stage1.py --checkpoint $S1 --checkpoint-name checkpoint$ck.pt --splits val \
      --out $P/val_ckpt/$ck > $L/val_ckpt_$ck.log 2>&1 || log "   val ckpt $ck FAILED"
done
$PY - "$DATA" "$P" "$L/best_ckpt.txt" $CKS > $L/posthoc_val.txt 2>&1 <<'EOF' || log "   posthoc summary FAILED"
import glob, sys, numpy as np
from weaver.hri_layout import Layout
data, P, out, cks = sys.argv[1], sys.argv[2], sys.argv[3], [int(c) for c in sys.argv[4:]]
L = Layout.load(data)
n_val = len(glob.glob(f"{data}/annotation_rewards/val/*.json"))
def err(d):
    e = d["pred"] - d["gt"]
    pts = np.linalg.norm(L.points(e, 7), axis=-1) * 100                  # 6 agent points + cube
    opn = np.abs(e[..., L.n_pose + L.d:L.n_pose + L.d + 2]) * 100        # opening channels
    pt_open = np.stack([np.abs(L.opening(d["pred"], a) - L.opening(d["gt"], a)) for a in L.agents], -1) * 100
    score = np.concatenate([pts, opn], -1).mean()
    return (pts[..., :3].mean(), pts[..., 3:6].mean(), pts[..., 6].mean(), opn[..., 0].mean(), opn[..., 1].mean(),
            pt_open[..., 0].mean(), pt_open[..., 1].mean(), score)
print(f"point_dim {L.d}")
print("ckpt   robot  hand   cube   r_open h_open  r_open(pts) h_open(pts)  score   (val, cm)")
scores = {}
for ck in cks:
    fs = sorted(glob.glob(f"{P}/val_ckpt/{ck}/val/*.npz"))
    if fs and len(fs) == n_val:
        m = np.mean([err(np.load(f)) for f in fs], 0)
        scores[ck] = m[-1]
        print("%5d  " % ck + "  ".join("%5.2f" % v for v in m))
best = min(sorted(scores, reverse=True), key=lambda c: scores[c])
print(f"selected: {best}")
open(out, "w").write(f"{best}\n")
EOF
BEST=$(cat $L/best_ckpt.txt 2>/dev/null || echo $S1_STEPS)
CK=checkpoint$BEST.pt
PREDS=$P/preds_$BEST
log "posthoc val -> $L/posthoc_val.txt; selected $BEST"

# 3. train predictions for the selected checkpoint
log "precompute train ($CK)"
$PY tools/precompute_stage1.py --checkpoint $S1 --checkpoint-name $CK --splits train --out $PREDS \
    > $L/precompute_$BEST.log 2>&1 || { log "precompute FAILED; stopping"; exit 1; }
ln -sfn $PWD/$P/val_ckpt/$BEST/val $PREDS/val

# 4. stage 1 alone, then the small decoder
for i in 0 4 8; do
  log "s1 rollout real $i"
  $PY tools/two_stage_rollout.py --checkpoint $S1 --checkpoint-name $CK --frames real --traj-index $i \
      > $L/rollout_real_$i.log 2>&1 || log "   FAILED"
done
DEC=runs/decoder/dec_${TAG}_$BEST/best.pt
log "small decoder dec_${TAG}_$BEST"
$PY tools/train_skel_decoder.py --exp dec_${TAG}_$BEST --data-root $DATA --preds $PREDS \
    --n-scalars 2 > $L/decoder.log 2>&1 || log "   decoder FAILED"
if [ -f $DEC ]; then
  for i in 0 4 8; do
    log "two-stage (small decoder) $i"
    $PY tools/two_stage_rollout.py --checkpoint $S1 --checkpoint-name $CK --decoder $DEC --traj-index $i \
        --out data/viz/${TAG}_dec_$i.mp4 > $L/rollout_dec_$i.log 2>&1 || log "   FAILED"
  done
  log "keyboard grid (small decoder)"
  $PY tools/two_stage_keyboard.py --checkpoint $S1 --checkpoint-name $CK --decoder $DEC --split train \
      --traj-index 0 --grid --grid-chunks 10 8 --scale 1.5 --out data/viz/${TAG}_grid_dec.mp4 \
      > $L/grid_dec.log 2>&1 || log "   FAILED"
fi

# 5. stage-2 WEAVER on the predicted skeleton
[ "$RUN_S2" = 1 ] || { echo "ALL DONE (no stage-2 WEAVER) $(date '+%m-%d %T')"; exit 0; }
log "stage-2 WEAVER training $E2 ($S2_STEPS steps)"
mkdir -p runs/$E2
DATASET_PATH=$PWD/$DATA EXP_NAME=$E2 N_OBJECTS=0 DIAG_FREQ=0 TRAIN_STEPS=$S2_STEPS \
  EXTRA_OVERRIDES="dataset.n_states=$N_STATES dataset.n_actions=$N_ACTIONS model.skel_cond=True model.skel_drop_prob=0.0 model.skel_noise_max=0.0 model.loss_scale.states=0.0 dataset.skel_preds=$PWD/$PREDS" \
  bash scripts/finetune_local.sh > runs/$E2/train.log 2>&1 || log "   stage-2 training exited non-zero"
if [ -f $S2/checkpoint$S2_STEPS.pt ]; then
  for i in 0 4 8; do
    log "two-stage (WEAVER s2) $i"
    $PY tools/two_stage_rollout.py --checkpoint $S1 --checkpoint-name $CK --frames weaver --s2 $S2 \
        --s2-name checkpoint$S2_STEPS.pt --traj-index $i --out data/viz/${TAG}_s2_$i.mp4 \
        > $L/rollout_s2_$i.log 2>&1 || log "   FAILED"
  done
  log "keyboard grid (WEAVER s2)"
  $PY tools/two_stage_keyboard.py --checkpoint $S1 --checkpoint-name $CK --s2 $S2 --s2-name checkpoint$S2_STEPS.pt \
      --split train --traj-index 0 --grid --grid-chunks 10 8 --scale 1.5 --out data/viz/${TAG}_grid_s2.mp4 \
      > $L/grid_s2.log 2>&1 || log "   FAILED"
else
  log "stage 2 did not reach $S2_STEPS steps; its evaluations skipped"
fi
echo "ALL DONE $(date '+%m-%d %T')"
