#!/bin/bash
# Finetune WEAVER on a single 16 GB GPU: one process, LoRA on the transformer blocks
# (LORA_RANK), torch.compile off, reward and critic losses off.
#
#   bash scripts/finetune_local.sh
set -euo pipefail

cd "$(dirname "$0")/.."
WEAVER_DIR=$PWD
PY="$WEAVER_DIR/.venv/bin/python"

PRETRAINED_DIR=${PRETRAINED_DIR:-"$WEAVER_DIR/checkpoints/WEAVER"}
DATASET_PATH=${DATASET_PATH:-"$WEAVER_DIR/data/weaver_hri"}
EXP_NAME=${EXP_NAME:-weaver_hri}
FINETUNE_SUFFIX=${FINETUNE_SUFFIX:-hri}
TRAIN_STEPS=${TRAIN_STEPS:-20000}
BATCH_SIZE=${BATCH_SIZE:-2}
# Effective batch = BATCH_SIZE * GRAD_ACCUM.
GRAD_ACCUM=${GRAD_ACCUM:-4}
LORA_RANK=${LORA_RANK:-32}
# Learning-rate multiplier of the re-initialised state/action projections.
PROJ_LR_MULT=${PROJ_LR_MULT:-10}
# Top-down view only.
IMG_KEYS=${IMG_KEYS:-"['exterior_1_left']"}
LR=${LR:-3e-5}
# Objects predicted by an auxiliary head (never fed back in). 0 disables the head.
N_OBJECTS=${N_OBJECTS:-2}
OBJECT_LOSS_SCALE=${OBJECT_LOSS_SCALE:-0.1}
# 1: mask unmeasured hand points (annotation hand_point_valid) out of the state loss.
MASK_INVALID_HAND=${MASK_INVALID_HAND:-1}
N_WORKERS=${N_WORKERS:-4}
# Validation metrics and rollout clips every DIAG_FREQ steps.
DIAG_FREQ=${DIAG_FREQ:-4000}
CKPT_FREQ=${CKPT_FREQ:-1000}
USE_WANDB=${USE_WANDB:-False}
# Offline by default; `wandb sync <run-dir>` uploads the history later.
export WANDB_MODE=${WANDB_MODE:-offline}
WANDB_PROJECT=${WANDB_PROJECT:-weaver-hri}
WANDB_ENTITY=${WANDB_ENTITY:-None}
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}

export PYTHONPATH="$WEAVER_DIR:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONUNBUFFERED=1

echo "pretrained : $PRETRAINED_DIR"
echo "dataset    : $DATASET_PATH"
echo "lora rank  : $LORA_RANK"
echo "batch/accum: $BATCH_SIZE / $GRAD_ACCUM"
echo "steps      : $TRAIN_STEPS"
echo "cameras    : $IMG_KEYS"
echo "proj lr x  : $PROJ_LR_MULT"
echo "diagnostics: every $DIAG_FREQ steps   checkpoints: every $CKPT_FREQ"
echo "wandb      : $USE_WANDB ${USE_WANDB:+($WANDB_PROJECT)}"

# -u: unbuffered step logs when stdout is redirected to a file.
exec "$PY" -u -m weaver.finetune \
  --mode defaults \
  --pretrained_dir "$PRETRAINED_DIR" \
  --finetune_suffix "$FINETUNE_SUFFIX" \
  --lora_rank "$LORA_RANK" \
  --projection_lr_mult "$PROJ_LR_MULT" \
  $([ "$MASK_INVALID_HAND" = 1 ] && echo --mask_invalid_states) \
  ${INIT_FROM:+--init_from "$INIT_FROM"} \
  scratch_dir="$WEAVER_DIR/runs/${EXP_NAME}" \
  exp_name="$EXP_NAME" \
  use_wandb=$USE_WANDB \
  wandb.project="$WANDB_PROJECT" \
  wandb.entity=$WANDB_ENTITY \
  use_compile=False \
  use_activation_checkpointing=True \
  save_model=True \
  ckpt_freq=$CKPT_FREQ \
  valid_log_freq=$DIAG_FREQ \
  video_log_freq=$DIAG_FREQ \
  log_freq=${LOG_FREQ:-10} \
  dataset.name=DROID \
  dataset.path="$DATASET_PATH" \
  dataset.img_keys="$IMG_KEYS" \
  dataset.n_states=18 \
  dataset.n_actions=18 \
  dataset.relabel_actions=False \
  dataset.normalize=True \
  dataset.norm_stats_path="$DATASET_PATH/norm_stats_cmd.json" \
  dataset.n_workers="$N_WORKERS" \
  model.rm_loss_coeff=0.0 \
  model.critic_loss_coeff=0.0 \
  model.n_objects=$N_OBJECTS \
  model.loss_scale.objects=$OBJECT_LOSS_SCALE \
  finetune_cfg.batch_size="$BATCH_SIZE" \
  finetune_cfg.gradient_accumulation_steps="$GRAD_ACCUM" \
  finetune_cfg.max_steps="$TRAIN_STEPS" \
  finetune_cfg.max_lr="$LR" \
  finetune_cfg.min_lr="$LR" \
  $EXTRA_OVERRIDES
