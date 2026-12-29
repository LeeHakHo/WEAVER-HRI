#!/usr/bin/env bash
# Run scripts/js2/<task>.sh on JS2 from the repo root; each task logs to results/<task>/run.log:
#   tmux new -d -s <task> "source /workspace/env.sh && cd /workspace/WEAVER-HRI && bash scripts/js2/run.sh <task>"
# The HF mirror's layout: the stage-1 checkpoint is flat in runs/weaver_cube_s1p, and both configs carry another
# machine's absolute paths, so every tool gets path overrides through XARGS (read by scripts/js2/_paths.sh).
set -euo pipefail
D=$PWD/data/weaver_hri_cube_v3p
P="dataset.path=$D dataset.norm_stats_path=$D/norm_stats_cmd.json pretrained_dir=$PWD/checkpoints/WEAVER"
export S1=runs/weaver_cube_s1p S1_NAME=checkpoint40000.pt
# S1_OVERRIDES: extra stage-1 config overrides, e.g. S1_OVERRIDES=eval_bootstrap=8 bash scripts/js2/run.sh D1-demo
export XARGS="--device cuda --overrides ${S1_OVERRIDES:-} $P --s2-overrides $P model.skel_map=$D/skel_map.json"
for t in "$@"; do
    mkdir -p "results/$t"
    bash "scripts/js2/$t.sh" 2>&1 | grep --line-buffered -v "objc\[\|Warning\|warn(\|UNEXPECTED\|^---\|^Key \|Notes:\|can be ignored" \
        | tee "results/$t/run.log"
done
