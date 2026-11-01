#!/usr/bin/env bash
# The cube collection end to end: raw episodes -> hand tracks -> IDM-tagged hand
# actions -> WEAVER dataset -> cube in the state -> planar layout with openings
# -> two-stage training and evaluation (tools/run_two_stage.sh).
#
# Each step is skipped when its output exists, so a failed run resumes where it
# stopped.  Needs .venv, .venv-wilor and checkpoints/WEAVER (see README_HRI.md).
#
#   bash tools/run_cube_pipeline.sh                  # everything; ~1 day on one 16 GB GPU
#   STOP_AFTER=data bash tools/run_cube_pipeline.sh  # just build data/weaver_hri_cube_v3p
#   TAG=s1q bash tools/run_cube_pipeline.sh          # train under another run name
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
HR=(1 2 3 4 5 6 7 8 9)          # LeeHakHo/play_hri_cube_hr_N_eef: human + robot, hand tracked
ROBOT=(1 2 3)                   # LeeHakHo/play_hri_cube_robot_N_eef: robot alone, for the IDM
VAL_EPISODE=9                   # whole episode held out in the first split; the tail split replaces it
V1=data/weaver_hri_cube; V3=${V1}_v3; V3C=${V1}_v3c; V3P=${V1}_v3p
TAG=${TAG:-s1p}
log() { echo "== $* $(date '+%m-%d %T')"; }

# 1. hand tracks: cam_high -> WiLoR -> depth-lifted wrist/thumb/index in the base frame
need=(); for n in "${HR[@]}"; do [ -f data/hand_tracks/dscubehr$n.npz ] || need+=($n); done
if [ ${#need[@]} -gt 0 ]; then
    log "phase 1: hand tracks for ${need[*]}"
    REPO_PREFIX=play_hri_cube_hr_ TAG_PREFIX=cubehr bash tools/run_phase1.sh "${need[@]}"
fi

# 2. inverse dynamics: robot-only episodes pair observed with commanded points;
#    the trained IDM then tags the hand track with a commanded pose
for n in "${ROBOT[@]}"; do
    [ -f data/idm/cube_robot_$n.npz ] || { log "IDM sample cube_robot_$n"
        $PY tools/build_idm_dataset.py --repo LeeHakHo/play_hri_cube_robot_${n}_eef --name cube_robot_$n; }
done
[ -f runs/idm/idm_skel/best.pt ] || { log "train IDM idm_skel"; $PY tools/train_idm.py --exp idm_skel --no-images; }
for n in "${HR[@]}"; do
    [ -f data/hand_actions/dscubehr$n.npz ] || { log "tag hand actions dscubehr$n"
        $PY tools/tag_hand_actions.py --hand data/hand_tracks/dscubehr$n.npz --out data/hand_actions/dscubehr$n.npz; }
done

# 3. WEAVER dataset (videos + SD3 latents + annotations); cube positions need the
#    videos, so they come after and the annotations are rewritten with them
phase2() { OUT=$V1 REPO_PREFIX=play_hri_cube_hr_ TAG_PREFIX=cubehr TASK="grasp cube" \
           VAL=$VAL_EPISODE BASE_OFFSET=10000 bash tools/run_phase2.sh "${HR[@]}"; }
[ -f $V1/norm_stats_cmd.json ] || { log "phase 2: $V1"; phase2; }
need=(); for n in "${HR[@]}"; do [ -f data/object_tracks/dscubehr$n.npz ] || need+=($n); done
for n in "${need[@]}"; do
    split=train; [ "$n" = "$VAL_EPISODE" ] && split=val
    log "object tracks dscubehr$n"
    $PY tools/extract_object_tracks.py --repo LeeHakHo/play_hri_cube_hr_${n}_eef \
        --hand data/hand_tracks/dscubehr$n.npz --video-dir $V1/videos/$split \
        --episode-base $((10000 + n * 1000)) --objects cube --out data/object_tracks/dscubehr$n.npz
done
[ ${#need[@]} -eq 0 ] || { log "phase 2 again: annotations with the cube"; phase2; }

# 4. tail-minute val split -> cube appended to the state -> demo control files
#    -> planar (x, y) layout with each agent's opening as its own channel
stats() { $PY tools/compute_norm_stats_hri.py --data-root $1 --out $1/norm_stats_cmd.json; }
[ -d $V3 ]  || { log "resplit_tail -> $V3";        $PY tools/resplit_tail.py --src $V1 --out $V3; stats $V3; }
[ -d $V3C ] || { log "add_cube_to_state -> $V3C"; $PY tools/add_cube_to_state.py --src $V3 --out $V3C; stats $V3C; }
[ -f $V3C/control_limits.json ] || { log "control files"; $PY tools/write_control_files.py --data-root $V3C; }
[ -d $V3P ] || { log "add_opening (planar) -> $V3P"; $PY tools/add_opening.py --point-dim 2 --src $V3C --out $V3P; stats $V3P; }
log "dataset ready: $V3P ($(ls $V3P/annotation_rewards/train | wc -l) train, $(ls $V3P/annotation_rewards/val | wc -l) val)"
[ "${STOP_AFTER:-}" = data ] && exit 0

# 5. stage 1 (states-only WEAVER) -> post-hoc checkpoint selection -> decoder -> stage-2 WEAVER -> rollouts
log "two-stage training and evaluation, TAG=$TAG"
mkdir -p runs/weaver_cube_$TAG
DATA=$V3P TAG=$TAG bash tools/run_two_stage.sh 2>&1 | tee runs/weaver_cube_$TAG/pipeline.log
