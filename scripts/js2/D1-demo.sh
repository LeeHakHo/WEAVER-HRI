#!/usr/bin/env bash
# D1 live: the browser demo on 127.0.0.1:8420 of the instance; reach it through an SSH tunnel
# (ssh -N -L 8420:localhost:8420 ...). Stop it with tmux kill-session.
set -euo pipefail
. scripts/js2/_paths.sh
mkdir -p results/D1
# Start picture: open hand, cube and open gripper in line (train clip 12007, frame 123). Hand and gripper both point
# at the cube (0.3 and 0.0 cm aside), so a push goes straight; from clip 13002 (hand 5.6 cm aside) the cube turned,
# hit a jaw and warped.
START=(--split train --traj-index 21 --seed-start 93)
$PY -u tools/two_stage_web.py --checkpoint "$S1" --checkpoint-name "$S1_NAME" --s2 "$S2" --s2-name "$S2_NAME" \
    --record-dir results/D1/recordings "${START[@]}" ${X[@]+"${X[@]}"} ${DEMO_ARGS:-} "$@"      # e.g. DEMO_ARGS="--gain 2"
