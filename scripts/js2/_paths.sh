# Shared paths for scripts/js2/*.sh; run from the repo root. Override any of them in the environment.
PY=${PY:-.venv/bin/python}
S1=${S1:-runs/weaver_cube_s1p/logs/chkpts_hri}
S1_NAME=${S1_NAME:-checkpoint40000.pt}
S2=${S2:-runs/weaver_cube_s1p_s2map_fine/logs/chkpts_hri}
S2_NAME=${S2_NAME:-checkpoint20000.pt}
for f in "$S1/$S1_NAME" "$S2/$S2_NAME"; do
    [ -f "$f" ] || { echo "missing $f: set S1/S2 (see ls runs/)" >&2; exit 1; }
done
# XARGS: extra flags for every tool call, set by scripts/js2/run.sh:
#   --device cuda --overrides <stage-1 paths> --s2-overrides <stage-2 paths>
read -ra X <<< "${XARGS:-}"
X1=()                                    # X up to --s2-overrides, for tools without a stage 2
for a in ${X[@]+"${X[@]}"}; do [ "$a" = --s2-overrides ] && break; X1+=("$a"); done
if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv; fi
