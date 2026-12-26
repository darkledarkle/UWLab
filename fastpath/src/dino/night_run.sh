#!/usr/bin/env bash
# Usage: DINO_DEVICE=cuda:0 bash fastpath/src/dino/night_run.sh LABEL OPTION [OPTION...]
# Run from the repository root on a card nothing else is using. DINO_CAPTURE must point at the scene_*.npz renders.
set -eo pipefail
label=$1; shift
out="$PWD/logs/probes/dino_night"
mkdir -p "$out"
source fastpath/run_env.sh >/dev/null 2>&1
source fastpath/src/dino/cache_recipe.sh "$out/cache${CACHE_SUFFIX:-}"
export PYTHONUNBUFFERED=1 DINO_PROBE_ROOT="$out"
python fastpath/bench/dino_night_score.py "$@" --device "${DINO_DEVICE:-cuda:0}" > "$out/$label.log" 2>&1
echo "exit $?" >> "$out/$label.log"
