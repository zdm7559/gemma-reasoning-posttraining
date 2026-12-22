#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -z "${GEMMA_RL_DETACHED:-}" && " $* " != *" --help "* ]]; then
    exec scripts/rlvr/launch/detached.sh exp2_overlong scripts/rlvr/launch/exp2_overlong.sh "$@"
fi
py="${GEMMA_RL_PYTHON:-python3}"
if [[ " $* " == *" --help "* ]]; then exec "$py" -sBu scripts/rlvr/run.py --help; fi
lr="${BEST_LR:-$("$py" -sB scripts/rlvr/evaluation/select_best.py exp1)}"
for mode in filter soft; do
  "$py" -sBu scripts/rlvr/run.py --vllm_kv_cache_dtype fp8 --compact_graph --max_num_seqs 48 --gpu_memory_utilization 0.95 --balance_eval --run "exp2_$mode" --rounds 20 --lr "$lr" --overlong_mode "$mode" --advantage_norm none "$@"
done
