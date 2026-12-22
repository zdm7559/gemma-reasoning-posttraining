#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -z "${GEMMA_RL_DETACHED:-}" && " $* " != *" --help "* ]]; then
    exec scripts/rlvr/launch/detached.sh exp3_group scripts/rlvr/launch/exp3_group.sh "$@"
fi
py="${GEMMA_RL_PYTHON:-python3}"
if [[ " $* " == *" --help "* ]]; then exec "$py" -sBu scripts/rlvr/run.py --help; fi
lr="${BEST_LR:-$("$py" -sB scripts/rlvr/evaluation/select_best.py exp1)}"
mode="${BEST_MODE:-$("$py" -sB scripts/rlvr/evaluation/select_best.py exp2)}"
exec "$py" -sBu scripts/rlvr/run.py --vllm_kv_cache_dtype fp8 --compact_graph --max_num_seqs 48 --gpu_memory_utilization 0.95 --balance_eval --run exp3_g8 --rounds 20 --lr "$lr" --overlong_mode "$mode" --group_size 8 --target_valid_groups 8 --sampling_order_mode preset_order "$@"
