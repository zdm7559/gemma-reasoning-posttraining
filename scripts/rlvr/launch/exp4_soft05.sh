#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -z "${GEMMA_RL_DETACHED:-}" && " $* " != *" --help "* ]]; then
    exec scripts/rlvr/launch/detached.sh exp4_soft05_g4_40r scripts/rlvr/launch/exp4_soft05.sh "$@"
fi
export GEMMA_RL_WAIT_FREE=1
py="${GEMMA_RL_PYTHON:-python3}"
exec "$py" -sBu scripts/rlvr/run.py \
    --run exp4_soft05_g4_40r --rounds 40 --eval_rounds 20 30 40 \
    --seed 42 --start_cursor 1039 --lr 3e-6 --warmup_steps 10 \
    --overlong_mode soft --overlong_buffer_len 2048 --overlong_penalty_factor 0.5 \
    --group_size 4 --target_valid_groups 16 --sampling_order_mode preset_order \
    --num_mini_batches 4 --ppo_epochs 1 --old_logp_batch_size 1 \
    --vllm_kv_cache_dtype fp8 --compact_graph --balance_eval \
    --max_num_seqs 48 --gpu_memory_utilization 0.95 "$@"
