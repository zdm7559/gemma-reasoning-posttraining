#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -z "${GEMMA_RL_DETACHED:-}" && " $* " != *" --help "* ]]; then
    exec scripts/rlvr/launch/detached.sh exp1_lr scripts/rlvr/launch/exp1_lr.sh "$@"
fi
py="${GEMMA_RL_PYTHON:-python3}"
for lr in 3e-6 5e-6 1e-5; do
  # Resume with the frozen CLI value. run.py restores the actual cap from effective.json.
  seqs=48
  budget=0.95
  config="${GEMMA_RL_RUNS_ROOT:-runs/rlvr}/exp1_$lr/configs/config.json"
  if [[ -f "$config" ]]; then
    read -r seqs budget < <("$py" -sB -c 'import json, sys; cfg=json.load(open(sys.argv[1])); print(cfg["max_num_seqs"], cfg["gpu_memory_utilization"])' "$config")
  fi
  "$py" -sBu scripts/rlvr/run.py --vllm_kv_cache_dtype fp8 --compact_graph --max_num_seqs "$seqs" --gpu_memory_utilization "$budget" --balance_eval --run "exp1_$lr" --mode rl --rounds 20 --lr "$lr" --overlong_mode none --advantage_norm none --num_mini_batches 4 --ppo_epochs 1 "$@"
done
