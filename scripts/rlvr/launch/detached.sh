#!/bin/bash
# Detached jobs have their own tmux server, no SSH PTY or external pipes.
set -euo pipefail
cd "$(dirname "$0")/../../.."
name="${1:?job name required}"
shift
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
logdir="${GEMMA_RL_RUNS_ROOT:-runs/rlvr}/logs"
mkdir -p "$logdir"
printf -v devices %q "${GEMMA_RL_TRAIN_GPUS:-0,1,2,3}"
printf -v job '%q ' "$@"
printf -v logfile '%q' "$logdir/$name.log"
tmux -L gemma4rl -f /dev/null new-session -d -s "$name" -c "$PWD" /bin/bash -c "GEMMA_RL_TRAIN_GPUS=$devices GEMMA_RL_DETACHED=1 $job </dev/null >>$logfile 2>&1"
tmux -L gemma4rl list-sessions
