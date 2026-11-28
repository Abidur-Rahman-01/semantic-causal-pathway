#!/usr/bin/env bash
# Sequential GPU queue for the omission-flow study. Each run is resumable; a failure stops the queue.
#   bash scripts/om_queue.sh [model:config ...]
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then
  RUNS=(llava:base qwen:base llava:pad llava:tiles qwen:half qwen:high qwen7b:base qwen7b:half qwen7b:high internvl:low internvl:base)
fi
for run in "${RUNS[@]}"; do
  model=${run%%:*}; config=${run##*:}
  echo "=== $(date '+%F %T') start $model/$config"
  .venv/Scripts/python.exe -u scripts/om_run.py --model "$model" --config "$config" > "outputs/omission/logs/${model}_${config}.log" 2>&1
  echo "=== $(date '+%F %T') done  $model/$config: $(grep -c 'chunk' outputs/omission/logs/${model}_${config}.log) chunks"
done
echo QUEUE_COMPLETE
