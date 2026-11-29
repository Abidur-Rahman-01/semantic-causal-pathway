#!/usr/bin/env bash
# Rescore DASH-B for the int8 models with uncached forwards (om_run.UNCACHED_INT8), capture InternVL's
# probe-train split, then run queue 2. The earlier cached DASH-B stores are kept as <config>/dashb_cached.
set -euo pipefail
cd "$(dirname "$0")/.."
L=outputs/omission/logs
PY=.venv/Scripts/python.exe
run() {  # model config splits...
  local m=$1 c=$2; shift 2
  echo "=== $(date '+%F %T') start $m/$c $*"
  $PY -u scripts/om_run.py --model $m --config $c --splits "$@" > $L/${m}_${c}_$(echo "$@" | tr ' ' '_').log 2>&1
  echo "=== $(date '+%F %T') done  $m/$c $*"
}
run internvl base dashb
run internvl base probe_train
run internvl low dashb
run qwen7b base dashb
run qwen7b half dashb
run qwen7b high dashb
echo INT8_DASHB_COMPLETE
bash scripts/om_queue2.sh > $L/queue2.log 2>&1
tail -1 $L/queue2.log
