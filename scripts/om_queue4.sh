#!/usr/bin/env bash
# Sequential GPU queue (one job at a time). Queue 3 ran captions and the InternVL probes side by side on the
# 16 GB GPU; the caption job died with "CUDA error: an illegal memory access" while VRAM was oversubscribed
# (15.5/16.3 GB). Its last batch was discarded (backup: llava/pad/captions_before_crash_208.jsonl.bak) and is
# regenerated here with the same batch alignment. Every step is resumable and its arguments are unchanged.
#   1. wait for the running InternVL probe process (queue 3, lane B), then finish its remaining probes;
#   2. L2-grid sensitivity for all four models;
#   3. the remaining captions.
set -uo pipefail
cd "$(dirname "$0")/.."
L=outputs/omission/logs
PY=.venv/Scripts/python.exe
WAIT_PID=${1:-}
step() { echo "=== $(date '+%F %T') $*"; }
run() {  # log command...
  local log=$1; shift
  "$@" >> "$L/$log" 2>&1 || { step "FAILED $*"; echo "QUEUE4_FAILED $(date '+%F %T')"; exit 1; }
}
if [ -n "$WAIT_PID" ]; then
  step "waiting for PID $WAIT_PID"
  while powershell -NoProfile -Command "if (Get-Process -Id $WAIT_PID -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"; do
    sleep 120
  done
fi
S=(--resident-gib 0 --chunk-tokens 100000)
step "probes internvl/base (resume)"
run probes_internvl_base.log $PY -u scripts/om_probes.py --model internvl --config base "${S[@]}"
step "sensitivity llava";    run sensitivity_llava.log    $PY -u scripts/om_sensitivity.py --model llava --chunk-tokens 200000
step "sensitivity qwen";     run sensitivity_qwen.log     $PY -u scripts/om_sensitivity.py --model qwen --chunk-tokens 200000
step "sensitivity qwen7b";   run sensitivity_qwen7b.log   $PY -u scripts/om_sensitivity.py --model qwen7b --chunk-tokens 200000
step "sensitivity internvl"; run sensitivity_internvl.log $PY -u scripts/om_sensitivity.py --model internvl "${S[@]}"
for m in llava:pad qwen7b:base qwen7b:high internvl:low internvl:base; do
  step "captions $m"
  run captions_${m%%:*}_${m##*:}.log $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:}
done
echo "QUEUE4_COMPLETE $(date '+%F %T')"
