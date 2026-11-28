#!/usr/bin/env bash
# GPU queue after all captures: caption smoke, probes (earlier configs: all stages; others: E),
# the int8 quantisation control, then full captions. Resumable; a failure stops the queue.
set -euo pipefail
cd "$(dirname "$0")/.."
L=outputs/omission/logs
PY=.venv/Scripts/python.exe
step() { echo "=== $(date '+%F %T') $*"; }
for m in llava:base qwen:high internvl:base; do
  step "caption smoke $m"; $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:} --limit 8 --batch 4 --output-root outputs/omission_smoke > $L/smoke_captions_${m%%:*}.log 2>&1
done
for m in llava qwen qwen7b internvl; do
  step "probes $m/base"; $PY -u scripts/om_probes.py --model $m --config base > $L/probes_${m}_base.log 2>&1
done
step "int8 control"; $PY -u scripts/om_run.py --model qwen3b_int8 --config base --splits dev test dashb > $L/qwen3b_int8_base.log 2>&1
for m in llava:pad llava:tiles qwen:half qwen:high qwen7b:half qwen7b:high internvl:low; do
  step "probes $m E"; $PY -u scripts/om_probes.py --model ${m%%:*} --config ${m##*:} --stages E > $L/probes_${m%%:*}_${m##*:}.log 2>&1
done
for m in qwen:base qwen:high llava:base llava:pad qwen7b:base qwen7b:high internvl:low internvl:base; do
  step "captions $m"; $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:} > $L/captions_${m%%:*}_${m##*:}.log 2>&1
done
echo QUEUE2_COMPLETE
