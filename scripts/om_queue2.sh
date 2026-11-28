#!/usr/bin/env bash
# GPU queue after all captures. Resumable (finished probes and captions are skipped); a failure stops its lane.
#   1. caption smoke tests;
#   2. probes whose train tokens fit on the GPU (resident, fast): earlier configs, all stages; small configs, E;
#   3. two lanes in parallel:
#      A (compute-bound, holds a model): int8 quantisation control, then captions for every captioned config;
#      B (I/O-bound, ~3 GB of GPU): probes that stream large token stores from pinned memory.
# Chunk size changes only the summation order of the probe objective.
set -euo pipefail
cd "$(dirname "$0")/.."
L=outputs/omission/logs
PY=.venv/Scripts/python.exe
step() { echo "=== $(date '+%F %T') $*"; }
probe() {  # model config [extra args...]
  local m=$1 c=$2; shift 2
  step "probes $m/$c $*"; $PY -u scripts/om_probes.py --model $m --config $c "$@" >> $L/probes_${m}_${c}.log 2>&1
}

for m in llava:base qwen:high internvl:base; do
  step "caption smoke $m"; $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:} --limit 8 --batch 4 --output-root outputs/omission_smoke > $L/smoke_captions_${m%%:*}.log 2>&1
done

R=(--chunk-tokens 200000)  # resident tokens (<= 9 GiB) + a 3.3 GB fp32 chunk stay within 16 GB
probe llava base "${R[@]}"
probe qwen base "${R[@]}"
probe qwen7b base "${R[@]}"
probe qwen half --stages E "${R[@]}"
probe qwen7b half --stages E "${R[@]}"
probe internvl low --stages E "${R[@]}"

lane_a() {
  step "int8 control"; $PY -u scripts/om_run.py --model qwen3b_int8 --config base --splits dev test dashb --margins-only > $L/qwen3b_int8_base.log 2>&1
  for m in qwen:base qwen:high llava:base llava:pad qwen7b:base qwen7b:high internvl:low internvl:base; do
    step "captions $m"; $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:} > $L/captions_${m%%:*}_${m##*:}.log 2>&1
  done
  step "lane A complete"
}
lane_b() {
  local S=(--resident-gib 0 --chunk-tokens 100000)
  probe qwen high --stages E "${S[@]}"
  probe qwen7b high --stages E "${S[@]}"
  probe internvl base "${S[@]}"
  step "lane B complete"
}
lane_a > $L/queue2_lane_a.log 2>&1 &
A=$!
lane_b > $L/queue2_lane_b.log 2>&1 &
B=$!
ra=0; rb=0
wait $A || ra=$?
wait $B || rb=$?
if [ $ra -ne 0 ] || [ $rb -ne 0 ]; then echo "QUEUE2_FAILED lane A=$ra lane B=$rb"; exit 1; fi
echo QUEUE2_COMPLETE
