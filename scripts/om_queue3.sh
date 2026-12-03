#!/usr/bin/env bash
# Resume of om_queue2.sh after the machine stopped on 2026-11-30 (no failure: processes ended mid-run).
# Same commands and arguments as queue 2's unfinished items; finished captions and probes are skipped, so the
# outputs equal those of an uninterrupted run (caption batches stay aligned: 176 done = 22 batches of 8).
set -uo pipefail
cd "$(dirname "$0")/.."
L=outputs/omission/logs
PY=.venv/Scripts/python.exe
step() { echo "=== $(date '+%F %T') $*"; }

lane_a() {
  for m in llava:pad qwen7b:base qwen7b:high internvl:low internvl:base; do
    step "captions $m"
    $PY -u scripts/om_captions.py --model ${m%%:*} --config ${m##*:} >> $L/captions_${m%%:*}_${m##*:}.log 2>&1 \
      || { step "FAILED captions $m"; return 1; }
  done
  step "lane A complete"
}
lane_b() {
  step "probes internvl/base --resident-gib 0 --chunk-tokens 100000"
  $PY -u scripts/om_probes.py --model internvl --config base --resident-gib 0 --chunk-tokens 100000 \
    >> $L/probes_internvl_base.log 2>&1 || { step "FAILED probes internvl/base"; return 1; }
  step "lane B complete"
}
lane_a >> $L/queue3_lane_a.log 2>&1 &
A=$!
lane_b >> $L/queue3_lane_b.log 2>&1 &
B=$!
ra=0; rb=0
wait $A || ra=$?
wait $B || rb=$?
if [ $ra -ne 0 ] || [ $rb -ne 0 ]; then echo "QUEUE3_FAILED lane A=$ra lane B=$rb" >> $L/queue3.log; exit 1; fi
echo "QUEUE3_COMPLETE $(date '+%F %T')" >> $L/queue3.log
