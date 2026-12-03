#!/usr/bin/env bash
# Final CPU pass, run after every GPU job (om_queue4.sh) has finished. Regenerates every analysis, table and
# figure from the saved stores, so no number in the paper comes from an earlier partial run:
#   1. unit tests;
#   2. token geometry recomputed from scratch and required to match the stores the analyses used, byte for byte;
#   3. read-back follow-ups, R1-R5 for all four models, caption metrics, report, figures, LaTeX tables.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=outputs/omission/logs
G=outputs/omission/geometry
step() { echo "=== $(date '+%F %T') $*"; }
export CUDA_VISIBLE_DEVICES=

step "unit tests"; $PY -m unittest tests.test_omission

step "geometry from scratch"
rm -rf $G.before_rerun && cp -r $G $G.before_rerun  # kept until the comparison passes
sha256sum $G/*.json > $L/geometry_sha256_before.txt
$PY -u scripts/om_geometry.py > $L/geometry_rerun.log 2>&1
sha256sum $G/*.json > $L/geometry_sha256_after.txt
if ! diff -q $L/geometry_sha256_before.txt $L/geometry_sha256_after.txt; then
  echo "geometry changed on recomputation; originals kept in $G.before_rerun"; exit 1
fi
rm -rf $G.before_rerun
echo "geometry reproduces byte for byte"

step "follow-ups"; $PY -u scripts/om_followups.py > $L/followups.log 2>&1
for m in llava qwen qwen7b internvl; do
  step "analyze $m"; $PY -u scripts/om_analyze.py --model $m > $L/analyze_$m.log 2>&1
done
step "caption metrics"; $PY -u scripts/om_captions_eval.py > $L/captions_eval.log 2>&1
step "report";  $PY -u scripts/om_report.py > $L/report.log 2>&1
step "tables";  $PY -u scripts/om_tables.py > $L/tables.log 2>&1
step "figures to paper"; mkdir -p paper/figures && cp outputs/omission/figures/*.png paper/figures/
echo "FINALIZE_COMPLETE $(date '+%F %T')"
