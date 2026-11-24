"""Error diagnosis on POPE with RePOPE labels (unique questions; POPE repeats positives per split).

    .venv/Scripts/python.exe -u scripts/readback_diagnosis.py --model llava

Reads outputs/readback/<model>/{test_scores.npz,results.json}; writes diagnosis.json.
Decisions: native (score > 0, i.e. the model's greedy first-token answer) for the output
and the rethink methods; dev-selected threshold for ERB scorers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fcct.io import read_jsonl, write_json
from fcct.rb_analysis import label_audit
from fcct.rb_data import question_object


def size_profile(rows, margins, tau, repope, areas) -> list[dict]:
    """Miss rate by object-area quintile over unique positives that RePOPE confirms present."""
    seen, items = set(), []
    for row in rows:
        key = (row["image_id"], question_object(row))
        if row["label"] != "yes" or key in seen or repope.get(row["sample_id"]) != "yes":
            continue
        seen.add(key)
        if row["sample_id"] in areas:
            items.append((areas[row["sample_id"]], margins[row["sample_id"]] <= tau))
    area = np.array([a for a, _ in items])
    missed = np.array([m for _, m in items])
    edges = np.quantile(area, np.linspace(0, 1, 6))
    out = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (area >= lo) & ((area < hi) if k < 4 else (area <= hi))
        out.append({"quintile": k + 1, "area_lo": float(lo), "area_hi": float(hi), "n": int(sel.sum()),
                    "miss_rate": 100 * float(missed[sel].mean())})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen"])
    args = parser.parse_args()
    root = ROOT / "outputs/readback" / args.model
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    scores = np.load(root / "test_scores.npz")
    ids = scores["ids"].tolist()
    rows = read_jsonl(ROOT / "data/fcct/pope.jsonl")
    if [r["sample_id"] for r in rows] != ids:
        raise ValueError("test_scores.npz is not aligned with data/fcct/pope.jsonl")
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    areas = json.loads((ROOT / "data/fcct/object_areas.json").read_text(encoding="utf-8"))
    thresholds = results["selection"]["thresholds"]
    plan = [("output", 0.0, "native (greedy)"), ("output", thresholds["output"], "dev threshold"),
            ("erb_p", thresholds["erb_p"], "dev threshold"), ("erb_ll", thresholds["erb_ll"], "dev threshold")]
    plan += [(m, 0.0, "native") for m in ("iri_paper", "c_iri", "iri_uniform", "vcd") if m in scores.files]
    diagnosis = {"model": args.model, "audits": [], "size_profile": {}}
    for method, tau, decision in plan:
        margins = dict(zip(ids, scores[method].tolist()))
        diagnosis["audits"].append({"method": method, "decision": decision, "tau": tau,
                                    **label_audit(rows, margins, tau, repope)})
    for method, tau in (("output", 0.0), ("erb_p", thresholds["erb_p"])):
        diagnosis["size_profile"][method] = size_profile(rows, dict(zip(ids, scores[method].tolist())), tau, repope, areas)
    write_json(root / "diagnosis.json", diagnosis)
    for audit in diagnosis["audits"]:
        print(f"{audit['method']:12s} {audit['decision']:16s} misses {audit['misses']}  false_yes {audit['false_yes']}")
    for method, profile in diagnosis["size_profile"].items():
        print(method, [f"Q{p['quintile']} {p['miss_rate']:.1f}% (n={p['n']})" for p in profile])


if __name__ == "__main__":
    main()
