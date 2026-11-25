"""Build data/fcct/dashb.jsonl and data/fcct/dashb_images/ from the pinned DASH-B parquet files.

    .venv/Scripts/python.exe scripts/readback_dashb.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcct.io import sha256, write_json, write_jsonl
from fcct.rb_data import dashb_rows

REVISION = "b3232236c005fe12c59f6ed71a2c80a9758c4216"


def main():
    parquets = sorted((ROOT / "data/dashb").glob("test-*.parquet"))
    if len(parquets) != 3:
        raise SystemExit("Expected the 3 DASH-B parquet files in data/dashb/")
    rows = dashb_rows(parquets, ROOT / "data/fcct/dashb_images", relative_to=ROOT / "data/fcct")
    write_jsonl(ROOT / "data/fcct/dashb.jsonl", rows)
    per_object = Counter((r["object"], r["label"]) for r in rows)
    objects = sorted({r["object"] for r in rows})
    card = {"source": "https://huggingface.co/datasets/YanNeu/DASH-B", "revision": REVISION,
            "parquet_sha256": {p.name: sha256(p) for p in parquets}, "questions": len(rows),
            "labels": Counter(r["label"] for r in rows), "objects": len(objects),
            "balanced_per_object": all(per_object[(o, "yes")] == per_object[(o, "no")] for o in objects),
            "jsonl_sha256": sha256(ROOT / "data/fcct/dashb.jsonl")}
    write_json(ROOT / "data/fcct/dashb_card.json", card)
    print(card)


if __name__ == "__main__":
    main()
