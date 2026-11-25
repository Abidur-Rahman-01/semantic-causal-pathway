"""Image-swap control sets (K5): POPE adversarial and DASH-B questions asked about a different image.

    .venv/Scripts/python.exe scripts/readback_swaps.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcct.io import read_jsonl, sha256, write_json, write_jsonl
from fcct.rb_claims import swap_rows

SEED = 17


def main():
    pope = [r for r in read_jsonl(ROOT / "data/fcct/pope.jsonl") if r["split"] == "adversarial"]
    dashb = read_jsonl(ROOT / "data/fcct/dashb.jsonl")
    card = {}
    for name, rows in (("pope_adversarial_swap", pope), ("dashb_swap", dashb)):
        swapped = swap_rows(rows, SEED)
        assert all(a["image_id"] != b["image_id"] for a, b in zip(rows, swapped))
        write_jsonl(ROOT / f"data/fcct/{name}.jsonl", swapped)
        card[name] = {"rows": len(swapped), "seed": SEED, "sha256": sha256(ROOT / f"data/fcct/{name}.jsonl")}
    write_json(ROOT / "data/fcct/swap_card.json", card)
    print(card)


if __name__ == "__main__":
    main()
