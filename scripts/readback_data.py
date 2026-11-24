"""Build Evidence Read-Back data: probe-train questions on new COCO images, RePOPE labels.

    .venv/Scripts/python.exe -u scripts/readback_data.py

Outputs (all under data/fcct/):
  probe_train.jsonl      ~9,000 POPE-style questions on 1,500 new val2014 images
  repope_labels.json     sample_id -> RePOPE label for POPE test questions kept by RePOPE
  object_areas.json      sample_id -> relative bbox area of the queried object (present objects)
  readback_card.json     counts, disjointness, checksums, pinned sources
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests
from PIL import Image

from fcct.io import read_jsonl, sha256, write_json, write_jsonl
from fcct.rb_data import coco_index, join_repope, object_area, pope_style_questions

DATA = ROOT / "data/fcct"
SEED, N_IMAGES, POSITIVES = 23, 1500, 3
REPOPE_COMMIT = "bcf22e5690d587cce34e1728af3efdcfaf747d29"
REPOPE_URL = "https://raw.githubusercontent.com/YanNeu/RePOPE/{commit}/annotations/coco_repope_{split}.json"
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"
SPLITS = ("random", "popular", "adversarial")


def fetch(url: str, path: Path):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(response.content)
    tmp.replace(path)


def fetch_image(image_id: int) -> tuple[int, str, str]:
    name = f"COCO_val2014_{image_id:012d}.jpg"
    path = DATA / "images" / name
    for attempt in range(3):
        if not path.exists():
            fetch(COCO_URL.format(name=name), path)
        try:
            with Image.open(path) as image:
                image.convert("RGB").load()
            return image_id, f"images/{name}", sha256(path)
        except OSError:
            path.unlink(missing_ok=True)
    raise RuntimeError(f"Could not fetch a readable image {name}")


def main():
    index = coco_index(json.loads((DATA / "sources/instances_val2014.json").read_text(encoding="utf-8")))
    pope = read_jsonl(DATA / "pope.jsonl")
    dev = read_jsonl(DATA / "val.jsonl")
    pope_images = {r["image_id"] for r in pope}
    dev_images = {r["image_id"] for r in dev}
    candidates = sorted(i for i, cats in index["present"].items()
                        if len(cats) >= POSITIVES and i not in pope_images and i not in dev_images)
    chosen = sorted(random.Random(SEED).sample(candidates, N_IMAGES))
    print(f"downloading {len(chosen)} images", flush=True)
    with ThreadPoolExecutor(8) as pool:
        meta = {i: (path, digest) for i, path, digest in pool.map(fetch_image, chosen)}
    rows = pope_style_questions(chosen, index, pope_images, POSITIVES, SEED, meta, "pt")
    write_jsonl(DATA / "probe_train.jsonl", rows)
    train_images = {r["image_id"] for r in rows}
    if train_images & pope_images or train_images & dev_images or dev_images & pope_images:
        raise ValueError("Image sets are not disjoint")

    repope_dir = DATA / "sources/repope"
    repope_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in SPLITS:
        path = repope_dir / f"coco_repope_{split}.json"
        if not path.exists():
            fetch(REPOPE_URL.format(commit=REPOPE_COMMIT, split=split), path)
        files[split] = path
    originals = {s: DATA / f"sources/coco_pope_{s}.json" for s in SPLITS}
    repope = join_repope(pope, files, originals)
    original_text = {(s, json.loads(l)["question_id"]): json.loads(l)["text"] for s in SPLITS
                     for l in originals[s].read_text(encoding="utf-8").splitlines() if l.strip()}
    typos = sum(original_text[(r["split"], r["question_id"])] != r["question"] for r in pope)
    write_json(DATA / "repope_labels.json", repope)
    lines = {s: sum(1 for l in files[s].read_text(encoding="utf-8").splitlines() if l.strip()) for s in SPLITS}
    by_split = Counter(r["split"] for r in pope if r["sample_id"] in repope)
    if dict(by_split) != lines:
        raise ValueError(f"RePOPE join incomplete: joined {dict(by_split)} vs file lines {lines}")
    changed = Counter((r["label"], repope[r["sample_id"]]) for r in pope if r["sample_id"] in repope)

    areas = {}
    for split_rows in (rows, dev, pope):
        areas.update(object_area(split_rows, index))
    write_json(DATA / "object_areas.json", areas)

    card = {
        "probe_train": {"images": len(train_images), "questions": len(rows),
                        "labels": Counter(r["label"] for r in rows), "negatives": Counter(r["split"] for r in rows
                                                                                          if r["label"] == "no"),
                        "seed": SEED, "positives_per_image": POSITIVES, "sha256": sha256(DATA / "probe_train.jsonl"),
                        "selection": "random.Random(23).sample over val2014 images with >=3 categories, "
                                     "excluding POPE and dev images"},
        "disjoint": {"train_pope": 0, "train_dev": 0, "dev_pope": 0},
        "repope": {"commit": REPOPE_COMMIT, "test_questions_with_text_differing_from_original_pope": typos, "kept_per_split": dict(by_split), "removed": len(pope) - len(repope),
                   "label_transitions": {f"{a}->{b}": n for (a, b), n in changed.items()},
                   "sha256": {s: sha256(p) for s, p in files.items()}},
        "object_areas": {"count": len(areas), "definition": "sum of non-crowd bbox areas of the category / image area"},
        "image_sha256": {str(i): d for i, (_, d) in sorted(meta.items())},
    }
    write_json(DATA / "readback_card.json", card)
    print(json.dumps({k: v for k, v in card.items() if k != "image_sha256"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
