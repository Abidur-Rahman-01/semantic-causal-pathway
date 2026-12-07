"""Token geometry for every question and configuration (CPU only).

    .venv/Scripts/python.exe -u scripts/om_geometry.py

Writes outputs/omission/geometry/<model>_<config>.json:
  objects:      sample_id -> {tokens, total_tokens, visible, per_pass}  for COCO-annotated present objects
  image_tokens: image path -> visual tokens the configuration spends (all splits incl. DASH-B)
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image

from fcct.io import read_jsonl, sha256, write_json
from fcct.om_views import CONFIGS, coverage, image_tokens
from fcct.rb_data import question_object

SPLITS = {"probe_train": "probe_train.jsonl", "dev": "val.jsonl", "test": "pope.jsonl", "dashb": "dashb.jsonl"}


def coco_boxes(instances: dict) -> tuple[dict, dict]:
    ids = {c["name"]: c["id"] for c in instances["categories"]}
    boxes = defaultdict(list)
    for a in instances["annotations"]:
        if a.get("iscrowd", 0) or a["bbox"][2] <= 0 or a["bbox"][3] <= 0:
            continue
        boxes[(a["image_id"], a["category_id"])].append(a["bbox"])
    return ids, dict(boxes)


def main():
    import argparse
    from transformers import AutoProcessor
    from fcct.vlm import MODELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="recompute every configuration and require objects and image_tokens to equal the saved "
                             "files exactly (code_sha256 is reported, not compared); writes nothing")
    args = parser.parse_args()
    mismatches = []
    data = ROOT / "data/fcct"
    instances = json.loads((data / "sources/instances_val2014.json").read_text(encoding="utf-8"))
    ids, boxes = coco_boxes(instances)
    rows = {split: read_jsonl(data / name) for split, name in SPLITS.items()}
    sizes = {}
    for split_rows in rows.values():
        for r in split_rows:
            if r["image"] not in sizes:
                with Image.open(data / r["image"]) as image:
                    sizes[r["image"]] = image.size
    out_dir = ROOT / "outputs/omission/geometry"
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, configs in CONFIGS.items():
        cfg = MODELS[model]
        processor = AutoProcessor.from_pretrained(cfg["repo"], revision=cfg["revision"], local_files_only=True).image_processor
        for config in configs:
            path = out_dir / f"{model}_{config}.json"
            if path.exists() and not args.check:
                print(f"{path.name}: exists", flush=True)
                continue
            if args.check and not path.exists():
                mismatches.append(f"{path.name}: missing")
                continue
            objects, cache = {}, {}
            for split in ("probe_train", "dev", "test"):
                for r in rows[split]:
                    key = (r["image_id"], ids[question_object(r)])
                    if key not in boxes:
                        continue  # COCO says absent (POPE negative, or a RePOPE-added object without boxes)
                    if key not in cache:
                        cache[key] = coverage(model, config, sizes[r["image"]], boxes[key], processor)
                    objects[r["sample_id"]] = cache[key]
            spent = {image: image_tokens(model, config, size, processor) for image, size in sizes.items()}
            record = {"model": model, "config": config, "objects": objects, "image_tokens": spent,
                      "code_sha256": sha256(ROOT / "src/fcct/om_views.py")}
            if args.check:
                saved = json.loads(path.read_text(encoding="utf-8"))
                # Round-trip through JSON so tuples and lists compare as they are stored.
                fresh = json.loads(json.dumps(record))
                same = all(saved.get(k) == fresh[k] for k in ("model", "config", "objects", "image_tokens"))
                code = "same" if saved.get("code_sha256") == fresh["code_sha256"] else "changed since"
                print(f"{path.name}: {'IDENTICAL' if same else 'DIFFERS'} ({len(objects)} objects, {len(spent)} images; "
                      f"om_views.py {code})", flush=True)
                if not same:
                    mismatches.append(path.name)
                continue
            write_json(path, record)
            print(f"{path.name}: {len(objects)} objects, {len(spent)} images", flush=True)
    if args.check:
        if mismatches:
            raise SystemExit(f"GEOMETRY_CHECK_FAILED: {mismatches}")
        print("GEOMETRY_CHECK_PASSED", flush=True)


if __name__ == "__main__":
    main()
