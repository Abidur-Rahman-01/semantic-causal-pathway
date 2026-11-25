"""Data for Evidence Read-Back: probe-train questions, RePOPE labels, object areas.

Questions follow ``fcct.study.build_valset`` exactly (POPE wording; one
random / popular / adversarial negative per positive, cycling), so probe-train,
dev and test share one question distribution.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def article(name: str) -> str:
    return "an" if name[0].lower() in "aeiou" else "a"


def coco_index(instances: dict) -> dict:
    names = {c["id"]: c["name"] for c in instances["categories"]}
    sizes = {i["id"]: (i["width"], i["height"]) for i in instances["images"]}
    present, areas = defaultdict(set), defaultdict(float)
    for a in instances["annotations"]:
        if a.get("iscrowd", 0) or a["bbox"][2] <= 0 or a["bbox"][3] <= 0:
            continue
        present[a["image_id"]].add(a["category_id"])
        width, height = sizes[a["image_id"]]
        areas[(a["image_id"], a["category_id"])] += a["bbox"][2] * a["bbox"][3] / (width * height)
    areas = {k: min(v, 1.0) for k, v in areas.items()}
    return {"names": names, "ids": {v: k for k, v in names.items()}, "present": dict(present),
            "areas": areas, "sizes": sizes}


def pope_style_questions(image_ids, index: dict, pool_exclude: set, positives: int, seed: int,
                         image_meta: dict, prefix: str) -> list[dict]:
    names, present = index["names"], index["present"]
    pool = [i for i in present if i not in pool_exclude]
    frequency = Counter(c for i in pool for c in present[i])
    cooccur = defaultdict(Counter)
    for i in pool:
        for a in present[i]:
            for b in present[i]:
                if a != b:
                    cooccur[a][b] += 1
    rng = random.Random(seed)
    rows = []
    for image_id in image_ids:
        cats = sorted(present[image_id])
        chosen = rng.sample(cats, min(positives, len(cats)))
        absent = [c for c in sorted(names) if c not in present[image_id]]
        used = set()
        for k, positive in enumerate(chosen):
            kind = ("random", "popular", "adversarial")[k % 3]
            candidates = [c for c in absent if c not in used]
            if kind == "random":
                negative = rng.choice(candidates)
            elif kind == "popular":
                negative = max(candidates, key=lambda c: (frequency[c], -c))
            else:
                score = Counter()
                for p in present[image_id]:
                    score.update(cooccur[p])
                negative = max(candidates, key=lambda c: (score[c], frequency[c], -c))
            used.add(negative)
            for cat, label, sampling in ((positive, "yes", "present"), (negative, "no", kind)):
                name = names[cat]
                rows.append({"sample_id": f"{prefix}-{image_id}-{cat}", "image_id": image_id,
                             "image": image_meta[image_id][0], "image_sha256": image_meta[image_id][1],
                             "object": name, "label": label, "split": sampling,
                             "question": f"Is there {article(name)} {name} in the image?"})
    return rows


def _by_qid(path) -> dict:
    items = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            items[item["question_id"]] = item
    return items


def join_repope(pope_rows, repope_files: dict, original_files: dict) -> dict:
    """sample_id -> RePOPE label; questions RePOPE removed (ambiguous) are absent.

    Test rows may come from a POPE copy with typos in the question text, so a
    question is identified by (split, question_id) and its image file. RePOPE's
    text must equal the original POPE file's text for that id.
    """
    labels = {}
    for split, path in repope_files.items():
        kept, original = _by_qid(path), _by_qid(original_files[split])
        for row in pope_rows:
            if row["split"] != split or row["question_id"] not in kept:
                continue
            item, source = kept[row["question_id"]], original[row["question_id"]]
            if item["text"].strip() != source["text"].strip():
                raise ValueError(f"RePOPE question differs from original POPE for {row['sample_id']}: {item['text']!r}")
            if item["image"] != Path(row["image"]).name or source["image"] != item["image"]:
                raise ValueError(f"RePOPE image mismatch for {row['sample_id']}: {item['image']!r}")
            if item["label"] not in ("yes", "no"):
                raise ValueError(f"Unexpected RePOPE label {item['label']!r}")
            labels[row["sample_id"]] = item["label"]
    return labels


QUESTION = re.compile(r"^Is there an? (.+?) in the im\w*\?$")


def question_object(row) -> str:
    """Queried category name; POPE rows carry only the question text (sometimes with typos)."""
    if "object" in row:
        return row["object"]
    match = QUESTION.match(row["question"].strip())
    if not match:
        raise ValueError(f"Unparseable POPE question: {row['question']!r}")
    return match.group(1)


def object_area(rows, index: dict) -> dict:
    """Relative bbox area of the queried category, for questions whose object is present."""
    out = {}
    for r in rows:
        cat = index["ids"][question_object(r)]
        key = (r["image_id"], cat)
        if key in index["areas"]:
            out[r["sample_id"]] = index["areas"][key]
    return out


def dashb_rows(parquet_paths, image_dir: Path, relative_to: Path) -> list[dict]:
    """DASH-B questions (human-verified; balanced per object) with images written to ``image_dir``.

    The question is kept verbatim (the benchmark's own prompt). Every image must decode to RGB.
    """
    import hashlib
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in parquet_paths:
        for item in pq.read_table(path).to_pylist():
            data = item["image"]["bytes"]
            with Image.open(io.BytesIO(data)) as image:
                image.convert("RGB").load()
                suffix = (image.format or "png").lower().replace("jpeg", "jpg")
            target = image_dir / f"dashb_{item['question_id']:05d}.{suffix}"
            if not target.exists():
                target.write_bytes(data)
            rows.append({"sample_id": f"dashb-{item['question_id']}", "image_id": str(item["img_id"]),
                         "image": target.relative_to(relative_to).as_posix(),
                         "image_sha256": hashlib.sha256(data).hexdigest(), "object": item["object"],
                         "label": item["answer"], "split": "dashb", "question": item["question"]})
    rows.sort(key=lambda r: int(r["sample_id"].split("-")[1]))
    return rows
