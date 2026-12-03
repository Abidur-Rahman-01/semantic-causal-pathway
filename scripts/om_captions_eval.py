"""CHAIR, object recall and the coverage law in generation, for every captioned configuration.

    .venv/Scripts/python.exe -u scripts/om_captions_eval.py

Ground truth for CHAIR: segmentation categories plus objects named in the five reference captions (original
protocol). Recall: share of (image, segmentation category) pairs whose category the caption mentions.
Omission law: an annotated category is omitted if the caption never names it; regressed on
log2(1 + token coverage) of that category's boxes in the configuration.
Writes outputs/omission/captions.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

PAIRS = {"llava": ("base", "pad"), "qwen": ("base", "high"), "qwen7b": ("base", "high"), "internvl": ("low", "base")}
N_BOOT = 2000


def main():
    from PIL import Image
    from transformers import AutoProcessor
    from fcct.io import write_json
    from fcct.om_analysis import coverage_x, law_fit
    from fcct.om_chair import CHAIR
    from fcct.om_views import coverage
    from fcct.rb_metrics import cluster_bootstrap
    from fcct.vlm import MODELS

    sources = ROOT / "data/fcct/sources"
    instances = json.loads((sources / "instances_val2014.json").read_text(encoding="utf-8"))
    references = json.loads((sources / "annotations/captions_val2014.json").read_text(encoding="utf-8"))
    chair = CHAIR(sources / "chair_dl/synonyms.txt")
    names = {c["id"]: c["name"] for c in instances["categories"]}
    boxes = defaultdict(list)
    for a in instances["annotations"]:
        if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
            boxes[(a["image_id"], a["category_id"])].append(a["bbox"])
    by_image = defaultdict(dict)
    for (img, cat), bxs in boxes.items():
        by_image[img][cat] = bxs
    result = {"protocol": {"prompt": "Please describe this image in detail.", "max_new_tokens": 256, "decoding": "greedy",
                           "chair_source": "LisaAnne/Hallucination@6e4d33c4 (ported; see fcct/om_chair.py)",
                           "sources_sha256": {name: hashlib.sha256((sources / name).read_bytes()).hexdigest()
                                              for name in ("chair_dl/synonyms.txt", "chair_dl/chair.py",
                                                           "annotations/captions_val2014.json", "instances_val2014.json")}}}
    expected = {"chair_dl/synonyms.txt": "b685537b", "chair_dl/chair.py": "b05f701c"}  # pinned in fcct/om_chair.py
    for name, prefix in expected.items():
        if not result["protocol"]["sources_sha256"][name].startswith(prefix):
            raise ValueError(f"{name} does not match the pinned CHAIR source")
    for model, pair in PAIRS.items():
        paths = {c: ROOT / "outputs/omission" / model / c / "captions.jsonl" for c in pair}
        if not all(p.exists() for p in paths.values()):
            print(f"{model}: captions missing, skipped", flush=True)
            continue
        captions = {c: {json.loads(l)["image_id"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
                    for c, p in paths.items()}
        image_ids = sorted(set.intersection(*[set(v) for v in captions.values()]))
        if len(image_ids) != 500:
            print(f"{model}: only {len(image_ids)} images captioned in both configs, skipped", flush=True)
            continue
        gt = chair.ground_truth(instances, references, image_ids)
        processor = AutoProcessor.from_pretrained(MODELS[model]["repo"], revision=MODELS[model]["revision"],
                                                  local_files_only=True).image_processor
        entry = {}
        per_pair = {}
        for c in pair:
            caps = {i: captions[c][i]["caption"] for i in image_ids}
            scored = chair.score(caps, gt)
            mentioned = {i: set(scored["per_image"][i]["mentioned"]) for i in image_ids}
            rows = []  # (image, category, tokens, omitted)
            for i in image_ids:
                size = Image.open(ROOT / "data/fcct" / captions[c][i]["image"]).size
                for cat, bxs in sorted(by_image[i].items()):
                    node = chair.inverse_synonym_dict[names[cat]]
                    cov = coverage(model, c, size, bxs, processor)
                    rows.append((i, cat, cov["tokens"], node not in mentioned[i]))
            image = np.array([r[0] for r in rows])
            tokens = np.array([r[2] for r in rows])
            omitted = np.array([r[3] for r in rows])
            hallucinated = {i: len(scored["per_image"][i]["hallucinated"]) for i in image_ids}
            n_mentions = {i: len(chair.caption_to_words(caps[i])[1]) for i in image_ids}
            per_pair[c] = {"omitted": omitted, "image": image, "hall": hallucinated, "mentions": n_mentions,
                           "caps": caps}
            entry[c] = {"CHAIR_s": scored["CHAIR_s"], "CHAIR_i": scored["CHAIR_i"],
                        "object_recall": 100 * float((~omitted).mean()), "n_gt_pairs": int(len(rows)),
                        "mean_words": float(np.mean([len(caps[i].split()) for i in image_ids])),
                        "omission_law": law_fit(coverage_x(tokens), omitted, image, N_BOOT)}
            print(f"{model}/{c}: CHAIR_s {scored['CHAIR_s']:.1f} CHAIR_i {scored['CHAIR_i']:.2f} "
                  f"recall {entry[c]['object_recall']:.1f}", flush=True)
        a, b = pair
        A, B = per_pair[a], per_pair[b]
        if not np.array_equal(A["image"], B["image"]):
            raise ValueError("GT pairs differ between configurations")
        ids = np.array(image_ids)
        index = {i: k for k, i in enumerate(image_ids)}
        pair_image = np.array([index[i] for i in A["image"]])

        def recall_delta(sel):
            chosen = np.isin(pair_image, sel)
            weights = np.bincount(sel, minlength=len(ids))[pair_image[chosen]]  # resampled multiplicity
            return 100 * float((np.average(~B["omitted"][chosen], weights=weights)
                                - np.average(~A["omitted"][chosen], weights=weights)))

        def chair_i_delta(sel):
            hb = sum(B["hall"][ids[s]] for s in sel) / max(1, sum(B["mentions"][ids[s]] for s in sel))
            ha = sum(A["hall"][ids[s]] for s in sel) / max(1, sum(A["mentions"][ids[s]] for s in sel))
            return 100 * (hb - ha)
        entry["delta"] = {"configs": [a, b],
                          "object_recall": cluster_bootstrap(lambda s: recall_delta(np.asarray(s)), np.arange(len(ids)), n=N_BOOT, seed=17),
                          "CHAIR_i": cluster_bootstrap(lambda s: chair_i_delta(np.asarray(s)), np.arange(len(ids)), n=N_BOOT, seed=17)}
        result[model] = entry
    write_json(ROOT / "outputs/omission/captions.json", result)
    print("OM_CAPTIONS_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
