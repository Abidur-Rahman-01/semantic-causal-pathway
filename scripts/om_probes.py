"""Fit MIL presence probes on every captured token stage (GPU; resumable per stage x supervision).

    .venv/Scripts/python.exe -u scripts/om_probes.py --model llava --config base

Train: probe-train images. Selection: dev AUROC (COCO labels) over tau x L2. Scored once: dev and test.
Supervision: ``matched`` = the probe-train question pairs only (as the read-back last-token probe);
``full`` = all 80 COCO category labels of the probe-train images (earlier-results config only).
Writes outputs/omission/<model>/<config>/probes/<stage>_<supervision>.{npz,json}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

TAUS = (None, 4.0, 1.0, 0.25, 0.1, 0.05)  # 0.1 and 0.05 added by the 2026-11-28 amendment (dev optimum at 0.25 edge)
L2S = (1e-4, 1e-3, 1e-2)
RESIDENT = 9 * 1024 ** 3  # keep train tokens on the GPU up to 9 GiB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stages", nargs="*", help="default: every stage captured in this configuration")
    parser.add_argument("--root", default="outputs/omission")
    parser.add_argument("--quick", action="store_true", help="pipeline check: 2 x 1 grid, writes probes_quick/")
    parser.add_argument("--l2s", nargs="+", type=float, help="override the L2 grid (sensitivity runs; needs --out-name)")
    parser.add_argument("--supervisions", nargs="+", choices=["matched", "full"], help="subset of the supervisions")
    parser.add_argument("--out-name", help="output directory name under the configuration (default probes)")
    parser.add_argument("--resident-gib", type=float, default=RESIDENT / 1024 ** 3,
                        help="keep train tokens on the GPU up to this size (0: stream from pinned memory)")
    parser.add_argument("--chunk-tokens", type=int, default=400_000,
                        help="tokens per GPU chunk; lower it to share the GPU (changes only summation order)")
    args = parser.parse_args()
    taus, l2s = ((None, 0.25), (1e-3,)) if args.quick else (TAUS, L2S)
    if args.l2s:
        if not args.out_name or args.out_name == "probes":
            parser.error("--l2s writes a sensitivity analysis: give --out-name other than probes")
        l2s = tuple(sorted(args.l2s, reverse=True))  # descending: warm starts follow the L2 path

    import torch
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.om_capture import RaggedStore
    from fcct.om_probe import TokenSet, select_and_fit
    from fcct.om_views import EARLIER
    from fcct.rb_data import question_object

    deterministic(17)
    base = ROOT / args.root / args.model / args.config
    run = json.loads((base / "run.json").read_text(encoding="utf-8"))
    captured = ["E", "P"] + [f"I{l}" for l in run["layers"]]
    stages = args.stages or captured
    if not set(stages) <= set(captured):
        parser.error(f"{args.model}/{args.config} captured {captured}")
    # ``full`` (all 80 COCO labels) is an upper estimate for the stages before the LLM (amendment 2026-11-28).
    def supervisions_for(stage):
        return ["matched", "full"] if (args.config == EARLIER[args.model] and stage in ("E", "P")) else ["matched"]
    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    names = sorted(instances["categories"], key=lambda c: c["id"])
    cat_index = {c["name"]: i for i, c in enumerate(names)}
    coco_to_index = {c["id"]: i for i, c in enumerate(names)}
    present = defaultdict(set)
    for a in instances["annotations"]:
        if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
            present[a["image_id"]].add(coco_to_index[a["category_id"]])

    files = {"probe_train": "probe_train.jsonl", "dev": "val.jsonl", "test": "pope.jsonl"}
    rows = {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in files.items()}
    stores = {s: RaggedStore(base / s, rows[s], model=args.model, config=args.config, stages=captured,
                             n_pass=run["n_pass"], chunk=50, readonly=True) for s in files}

    def pairs(split):
        index = {p["image"]: i for i, p in enumerate(stores[split].plan)}
        image = np.array([index[r["image"]] for r in rows[split]])
        category = np.array([cat_index[question_object(r)] for r in rows[split]])
        return image, category, np.array([r["label"] == "yes" for r in rows[split]])

    train_q = pairs("probe_train")
    plan = stores["probe_train"].plan
    full_image = np.repeat(np.arange(len(plan)), len(names))
    full_cat = np.tile(np.arange(len(names)), len(plan))
    full_y = np.array([c in present[p["image_id"]] for p in plan for c in range(len(names))])
    train_pairs = {"matched": train_q, "full": (full_image, full_cat, full_y)}
    dev_pairs, test_pairs = pairs("dev"), pairs("test")
    out = base / (args.out_name or ("probes_quick" if args.quick else "probes"))
    out.mkdir(exist_ok=True)
    for stage in stages:
        todo = [s for s in supervisions_for(stage) if (not args.supervisions or s in args.supervisions)
                and not (out / f"{stage}_{s}.json").exists()]
        if not todo:
            print(f"[{args.model}/{args.config}] {stage}: done", flush=True)
            continue
        t0 = time.time()
        train = TokenSet(*stores["probe_train"].load_stage(stage), chunk_tokens=args.chunk_tokens,
                         resident_bytes=int(args.resident_gib * 1024 ** 3))
        dev = TokenSet(*stores["dev"].load_stage(stage), chunk_tokens=args.chunk_tokens)
        test = TokenSet(*stores["test"].load_stage(stage), chunk_tokens=args.chunk_tokens)
        print(f"[{args.model}/{args.config}] {stage}: train tokens {tuple(train.tokens.shape)} "
              f"({'gpu' if train.tokens.is_cuda else 'pinned cpu'}), load {time.time() - t0:.0f}s", flush=True)
        saturated = {"probe_train": train.n_saturated, "dev": dev.n_saturated, "test": test.n_saturated}
        if any(saturated.values()):
            print(f"[{args.model}/{args.config}] {stage}: fp16 inf saturated to +-65504: {saturated}", flush=True)
        for supervision in todo:
            t1 = time.time()
            print(f" {stage} / {supervision}", flush=True)
            probe, selection = select_and_fit(train, train_pairs[supervision], dev, dev_pairs, len(names), taus, l2s)
            dev_scores = probe.decision(dev, dev_pairs[0], dev_pairs[1])
            test_scores = probe.decision(test, test_pairs[0], test_pairs[1])
            np.savez(out / f"{stage}_{supervision}.npz", dev=dev_scores, test=test_scores,
                     dev_ids=np.array([r["sample_id"] for r in rows["dev"]]),
                     test_ids=np.array([r["sample_id"] for r in rows["test"]]))
            selection.update({"stage": stage, "supervision": supervision, "train_pairs": int(len(train_pairs[supervision][2])),
                              "seconds": round(time.time() - t1, 1), "taus": list(taus), "l2s": list(l2s),
                              "fp16_saturated": saturated})
            write_json(out / f"{stage}_{supervision}.json", selection)
            print(f" {stage} / {supervision}: dev AUROC {selection['dev_auroc']:.2f} (tau={selection['tau']}, "
                  f"l2={selection['l2']}), {selection['seconds']:.0f}s", flush=True)
        del train, dev, test
        torch.cuda.empty_cache()
    print("OM_PROBES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
