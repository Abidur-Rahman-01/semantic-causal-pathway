"""Generation check: ERB-P applied live changes the generated POPE answers as the scores say.

    .venv/Scripts/python.exe -u scripts/readback_generate.py --model llava --n 500

For each test question: one forward pass captures the last-token residual stream and the
output margin m; ERB-P gives s; greedy generation then runs with (s - tau) - m added to the
first-token yes logits, so the answer is "yes" iff s > tau. Agreement between the parsed
answer and the score decision must be >= 99.5%. A plain greedy run is the control.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

MIN_AGREEMENT = 0.995


@torch.inference_mode()
def greedy(backend, batch, processor=None, max_new_tokens=8) -> str:
    from transformers import LogitsProcessorList
    length = batch["input_ids"].shape[1]
    options = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens,
               "use_cache": True, "pad_token_id": backend.processor.tokenizer.pad_token_id,
               "temperature": None, "top_p": None, "top_k": None}
    if processor is not None:
        options["logits_processor"] = LogitsProcessorList([processor])
    output = backend.model.generate(**batch, **options)
    return backend.processor.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen"])
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("rethink", ROOT / "scripts/rethink.py")
    rethink = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rethink)
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.rb_features import capture_last_token
    from fcct.rb_methods import ERBScorer, FirstTokenOffset
    from fcct.report import pope_answer

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    root = ROOT / "outputs/readback" / args.model
    scorer = ERBScorer.load(root / "erb_params.npz")
    batch_scores = np.load(root / "test_scores.npz")
    batch_erb = dict(zip(batch_scores["ids"].tolist(), batch_scores["erb_p"].tolist()))
    backend = rethink.load_backend(args.model, study)
    rows = read_jsonl(ROOT / "data/fcct/pope.jsonl")[:args.n]
    records = []
    for index, row in enumerate(rows, 1):
        with Image.open(ROOT / "data/fcct" / row["image"]) as source:
            image = source.convert("RGB")
        batch = backend.prepare(image, row["question"] + study["prompt_suffix"])
        hidden, margin = capture_last_token(backend, batch)
        s = scorer.score(hidden, margin)
        offset = FirstTokenOffset(batch["input_ids"].shape[1], backend.yes_ids, (s - scorer.tau) - margin)
        erb_answer, plain_answer = greedy(backend, batch, offset), greedy(backend, batch)
        records.append({"sample_id": row["sample_id"], "label": row["label"], "margin": margin, "erb": s,
                        "erb_batch": batch_erb[row["sample_id"]], "erb_answer": erb_answer, "plain_answer": plain_answer,
                        "erb_decision": "yes" if s > scorer.tau else "no", "plain_decision": "yes" if margin > 0 else "no"})
        if index % 100 == 0:
            print(f"[{args.model}] generation check {index}/{len(rows)}", flush=True)
    agree = np.mean([pope_answer(r["erb_answer"]) == r["erb_decision"] for r in records])
    control = np.mean([pope_answer(r["plain_answer"]) == r["plain_decision"] for r in records])
    live_vs_batch = float(np.max([abs(r["erb"] - r["erb_batch"]) for r in records]))
    accuracy = {"erb": 100 * np.mean([pope_answer(r["erb_answer"]) == r["label"] for r in records]),
                "plain_greedy": 100 * np.mean([pope_answer(r["plain_answer"]) == r["label"] for r in records])}
    report = {"n": len(records), "erb_answer_matches_score_decision": float(agree),
              "plain_answer_matches_margin_sign": float(control), "max_live_vs_batch_score_diff": live_vs_batch,
              "accuracy_on_checked_rows": accuracy, "tau": scorer.tau, "window": scorer.window,
              "records": records}
    write_json(root / "generation_check.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=1), flush=True)
    if agree < MIN_AGREEMENT:
        raise SystemExit(f"Generation agreement {agree:.4f} below {MIN_AGREEMENT}")
    print("GENERATION_CHECK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
