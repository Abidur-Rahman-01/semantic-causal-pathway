"""Extract last-token residual streams for Evidence Read-Back (resumable, sharded).

    .venv/Scripts/python.exe -u scripts/readback_extract.py --model llava
    .venv/Scripts/python.exe -u scripts/readback_extract.py --model qwen --splits dev test

Writes outputs/readback/<model>/features/<split>/{meta.json,hidden_*.npy,margins_*.npy}
and outputs/readback/<model>/head.npz. Every row's last-layer logit-lens margin must
reproduce the model's output margin; test margins must match the rethink study's
regular first-token scores.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

SPLIT_FILES = {"probe_train": "data/fcct/probe_train.jsonl", "dev": "data/fcct/val.jsonl", "test": "data/fcct/pope.jsonl"}
TOLERANCE = 0.05  # cross-check against the rethink scores (same model, same dtype path)


def lens_tolerance(dtype) -> float:
    """Allowed |logit-lens - output margin| at the last layer. The lens is exact in float64;
    the model's own logits are rounded in its compute dtype (bf16 unit ~0.125 at |logit|~30)."""
    import torch
    return 0.30 if dtype == torch.bfloat16 else 0.05


def rethink_module():
    spec = importlib.util.spec_from_file_location("rethink", ROOT / "scripts/rethink.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_head(path: Path, head: dict):
    if path.exists():
        stored = np.load(path)
        for key, value in head.items():
            if not np.allclose(stored[key], value):
                raise ValueError(f"{path} differs from the loaded model ({key})")
    else:
        np.savez(path, **head)


def cross_check(out: Path, model: str, ids, margins):
    reference = out.parents[1] / "rethink" / model / "scores" / "regular.jsonl"
    from fcct.io import read_results
    scores = {r["sample_id"]: r["lp_yes"] - r["lp_no"] for r in read_results(reference)}
    diffs = np.array([abs(scores[i] - m) for i, m in zip(ids, margins) if i in scores])
    report = {"reference": str(reference.relative_to(ROOT)), "matched": int(len(diffs)),
              "max_abs_diff": float(diffs.max()), "mean_abs_diff": float(diffs.mean()),
              "share_within_tolerance": float((diffs < TOLERANCE).mean())}
    print(json.dumps({"cross_check": report}), flush=True)
    if len(diffs) != len(ids) or report["share_within_tolerance"] < 0.999:
        raise ValueError(f"Extracted margins disagree with the rethink scores: {report}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen"])
    parser.add_argument("--splits", nargs="+", default=["dev", "test", "probe_train"], choices=list(SPLIT_FILES))
    parser.add_argument("--shard", type=int, default=500)
    args = parser.parse_args()

    rethink = rethink_module()
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.rb_features import ShardStore, capture_last_token, export_head, lens_margins

    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    deterministic(study["seed"])
    suffix = study["prompt_suffix"]
    out = ROOT / "outputs/readback" / args.model
    out.mkdir(parents=True, exist_ok=True)
    backend = rethink.load_backend(args.model, study)
    head = export_head(backend)
    check_head(out / "head.npz", head)
    from PIL import Image

    for split in args.splits:
        rows = read_jsonl(ROOT / SPLIT_FILES[split])
        store = ShardStore(out / "features" / split, rows, model=args.model, shard=args.shard)
        pending = store.pending_shards()
        print(f"[{args.model}] {split}: {len(rows)} rows, {len(pending)}/{store.count} shards pending", flush=True)
        for i in pending:
            start = time.time()
            chunk = rows[store.rows_of(i)]
            hidden, margins = [], []
            for row in chunk:
                with Image.open(ROOT / "data/fcct" / row["image"]) as source:
                    image = source.convert("RGB")
                batch = backend.prepare(image, row["question"] + suffix)
                h, m = capture_last_token(backend, batch)
                hidden.append(h)
                margins.append(m)
            hidden, margins = np.stack(hidden), np.asarray(margins, dtype=np.float32)
            lens_last = lens_margins(hidden[:, -1:], head)[:, 0]
            worst = float(np.abs(lens_last - margins).max())
            if worst > lens_tolerance(backend.dtype):
                raise ValueError(f"Shard {i}: last-layer logit lens differs from output margin by {worst:.4f}")
            store.write(i, hidden, margins)
            print(f"[{args.model}] {split} shard {i + 1}/{store.count} ({len(chunk)} rows, "
                  f"{time.time() - start:.0f}s, lens max diff {worst:.4f})", flush=True)
        if split == "test":
            report = cross_check(out, args.model, store.ids, store.load_margins())
            write_json(out / "features" / "test_cross_check.json", report)
    print("EXTRACT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
