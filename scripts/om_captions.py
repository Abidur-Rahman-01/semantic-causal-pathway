"""Greedy detailed captions for the 500 POPE images in one model configuration (batched, resumable).

    .venv/Scripts/python.exe -u scripts/om_captions.py --model qwen --config high

Prompt "Please describe this image in detail.", greedy, 256 new tokens, no repetition penalty, left
padding. Writes outputs/omission/<model>/<config>/captions.jsonl. LLaVA's ``tiles`` (five separate
passes) has no single caption and is not run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PROMPT = "Please describe this image in detail."
MAX_NEW_TOKENS = 256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-root", default="outputs/omission")
    args = parser.parse_args()
    if args.model == "llava" and args.config == "tiles":
        parser.error("tiles has no single caption")

    import torch
    from PIL import Image
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl
    from fcct.llava import prompt_for
    from fcct.om_views import passes
    from fcct.vlm import load_backend

    deterministic(17)
    rows = read_jsonl(ROOT / "data/fcct/pope.jsonl")
    images, seen = [], set()
    for r in rows:
        if r["image_id"] not in seen:
            seen.add(r["image_id"])
            images.append(r)
    images = images[:args.limit] if args.limit else images
    out = ROOT / args.output_root / args.model / args.config
    out.mkdir(parents=True, exist_ok=True)
    path = out / "captions.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["image_id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in images if r["image_id"] not in done]
    print(f"[{args.model}/{args.config}] captions: {len(todo)}/{len(images)} to do", flush=True)
    backend = load_backend(args.model, ROOT)
    processor = backend.processor
    processor.tokenizer.padding_side = "left"
    model = backend.model
    for start in range(0, len(todo), args.batch):
        t0 = time.time()
        chunk = todo[start:start + args.batch]
        views, kwargs = [], None
        for r in chunk:
            with Image.open(ROOT / "data/fcct" / r["image"]) as source:
                (view, kw), = passes(args.model, args.config, source.convert("RGB"))
            views.append(view)
            kwargs = kw
        if args.model == "llava":
            texts = [prompt_for(PROMPT)] * len(views)
            batch = processor(images=views, text=texts, padding=True, return_tensors="pt")
        else:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            batch = processor(text=[text] * len(views), images=views, padding=True, return_tensors="pt", **kwargs)
        batch = {k: v.to(backend.device) for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(backend.dtype)
        with torch.inference_mode():
            output = model.generate(**batch, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                    repetition_penalty=1.0, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                                    pad_token_id=processor.tokenizer.pad_token_id)
        length = batch["input_ids"].shape[1]
        with open(path, "a", encoding="utf-8") as handle:
            for r, ids in zip(chunk, output[:, length:]):
                caption = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                handle.write(json.dumps({"image_id": r["image_id"], "image": r["image"], "caption": caption,
                                         "new_tokens": int((ids != processor.tokenizer.pad_token_id).sum())}) + "\n")
        print(f"[{args.model}/{args.config}] {start + len(chunk)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("OM_CAPTIONS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
