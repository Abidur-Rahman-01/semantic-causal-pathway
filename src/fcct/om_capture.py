"""Prefix-cached forward passes that capture every stage between pixels and answer.

In all study chat templates the image precedes the question, so with causal attention the
residual stream at the image positions, and the vision encoder / projector outputs, are
question-independent. One prefix pass per (image view) therefore serves every question about it:

1. prefix = prompt tokens up to and including the last image token, run once with ``use_cache``;
   hooks capture E (projector input), P (projector output) and I(l) (decoder-layer outputs at the
   image positions);
2. each question runs only its remaining tokens over the cached keys/values, and the cache is
   cropped back to the prefix afterwards.

``verify`` recomputes the full uncached forward for the first items and raises if the cached
margin differs by more than the dtype tolerance. Qwen2.5-VL gets explicit 3-D M-RoPE position ids
computed on the full sequence, so the continuation positions are exact.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .io import fingerprint, sha256
from .om_views import family

STAGES = ("E", "P")


def margin_of(logits, yes_ids, no_ids) -> float:
    logits = logits.float()
    return float(torch.logsumexp(logits[yes_ids], 0) - torch.logsumexp(logits[no_ids], 0))


def tolerance(dtype, int8: bool = False) -> float:
    """|cached - full| margin tolerance per item.

    fp16 kernels agree to ~1e-2 and bf16 to ~0.13 (one bf16 unit at |logit| ~ 30). LLM.int8 picks its
    fp16 outlier columns from the whole activation matrix, so a short continuation and the full
    sequence quantise differently: measured on 150 dev items, mean |diff| 0.21 / 0.22, max 1.0 / 0.88,
    sign agreement 99.3% / 100% (Qwen2.5-VL-7B / InternVL3-8B). For int8 the per-item bound is 1.0 and
    run-level agreement is checked by the runner's cross-check instead.
    """
    if int8:
        return 1.0
    return 0.30 if dtype == torch.bfloat16 else 0.05


def image_token_id(model) -> int:
    config = model.config
    for name in ("image_token_index", "image_token_id"):
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    raise ValueError("Model config has no image token id")


class Capturer:
    """Runs one model in one configuration; see the module docstring."""

    def __init__(self, backend, model_key: str, layers: list[int] | None = None):
        self.backend, self.model, self.key = backend, backend.model, model_key
        self.kind = family(model_key)
        self.image_token = image_token_id(self.model)
        self.layers = list(layers or [])
        from .vlm import MODELS
        self.int8 = MODELS[model_key]["precision"] == "int8"
        self.tol = tolerance(backend.dtype, self.int8)
        self.max_abs_diff = 0.0
        self.verified = 0

    # -- inputs ----------------------------------------------------------------------------
    def build(self, image, text: str, kwargs: dict) -> dict:
        if self.kind == "llava":
            if kwargs:
                raise ValueError("LLaVA configurations take no processor kwargs")
            return self.backend.prepare(image, text)
        # Same construction as QwenVL.prepare / GenericVLM.prepare, plus processor kwargs.
        processor = self.backend.processor
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        batch = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt", **kwargs)
        batch = {k: v.to(self.backend.device) for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(self.backend.dtype)
        return batch

    def _positions(self, batch):
        if self.kind != "qwen":
            return None
        positions, _ = self.model.model.get_rope_index(batch["input_ids"], batch["image_grid_thw"], None,
                                                        attention_mask=batch["attention_mask"])
        return positions

    # -- hooks -----------------------------------------------------------------------------
    def _stage_hooks(self, store: dict, batch, image_positions):
        handles = []
        if self.kind == "qwen":
            visual = self.model.model.visual
            window_index, _ = visual.get_window_index(batch["image_grid_thw"])
            reverse = torch.argsort(window_index)

            def merger_hook(module, args, output):
                merged = output.shape[0]
                store["E"] = args[0].reshape(merged, -1)[reverse].detach().to(torch.float16).cpu()
                store["P"] = output[reverse].detach().to(torch.float16).cpu()
            handles.append(visual.merger.register_forward_hook(merger_hook))
        else:
            def projector_hook(module, args, output):
                features = args[0]
                store["E"] = features.reshape(-1, features.shape[-1]).detach().to(torch.float16).cpu()
                store["P"] = output.reshape(-1, output.shape[-1]).detach().to(torch.float16).cpu()
            handles.append(self.model.model.multi_modal_projector.register_forward_hook(projector_hook))
        for layer in self.layers:
            def layer_hook(module, args, output, key=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                store[f"I{key}"] = hidden[0, image_positions].detach().to(torch.float16).cpu()
            handles.append(self.backend.layers[layer].register_forward_hook(layer_hook))
        return handles

    # -- one view ----------------------------------------------------------------------------
    @torch.inference_mode()
    def run_view(self, image, kwargs: dict, texts: list[str], capture: bool, score: bool = True,
                 verify: int = 0, cached: bool = True) -> dict:
        """Margins for ``texts`` on one view (none if not ``score``) and, if ``capture``, stage tokens.
        ``texts`` must be non-empty: the first text builds the prefix.

        ``cached=False`` scores every text with one uncached full forward (margins only), the numerical
        path of the read-back stores; used for int8 models where no prefix is shared (DASH-B)."""
        from transformers import DynamicCache
        if not cached:
            if capture:
                raise ValueError("Uncached scoring captures no stage tokens")
            margins = []
            n_image = None
            for text in (texts if score else []):
                batch = self.build(image, text, kwargs)
                ids = batch["input_ids"][0]
                n_image = int((ids == self.image_token).sum())
                if n_image == 0:
                    raise ValueError("No image tokens in the prompt")
                logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
                margins.append(margin_of(logits, self.backend.yes_ids, self.backend.no_ids))
            return {"margins": margins, "tokens": {}, "n_image_tokens": n_image or 0}
        first = self.build(image, texts[0], kwargs)
        ids = first["input_ids"]
        image_positions = (ids[0] == self.image_token).nonzero().flatten()
        if len(image_positions) == 0:
            raise ValueError("No image tokens in the prompt")
        if not torch.equal(image_positions, torch.arange(int(image_positions[0]), int(image_positions[-1]) + 1,
                                                         device=image_positions.device)):
            raise ValueError("Image tokens are not contiguous")
        k = int(image_positions[-1]) + 1
        extra = {key: value for key, value in first.items() if key not in ("input_ids", "attention_mask")}
        store: dict = {}
        handles = self._stage_hooks(store, first, image_positions) if capture else []
        cache = DynamicCache()
        positions = self._positions(first)
        prefix = {"input_ids": ids[:, :k], "attention_mask": first["attention_mask"][:, :k], **extra,
                  "past_key_values": cache, "use_cache": True, "logits_to_keep": 1,
                  "cache_position": torch.arange(k, device=ids.device)}
        if positions is not None:
            prefix["position_ids"] = positions[..., :k]
        try:
            self.model(**prefix)
        finally:
            for handle in handles:
                handle.remove()
        if capture:
            if store["P"].shape[0] != len(image_positions):
                raise ValueError(f"Projector tokens {store['P'].shape[0]} != image tokens {len(image_positions)}")
        margins = []
        for j, text in enumerate(texts if score else []):
            batch = first if j == 0 else self.build(image, text, kwargs)
            full_ids = batch["input_ids"]
            if not torch.equal(full_ids[:, :k], ids[:, :k]):
                raise ValueError("Question changes the image prefix; prefix caching would be wrong")
            length = full_ids.shape[1]
            step = {"input_ids": full_ids[:, k:], "attention_mask": torch.ones_like(full_ids),
                    "past_key_values": cache, "use_cache": True, "logits_to_keep": 1,
                    "cache_position": torch.arange(k, length, device=full_ids.device)}
            if positions is not None:
                step["position_ids"] = self._positions(batch)[..., k:]
            logits = self.model(**step).logits[0, -1]
            cache.crop(k)
            margin = margin_of(logits, self.backend.yes_ids, self.backend.no_ids)
            if self.verified < verify:
                full = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
                diff = abs(margin_of(full, self.backend.yes_ids, self.backend.no_ids) - margin)
                self.max_abs_diff = max(self.max_abs_diff, diff)
                self.verified += 1
                if diff > self.tol:
                    raise ValueError(f"Prefix-cached margin differs from the full forward by {diff:.4f}")
            margins.append(margin)
        return {"margins": margins, "tokens": store, "n_image_tokens": len(image_positions)}


# --- storage ------------------------------------------------------------------------------------

def image_plan(rows) -> list[dict]:
    """Images in first-appearance order with the indices of their questions."""
    plan, where = [], {}
    for index, row in enumerate(rows):
        key = row["image"]
        if key not in where:
            where[key] = len(plan)
            plan.append({"image": key, "image_id": row["image_id"], "questions": []})
        plan[where[key]]["questions"].append(index)
    return plan


class RaggedStore:
    """Per (model, config, split): margins per question and per pass, and ragged stage tokens per image.

    Chunks of ``chunk`` images are written atomically and skipped on resume.
    """

    CODE = (Path(__file__), Path(__file__).with_name("om_views.py"))

    def __init__(self, directory: Path, rows, *, model: str, config: str, stages: list[str], n_pass: int,
                 chunk: int = 50, readonly: bool = False):
        """``readonly``: open an existing store for analysis. Every data field must still match; the code
        hashes are then provenance only (a writer, or a resumed run, requires identical code)."""
        self.dir = Path(directory)
        if readonly and not (self.dir / "meta.json").exists():
            raise ValueError(f"No store at {self.dir}")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows, self.plan, self.stages, self.n_pass, self.chunk = rows, image_plan(rows), list(stages), n_pass, chunk
        self.count = (len(self.plan) + chunk - 1) // chunk
        meta = {"model": model, "config": config, "stages": self.stages, "n_pass": n_pass, "chunk": chunk,
                "questions": len(rows), "question_ids": fingerprint([r["sample_id"] for r in rows]),
                "images": len(self.plan), "image_ids": fingerprint([p["image"] for p in self.plan]),
                "code_sha256": {p.name: sha256(p) for p in self.CODE}}
        path = self.dir / "meta.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if readonly:
                stored = {k: v for k, v in stored.items() if k != "code_sha256"}
                meta = {k: v for k, v in meta.items() if k != "code_sha256"}
            if stored != meta:
                raise ValueError(f"Store {self.dir} was built with different inputs or code:\n{stored}\nvs\n{meta}")
        else:
            path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def images_of(self, i: int) -> list[dict]:
        return self.plan[i * self.chunk:(i + 1) * self.chunk]

    def _path(self, name: str, i: int) -> Path:
        return self.dir / f"{name}_{i:05d}.npy"

    def _names(self):
        return ["margins", "qindex", "ntok"] + [s for s in self.stages] + [f"{s}_offsets" for s in self.stages]

    def pending(self) -> list[int]:
        return [i for i in range(self.count) if not all(self._path(n, i).exists() for n in self._names())]

    @staticmethod
    def _save(path: Path, array: np.ndarray):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as handle:
            np.save(handle, array)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def write(self, i: int, margins: np.ndarray, qindex: np.ndarray, ntok: np.ndarray, tokens: dict):
        images = self.images_of(i)
        expected = sum(len(p["questions"]) for p in images)
        if margins.shape != (expected, self.n_pass) or qindex.shape != (expected,) or ntok.shape != (len(images),):
            raise ValueError(f"Chunk {i}: bad shapes {margins.shape} {qindex.shape} {ntok.shape}")
        for stage in self.stages:  # stage arrays first; margins last marks the chunk complete
            parts = tokens[stage]
            if len(parts) != len(images):
                raise ValueError(f"Chunk {i}: {len(parts)} {stage} arrays for {len(images)} images")
            offsets = np.cumsum([0] + [len(p) for p in parts]).astype(np.int64)
            self._save(self._path(f"{stage}_offsets", i), offsets)
            self._save(self._path(stage, i), np.concatenate(parts).astype(np.float16))
        self._save(self._path("ntok", i), ntok.astype(np.int64))
        self._save(self._path("qindex", i), qindex.astype(np.int64))
        self._save(self._path("margins", i), margins.astype(np.float32))

    def _complete(self):
        if self.pending():
            raise ValueError(f"Store {self.dir} is incomplete: {len(self.pending())} chunks pending")

    def load_margins(self) -> np.ndarray:
        """[n_questions, n_pass] in row order."""
        self._complete()
        out = np.full((len(self.rows), self.n_pass), np.nan)
        for i in range(self.count):
            out[np.load(self._path("qindex", i))] = np.load(self._path("margins", i))
        if np.isnan(out).any():
            raise ValueError(f"Store {self.dir} misses some question margins")
        return out

    def load_ntok(self) -> np.ndarray:
        self._complete()
        return np.concatenate([np.load(self._path("ntok", i)) for i in range(self.count)])

    def load_stage(self, stage: str) -> tuple[np.ndarray, np.ndarray]:
        """(tokens [sum_n, D] float16, offsets [n_images + 1]) in image-plan order."""
        self._complete()
        arrays, offsets, base = [], [0], 0
        for i in range(self.count):
            arrays.append(np.load(self._path(stage, i)))
            local = np.load(self._path(f"{stage}_offsets", i))
            offsets.extend((local[1:] + base).tolist())
            base += int(local[-1])
        return np.concatenate(arrays), np.asarray(offsets, dtype=np.int64)
