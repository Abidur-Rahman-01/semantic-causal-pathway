"""LLaVA-1.5 adapter using pinned Hugging Face converted weights.

This is an independent HF implementation, not the unpublished author backend.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from .core import TOKEN_GROUPS

VICUNA_SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
                 "The assistant gives helpful, detailed, and polite answers to the human's questions.")


def prompt_for(question: str) -> str:
    return f"{VICUNA_SYSTEM} USER: <image>\n{question} ASSISTANT:"


def gaussian_corruption(image: Image.Image, sigma: float, seed: int) -> Image.Image:
    """RGB-space Gaussian noise, sigma in [0,1] units, followed by clipping.

    Kept for engineering checks. The tracing protocol uses
    ``pixel_noise`` (noise on the normalized CLIP input tensor, as in VCD).
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Noise sigma must be positive and finite")
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    noise = np.random.default_rng(seed).normal(0, sigma, array.shape)
    return Image.fromarray(np.rint(np.clip(array + noise, 0, 1) * 255).astype(np.uint8))


def pixel_noise(pixel_values: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """Add seeded N(0, sigma^2) noise to the normalized CLIP pixel tensor.

    The noise is drawn on CPU in float32 so it is identical across devices and
    resumes, then cast to the model dtype. The whole image is corrupted; the
    text prompt is untouched (paper: "Gaussian noise is added to the entire image").
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Noise sigma must be positive and finite")
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(pixel_values.shape, generator=generator, dtype=torch.float32)
    noisy = pixel_values.float().cpu() + sigma * noise
    return noisy.to(device=pixel_values.device, dtype=pixel_values.dtype)


class PrefixKV:
    """Minimal duck-typed HF cache for exact suffix recomputation.

    ``update`` prepends a fixed, per-layer key/value prefix (from the corrupted
    run) to the freshly computed suffix keys/values. With ``record=True`` it
    stores the full-sequence keys/values of a from-scratch run instead.
    """
    def __init__(self, keys=None, values=None, length=0, record=False):
        self.keys, self.values, self.length, self.record = keys, values, length, record
        self.saved_keys, self.saved_values = {}, {}

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if self.record:
            self.saved_keys[layer_idx], self.saved_values[layer_idx] = key, value
        if self.length:
            batch = key.shape[0]
            prefix_k = self.keys[layer_idx][:, :, :self.length].expand(batch, -1, -1, -1)
            prefix_v = self.values[layer_idx][:, :, :self.length].expand(batch, -1, -1, -1)
            key, value = torch.cat([prefix_k, key], dim=2), torch.cat([prefix_v, value], dim=2)
        return key, value


def object_patch_indices(image: Image.Image, boxes: list[list[float]], processor,
                         patch_size: int, grid: tuple[int, int]) -> list[int]:
    """Apply the vision processor's exact resize/crop geometry to a box mask.

    Include any patch overlapping any instance of the queried category. Boxes
    are COCO x,y,width,height in original-image coordinates. Nearest-neighbor
    mask interpolation is an explicit approximation to segmentation tokens.
    """
    mask = Image.new("RGB", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for x, y, width, height in boxes:
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError("Invalid object bounding box")
        # PIL rectangle has inclusive right/bottom coordinates.
        draw.rectangle((math.floor(x), math.floor(y), math.ceil(x + width) - 1,
                        math.ceil(y + height) - 1), fill="white")
    array = np.asarray(mask)
    if processor.do_resize:
        array = processor.resize(array, size=processor.size, resample=Image.Resampling.NEAREST)
    if processor.do_center_crop:
        array = processor.center_crop(array, size=processor.crop_size)
    rows, cols = grid
    if array.shape[:2] != (rows * patch_size, cols * patch_size):
        raise ValueError(f"Unexpected image geometry: {array.shape} vs {grid} * {patch_size}")
    occupied = array[..., 0].reshape(rows, patch_size, cols, patch_size).max(axis=(1, 3)) > 0
    return np.flatnonzero(occupied.ravel()).tolist()


def token_groups(image_positions: list[int], object_patches: list[int],
                 object_text: list[int], sequence_length: int) -> dict[str, list[int]]:
    if not image_positions or not object_patches or not object_text:
        raise ValueError("Object must have visible visual patches and textual tokens")
    if image_positions != list(range(min(image_positions), max(image_positions) + 1)):
        raise ValueError("Expected exactly one contiguous image-token sequence")
    if min(object_patches) < 0 or max(object_patches) >= len(image_positions):
        raise ValueError("Object patch index is out of range")
    if min(object_text) <= max(image_positions) or max(object_text) >= sequence_length - 1:
        raise ValueError("Object span must precede last token and follow image")
    objects = [image_positions[p] for p in object_patches]
    groups = {
        "early_visual": [p for p in image_positions if p < min(objects)],
        "object_visual": objects,
        "late_visual": [p for p in image_positions if p > max(objects)],
        "early_text": list(range(max(image_positions) + 1, min(object_text))),
        "object_text": object_text,
        "late_text": list(range(max(object_text) + 1, sequence_length - 1)),
        "last": [sequence_length - 1],
    }
    assert tuple(groups) == TOKEN_GROUPS
    return groups


class Llava15:
    def __init__(self, config: dict, *, local_files_only=True):
        from transformers import AutoTokenizer, CLIPImageProcessor, LlavaProcessor, LlavaForConditionalGeneration

        model_id, revision = config["model_id"], config["revision"]
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Model revision must be an immutable 40-character commit hash")
        # Pin the PIL/NumPy image transform while retaining tokenizer offsets.
        # A global use_fast=False would also request a slow SentencePiece
        # tokenizer, which cannot provide the offsets needed for object spans.
        options = {"revision": revision, "local_files_only": local_files_only}
        processor_config, _ = LlavaProcessor.get_processor_dict(model_id, **options)
        saved_options = {k: processor_config[k] for k in
                         ("patch_size", "vision_feature_select_strategy", "num_additional_image_tokens", "image_token")
                         if k in processor_config}
        self.processor = LlavaProcessor(
            image_processor=CLIPImageProcessor.from_pretrained(model_id, **options),
            tokenizer=AutoTokenizer.from_pretrained(model_id, use_fast=True, **options), **saved_options)
        dtype = {"float16": torch.float16, "float32": torch.float32,
                 "bfloat16": torch.bfloat16}[config["dtype"]]
        device = config["device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose a documented CPU configuration explicitly")
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=dtype,
            attn_implementation=config.get("attn_implementation", "sdpa"),
            local_files_only=local_files_only, low_cpu_mem_usage=True).to(device).eval()
        self.device, self.dtype = torch.device(device), dtype
        self.layers = self.model.model.language_model.layers
        if len(self.layers) != 32:
            raise ValueError("Expected LLaVA-1.5-7B's 32 decoder layers")
        self.patch_size = self.model.config.vision_config.patch_size
        if self.processor.patch_size != self.patch_size:
            raise ValueError("Processor/model patch sizes differ")
        self.image_token_id = self.model.config.image_token_index
        self.yes_text = config["yes_token"]
        ids = self.processor.tokenizer.encode(self.yes_text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"yes_token must encode to exactly one token, got {ids}")
        self.yes_token_id = ids[0]
        if self.yes_token_id != config["expected_yes_token_id"]:
            raise ValueError("Affirmative token ID differs from the frozen configuration")
        no_ids = self.processor.tokenizer.encode("No", add_special_tokens=False)
        if len(no_ids) != 1:
            raise ValueError(f"'No' must encode to one token, got {no_ids}")
        self.no_token_id = no_ids[0]
        # LLaVA answers "Yes"/"No" (one token each); these carry ~all first-token
        # mass (reported as yes_no_mass), so the answer sets are single tokens.
        self.yes_ids, self.no_ids = [self.yes_token_id], [self.no_token_id]
        self.name = "llava-1.5-7b"

    def batch(self, image: Image.Image, question: str, object_name: str | None = None):
        prompt = prompt_for(question)
        batch = self.processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
        groups = None
        if object_name is not None:
            image_positions = (batch["input_ids"][0] == self.image_token_id).nonzero().flatten().tolist()
            expanded = prompt.replace("<image>", "<image>" * len(image_positions))
            encoded = self.processor.tokenizer(expanded, return_offsets_mapping=True, return_tensors="pt")
            if not torch.equal(encoded["input_ids"], batch["input_ids"]):
                raise ValueError("Offset tokenizer does not align with processor image expansion")
            start = expanded.index(question) + question.index(object_name)
            end = start + len(object_name)
            groups = {"image_positions": image_positions,
                      "object_text": [i for i, (a, b) in enumerate(encoded["offset_mapping"][0].tolist())
                                      if a < end and b > start]}
        batch = {key: value.to(self.device) for key, value in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
        return batch, groups

    def groups(self, image, row, batch, spans):
        height, width = batch["pixel_values"].shape[-2:]
        grid = height // self.patch_size, width // self.patch_size
        if len(spans["image_positions"]) != grid[0] * grid[1]:
            raise ValueError("Visual tokens do not match the patch grid; CLS or tiling needs another adapter")
        patches = object_patch_indices(image, row["boxes"], self.processor.image_processor, self.patch_size, grid)
        return token_groups(spans["image_positions"], patches, spans["object_text"], batch["input_ids"].shape[1])

    @torch.inference_mode()
    def trace_batch(self, batch):
        """Cache the fixed vision projection once for all decoder patch runs."""
        return {"inputs_embeds": self.embed(batch), "attention_mask": batch["attention_mask"]}

    @torch.inference_mode()
    def embed(self, batch, pixel_values=None):
        """Token embeddings with projected CLIP features scattered into image slots."""
        backbone = self.model.model
        embeddings = backbone.get_input_embeddings()(batch["input_ids"])
        pixels = batch["pixel_values"] if pixel_values is None else pixel_values
        features = torch.cat(list(backbone.get_image_features(pixels)), dim=0)
        features = features.to(device=embeddings.device, dtype=embeddings.dtype)
        mask = backbone.get_placeholder_mask(batch["input_ids"], inputs_embeds=embeddings,
                                              image_features=features)
        return embeddings.masked_scatter(mask, features)

    @torch.inference_mode()
    def run_decoder(self, hidden, start_layer=0, prefix=None, record=None, patches=None,
                    capture_positions=None):
        """Run decoder layers ``start_layer..L-1`` on a suffix and return P(yes).

        ``hidden`` is the input of ``start_layer`` for absolute positions
        ``offset..T-1`` where ``offset = prefix.length`` (0 without a prefix).
        Attention is causal, so positions before the earliest restored position
        and layers before the restored layer are unchanged by a patch: reusing
        the corrupted run's prefix keys/values and layer input is exact up to
        floating-point summation order.

        ``record``: dict filled with per-layer inputs (``hidden_in``) and the
        run's full keys/values (``keys``/``values``); prefix-free runs only.
        ``patches``: one ``(component, rel_positions, values)`` per batch row,
        applied at ``start_layer``.
        ``capture_positions``: absolute positions whose attention/MLP/hidden
        outputs are copied to CPU for every layer (clean run).
        """
        from .core import _tensor, component_module
        language = self.model.model.language_model
        offset = prefix.length if prefix is not None else 0
        batch, length, _ = hidden.shape
        total = offset + length
        positions = torch.arange(offset, total, device=hidden.device)
        position_ids = positions.unsqueeze(0).expand(batch, -1)
        position_embeddings = language.rotary_emb(hidden, position_ids)
        keys = torch.arange(total, device=hidden.device)
        mask = (keys[None, :] <= positions[:, None])[None, None]  # bool, True = attend
        if language.config._attn_implementation == "eager":  # eager adds the mask to scores
            mask = torch.zeros(mask.shape, dtype=hidden.dtype, device=hidden.device).masked_fill(
                ~mask, torch.finfo(hidden.dtype).min)
        if record is not None and offset:
            raise ValueError("Recording requires a prefix-free run")
        cache = prefix if prefix is not None else PrefixKV(record=record is not None)
        handles, captured = [], {}
        try:
            if patches is not None:
                if len(patches) != batch:
                    raise ValueError("Need exactly one patch per batch row")
                layer = self.layers[start_layer]
                for component in ("attention", "mlp", "hidden"):
                    rows = [(i, p) for i, p in enumerate(patches) if p[0] == component]
                    if rows:
                        handles.append(component_module(layer, component).register_forward_hook(
                            _row_patch_hook(rows, length)))
            if capture_positions is not None:
                index = torch.tensor(capture_positions, device=hidden.device) - offset
                for layer_index in range(start_layer, len(self.layers)):
                    for component in ("attention", "mlp", "hidden"):
                        def hook(module, args, output, key=(layer_index, component)):
                            captured[key] = _tensor(output)[0, index].detach().to("cpu", copy=True)
                        handles.append(component_module(self.layers[layer_index], component)
                                       .register_forward_hook(hook))
            if record is not None:
                record["hidden_in"] = {}
            for layer_index in range(start_layer, len(self.layers)):
                if record is not None:
                    record["hidden_in"][layer_index] = hidden
                hidden = self.layers[layer_index](
                    hidden, attention_mask=mask, position_ids=position_ids, past_key_values=cache,
                    cache_position=positions, position_embeddings=position_embeddings)
        finally:
            for handle in handles:
                handle.remove()
        if record is not None:
            record["keys"], record["values"] = cache.saved_keys, cache.saved_values
        logits = self.model.lm_head(language.norm(hidden[:, -1:]))[:, 0].float()
        probabilities = torch.softmax(logits, dim=-1)
        result = {"p_yes": probabilities[:, self.yes_token_id].tolist(),
                  "top_token": logits.argmax(dim=-1).tolist()}
        if capture_positions is not None:
            result["captured"] = captured
        return result

    @torch.inference_mode()
    def probability(self, batch):
        # Compute the distribution at the next-token position only. Never
        # teacher-force the target or renormalize into a yes/no candidate set.
        output = self.model(**batch, use_cache=False, logits_to_keep=1)
        return float(torch.softmax(output.logits[0, -1].float(), dim=-1)[self.yes_token_id])

    @torch.inference_mode()
    def generate(self, image, question, max_new_tokens, protocol=None, seed=None):
        """Generate an answer; ``protocol`` sets prompt suffix and decoding."""
        protocol = protocol or {"do_sample": False}
        batch, _ = self.batch(image, question + protocol.get("prompt_suffix", ""))
        length = batch["input_ids"].shape[1]
        options = {"do_sample": False, "num_beams": 1}
        if protocol.get("do_sample"):
            if seed is None:
                raise ValueError("Sampling protocols require an explicit per-sample seed")
            torch.manual_seed(seed)
            # top_k=0 disables HF's default top-k=50, matching VCD (top_k=None).
            options = {"do_sample": True, "num_beams": 1, "temperature": protocol["temperature"],
                       "top_p": protocol["top_p"], "top_k": 0}
        output = self.model.generate(**batch, **options, max_new_tokens=max_new_tokens, use_cache=True,
                                     pad_token_id=self.processor.tokenizer.pad_token_id)
        return self.processor.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()


def _row_patch_hook(rows, length):
    """Forward hook restoring clean values in selected rows/positions only."""
    from .core import _replace, _tensor

    def hook(module, args, output):
        tensor = _tensor(output)
        patched = tensor.clone()
        for row, (_, positions, values) in rows:
            if not positions or min(positions) < 0 or max(positions) >= length:
                raise ValueError("Invalid or empty patch positions")
            if values.shape != (len(positions), tensor.shape[-1]):
                raise ValueError("Clean and corrupted activation shapes differ")
            patched[row, positions] = values.to(device=tensor.device, dtype=tensor.dtype)
        return _replace(output, patched)
    return hook


# --- Common study interface (shared with fcct.qwen.QwenVL) -----------------

def _llava_prepare(self, image, text):
    """Device batch for one image and one user text (already including any suffix)."""
    return self.batch(image, text)[0]


@torch.inference_mode()
def _llava_logits(self, batch, pixel_values=None):
    """Full-vocabulary next-token logits after the prompt (float32)."""
    inputs = dict(batch)
    if pixel_values is not None:
        inputs["pixel_values"] = pixel_values
    return self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()


@torch.inference_mode()
def _llava_generate_batch(self, batch, max_new_tokens, protocol, seed):
    length = batch["input_ids"].shape[1]
    options = {"do_sample": False, "num_beams": 1}
    if protocol.get("do_sample"):
        torch.manual_seed(seed)
        options = {"do_sample": True, "num_beams": 1, "temperature": protocol["temperature"],
                   "top_p": protocol["top_p"], "top_k": 0}
    output = self.model.generate(**batch, **options, max_new_tokens=max_new_tokens, use_cache=True,
                                 repetition_penalty=1.0, pad_token_id=self.processor.tokenizer.pad_token_id)
    return self.processor.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()


@torch.inference_mode()
def _llava_trace_last(self, batch, sigma, seed):
    """Last-token restoration RR for attention/MLP/hidden at every layer (exact suffix runs)."""
    length = batch["input_ids"].shape[1]
    clean = self.run_decoder(self.embed(batch), capture_positions=[length - 1])
    record = {}
    noisy = pixel_noise(batch["pixel_values"], sigma, seed)
    corrupt = self.run_decoder(self.embed(batch, noisy), record=record)
    result = {"p_clean": clean["p_yes"][0], "p_corrupted": corrupt["p_yes"][0],
              "clean_top_token": clean["top_token"][0], "p_patched": {c: [] for c in ("attention", "mlp", "hidden")}}
    components = ("attention", "mlp", "hidden")
    for layer in range(len(self.layers)):
        hidden = record["hidden_in"][layer][:, length - 1:].expand(3, -1, -1)
        patches = [(c, [0], clean["captured"][layer, c]) for c in components]
        out = self.run_decoder(hidden, layer, PrefixKV(record["keys"], record["values"], length - 1), patches=patches)
        for c, value in zip(components, out["p_yes"]):
            result["p_patched"][c].append(value)
    return result


Llava15.prepare = _llava_prepare
Llava15.logits = _llava_logits
Llava15.generate_batch = _llava_generate_batch
Llava15.trace_last = _llava_trace_last
