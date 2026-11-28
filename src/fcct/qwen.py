"""Qwen2.5-VL adapter exposing the study interface shared with ``Llava15``.

Qwen2.5-VL uses dynamic resolution and 3-D multimodal RoPE, so tracing runs the
language model directly on cached input embeddings and precomputed 3-D position
ids. Last-token restorations are batched: each batch row restores one
(layer, component) pair through a row-specific forward hook, which is exact
because rows never interact.
"""
from __future__ import annotations

import torch

from .core import component_module
from .llava import _row_patch_hook, pixel_noise

COMPONENTS = ("attention", "mlp", "hidden")


class QwenVL:
    def __init__(self, config: dict, *, local_files_only=True):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        model_id, revision = config["model_id"], config["revision"]
        options = {"revision": revision, "local_files_only": local_files_only}
        self.processor = AutoProcessor.from_pretrained(model_id, **options)
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[config["dtype"]]
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, attn_implementation=config.get("attn_implementation", "sdpa"),
            low_cpu_mem_usage=True, **options).to(config["device"]).eval()
        self.device, self.dtype = torch.device(config["device"]), dtype
        self.layers = self.model.model.language_model.layers
        tokenizer = self.processor.tokenizer
        # Qwen2.5-VL answers "yes"/"no" in lowercase under the POPE one-word prompt
        # and "Yes"/"No" under others, so an answer is the set of its surface forms.
        words = {"yes": ("Yes", "yes", " Yes", " yes"), "no": ("No", "no", " No", " no")}
        ids = {k: [tokenizer.encode(w, add_special_tokens=False) for w in forms] for k, forms in words.items()}
        if any(len(t) != 1 for forms in ids.values() for t in forms):
            raise ValueError(f"Answer surface forms must be single tokens: {ids}")
        self.yes_ids = sorted({t[0] for t in ids["yes"]})
        self.no_ids = sorted({t[0] for t in ids["no"]})
        self.yes_token_id, self.no_token_id = ids["yes"][0][0], ids["no"][0][0]
        self.name = "qwen2.5-vl-3b"

    def prepare(self, image, text):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        batch = self.processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
        return batch

    @torch.inference_mode()
    def logits(self, batch, pixel_values=None):
        inputs = dict(batch)
        if pixel_values is not None:
            inputs["pixel_values"] = pixel_values
        return self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    @torch.inference_mode()
    def generate_batch(self, batch, max_new_tokens, protocol, seed):
        length = batch["input_ids"].shape[1]
        # Explicit options override Qwen's generation_config defaults
        # (which enable sampling with top_k=1 and repetition penalty 1.05).
        if protocol.get("do_sample"):
            torch.manual_seed(seed)
            options = {"do_sample": True, "temperature": protocol["temperature"], "top_p": protocol["top_p"], "top_k": 0}
        else:
            options = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        output = self.model.generate(**batch, **options, num_beams=1, repetition_penalty=1.0,
                                     max_new_tokens=max_new_tokens, use_cache=True,
                                     pad_token_id=self.processor.tokenizer.pad_token_id)
        return self.processor.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def _embed(self, batch, pixel_values=None):
        backbone = self.model.model
        embeddings = backbone.get_input_embeddings()(batch["input_ids"])
        pixels = batch["pixel_values"] if pixel_values is None else pixel_values
        features = torch.cat(backbone.get_image_features(pixels, batch["image_grid_thw"]), dim=0)
        mask = (batch["input_ids"] == self.model.config.image_token_id).unsqueeze(-1).expand_as(embeddings)
        return embeddings.masked_scatter(mask, features.to(embeddings.dtype))

    @torch.inference_mode()
    def _run(self, embeds, positions):
        """Language model on (B, T, D) embeddings; returns P(yes) per row."""
        language = self.model.model.language_model
        batch = embeds.shape[0]
        out = language(inputs_embeds=embeds, position_ids=positions.expand(-1, batch, -1), use_cache=False)
        logits = self.model.lm_head(out.last_hidden_state[:, -1]).float()
        probs = torch.softmax(logits, dim=-1)
        return probs[:, self.yes_ids].sum(-1).tolist(), logits.argmax(-1).tolist()

    @torch.inference_mode()
    def trace_last(self, batch, sigma, seed, rows_per_batch=12):
        """Last-token restoration RR for attention/MLP/hidden at every layer."""
        positions, _ = self.model.model.get_rope_index(batch["input_ids"], batch["image_grid_thw"], None,
                                                        attention_mask=batch["attention_mask"])
        clean_embeds = self._embed(batch)
        captured, handles = {}, []
        try:
            for index, layer in enumerate(self.layers):
                for component in COMPONENTS:
                    def hook(module, args, output, key=(index, component)):
                        value = output[0] if isinstance(output, tuple) else output
                        captured[key] = value[0, -1:].detach().clone()
                    handles.append(component_module(layer, component).register_forward_hook(hook))
            p_clean, top = self._run(clean_embeds, positions)
        finally:
            for handle in handles:
                handle.remove()
        noisy = pixel_noise(batch["pixel_values"], sigma, seed)
        corrupt_embeds = self._embed(batch, noisy)
        p_corrupt, _ = self._run(corrupt_embeds, positions)
        length = corrupt_embeds.shape[1]
        jobs = [(layer, component) for layer in range(len(self.layers)) for component in COMPONENTS]
        patched = {}
        for start in range(0, len(jobs), rows_per_batch):
            chunk = jobs[start:start + rows_per_batch]
            handles = []
            try:
                by_module = {}
                for row, (layer, component) in enumerate(chunk):
                    by_module.setdefault((layer, component), []).append(
                        (row, (component, [length - 1], captured[layer, component])))
                for (layer, component), rows in by_module.items():
                    handles.append(component_module(self.layers[layer], component).register_forward_hook(
                        _row_patch_hook(rows, length)))
                values, _ = self._run(corrupt_embeds.expand(len(chunk), -1, -1), positions)
            finally:
                for handle in handles:
                    handle.remove()
            patched.update(zip(chunk, values))
        return {"p_clean": p_clean[0], "p_corrupted": p_corrupt[0], "clean_top_token": top[0],
                "p_patched": {c: [patched[l, c] for l in range(len(self.layers))] for c in COMPONENTS}}
