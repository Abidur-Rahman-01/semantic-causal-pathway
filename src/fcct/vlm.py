"""Model registry and a generic Hugging Face VLM backend for the latent-knowledge audit.

``GenericVLM`` exposes the phase-1 backend interface (``prepare``, ``logits``, ``layers``,
``model``, ``yes_ids``/``no_ids``, ``dtype``, ``processor``) for any AutoModelForImageTextToText
checkpoint, optionally in int8. The phase-1 models (llava, qwen) keep their original backends
so their feature stores and rethink signatures stay valid.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .rb_eas import answer_token_sets

MODELS = {
    "llava": {"repo": "llava-hf/llava-1.5-7b-hf", "revision": "b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
              "precision": "fp16", "paper_window": (12, 24), "paper_layers": 32, "prior": "yes", "backend": "llava"},
    "qwen": {"repo": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
             "precision": "bf16", "paper_window": (10, 21), "paper_layers": 28, "prior": "no", "backend": "qwen"},
    "qwen7b": {"repo": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
               "precision": "int8", "paper_window": (10, 21), "paper_layers": 28, "prior": "no", "backend": "generic",
               "skip_int8": ["lm_head", "visual"]},
    # Quantisation control: Qwen2.5-VL-3B with the 7B's int8 recipe and the bf16 backend's answer tokens.
    "qwen3b_int8": {"repo": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
                    "precision": "int8", "paper_window": (10, 21), "paper_layers": 28, "prior": "no",
                    "backend": "generic", "skip_int8": ["lm_head", "visual"], "answer_forms": "qwen"},
    "internvl": {"repo": "OpenGVLab/InternVL3-8B-hf", "revision": "259a3b64a14623c0ec91a045cb43f7c5af5fa6af",
                 "precision": "int8", "paper_window": (6, 26), "paper_layers": 28, "prior": "no", "backend": "generic",
                 "skip_int8": ["lm_head", "vision_tower", "multi_modal_projector"]},
}


def answer_id_lists(tokenizer) -> tuple[list[int], list[int]]:
    sets = answer_token_sets(tokenizer)
    return sorted(sets["yes"]), sorted(sets["no"])


def snapshot_path(root: Path, key: str) -> Path:
    cfg = MODELS[key]
    return root / ".venv/hf_home/hub" / ("models--" + cfg["repo"].replace("/", "--")) / "snapshots" / cfg["revision"]


class GenericVLM:
    def __init__(self, key: str, *, local_files_only: bool = True):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        cfg = MODELS[key]
        options = {"revision": cfg["revision"], "local_files_only": local_files_only}
        self.processor = AutoProcessor.from_pretrained(cfg["repo"], **options)
        kwargs = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        if cfg["precision"] == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=cfg["skip_int8"])
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForImageTextToText.from_pretrained(cfg["repo"], **options, **kwargs).eval()
        if cfg["precision"] != "int8":
            self.model.to("cuda")
        self.device, self.dtype = torch.device("cuda"), torch.bfloat16
        self.layers = self.model.model.language_model.layers
        if not torch.is_floating_point(self.model.lm_head.weight):
            raise ValueError("lm_head is quantized; the logit lens needs a float unembedding")
        self.yes_ids, self.no_ids = answer_id_lists(self.processor.tokenizer)
        if cfg.get("answer_forms") == "qwen":  # the exact answer sets of fcct.qwen.QwenVL
            encode = lambda w: self.processor.tokenizer.encode(w, add_special_tokens=False)
            self.yes_ids = sorted({encode(w)[0] for w in ("Yes", "yes", " Yes", " yes")})
            self.no_ids = sorted({encode(w)[0] for w in ("No", "no", " No", " no")})
        self.name = key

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


def load_backend(key: str, root: Path):
    cfg = MODELS[key]
    if cfg["backend"] == "llava":
        from .llava import Llava15
        config = json.loads((root / "configs/fcct_llava15.json").read_text(encoding="utf-8"))
        config["attn_implementation"] = "sdpa"
        return Llava15(config)
    if cfg["backend"] == "qwen":
        from .qwen import QwenVL
        study = json.loads((root / "configs/rethink.json").read_text(encoding="utf-8"))
        return QwenVL(study["models"]["qwen"])
    return GenericVLM(key)
