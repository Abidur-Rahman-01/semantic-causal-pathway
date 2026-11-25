"""Reproduction of the 'Encoded Answer Signal' (EAS) of arXiv 2610.00024 and its null controls.

EAS for an item and a target answer y: there is a layer l in a window whose raw logit-lens
distribution softmax(W_U * finalnorm(h_l)) has its full-vocabulary argmax in the token set
of y (last prompt token). Errors are then sorted by Algorithm 1 of the paper:
Prior-Override (PO) if the prediction is the model's prior answer, else Encoded-but-
Disconnected (EBD) if EAS(gold) holds, else Perception Failure (PF).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def answer_token_sets(tokenizer) -> dict:
    """All single tokens whose decoded text, stripped and lower-cased, is exactly 'yes' / 'no'."""
    sets = {"yes": set(), "no": set()}
    for token in range(len(tokenizer)):
        text = tokenizer.decode([token]).strip().lower()
        if text in sets:
            sets[text].add(token)
    return sets


@torch.no_grad()
def lens_argmax(H, norm_weight, eps: float, W: torch.Tensor, device="cuda", chunk: int = 512) -> np.ndarray:
    """Full-vocabulary logit-lens argmax. H: [n, k, D] residual streams; W: [V, D] unembedding."""
    W = W.to(device=device, dtype=torch.float32)
    weight = torch.as_tensor(np.asarray(norm_weight, dtype=np.float32), device=device)
    n, k, d = H.shape
    out = np.empty((n, k), dtype=np.int64)
    for start in range(0, n, chunk):
        x = torch.as_tensor(np.asarray(H[start:start + chunk], dtype=np.float32), device=device)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
        out[start:start + chunk] = (x @ W.T).argmax(-1).cpu().numpy()
    return out


def eas_hits(argmax: np.ndarray, targets) -> np.ndarray:
    """argmax: [n, k] token ids over the window; targets: per-item set of token ids."""
    return np.array([bool(set(row.tolist()) & target) for row, target in zip(argmax, targets)])


def classify(pred_yes, eas_gold_hit, prior: str) -> np.ndarray:
    """Algorithm 1 of arXiv 2610.00024 for error items: PO / EBD / PF."""
    pred_yes, hit = np.asarray(pred_yes, bool), np.asarray(eas_gold_hit, bool)
    is_prior = pred_yes if prior == "yes" else ~pred_yes
    return np.where(is_prior, "PO", np.where(hit, "EBD", "PF"))


def load_unembedding(snapshot: Path) -> torch.Tensor:
    """Output unembedding W_U [V, D] from a local safetensors checkpoint (tied embeddings allowed)."""
    from safetensors import safe_open
    weight_map = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    for name in ("language_model.lm_head.weight", "lm_head.weight", "model.embed_tokens.weight",
                 "language_model.model.embed_tokens.weight"):
        if name in weight_map:
            with safe_open(snapshot / weight_map[name], framework="pt") as handle:
                return handle.get_tensor(name)
    raise KeyError(f"No unembedding found in {snapshot}")
