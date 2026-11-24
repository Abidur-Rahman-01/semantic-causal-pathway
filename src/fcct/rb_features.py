"""Last-token residual-stream capture, logit-lens margins and resumable feature shards.

Works with any backend exposing ``model`` (HF VLM), ``layers`` (decoder layers),
``yes_ids`` / ``no_ids``, and ``model.model.language_model.norm`` (RMSNorm),
i.e. ``fcct.llava.Llava15`` and ``fcct.qwen.QwenVL``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .io import fingerprint, sha256


def _tensor(output):
    return output[0] if isinstance(output, tuple) else output


@torch.inference_mode()
def capture_last_token(backend, batch) -> tuple[np.ndarray, float]:
    """One forward pass. Returns ([L+1, D] float16 residual stream at the last prompt token
    -- index 0 is the input to layer 0, index i+1 the output of layer i -- and the
    output yes/no margin LSE(z_yes) - LSE(z_no))."""
    captured = {}

    def pre_hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        captured[0] = hidden[0, -1].detach().float().cpu()

    handles = [backend.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)]
    for index, layer in enumerate(backend.layers):
        def hook(module, args, output, key=index + 1):
            captured[key] = _tensor(output)[0, -1].detach().float().cpu()
        handles.append(layer.register_forward_hook(hook))
    try:
        logits = backend.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(backend.layers) + 1:
        raise RuntimeError("Hooks did not capture every layer")
    hidden = torch.stack([captured[i] for i in range(len(backend.layers) + 1)]).numpy().astype(np.float16)
    margin = float(torch.logsumexp(logits[backend.yes_ids], 0) - torch.logsumexp(logits[backend.no_ids], 0))
    return hidden, margin


def export_head(backend) -> dict:
    norm = backend.model.model.language_model.norm
    weight = backend.model.lm_head.weight
    return {"norm_weight": norm.weight.detach().float().cpu().numpy(),
            "eps": float(norm.variance_epsilon),
            "w_yes": weight[backend.yes_ids].detach().float().cpu().numpy(),
            "w_no": weight[backend.no_ids].detach().float().cpu().numpy()}


def _lse(x):
    m = x.max(-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]


def lens_margins(H, head: dict) -> np.ndarray:
    """Logit-lens yes/no margin per layer: final RMSNorm + lm_head rows, in float64."""
    H = np.asarray(H, dtype=np.float64)
    normed = H / np.sqrt((H * H).mean(-1, keepdims=True) + head["eps"]) * np.asarray(head["norm_weight"], np.float64)
    return _lse(normed @ np.asarray(head["w_yes"], np.float64).T) - _lse(normed @ np.asarray(head["w_no"], np.float64).T)


class ShardStore:
    """Fixed-size shards of features for an ordered row manifest; resumable and atomic."""

    CODE = Path(__file__)

    def __init__(self, directory: Path, rows, model: str, shard: int = 500):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ids = [r["sample_id"] for r in rows]
        self.shard = shard
        self.count = (len(self.ids) + shard - 1) // shard
        meta = {"model": model, "shard": shard, "rows": len(self.ids), "ids": fingerprint(self.ids),
                "code_sha256": sha256(self.CODE)}
        path = self.dir / "meta.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored != meta:
                raise ValueError(f"Feature store {self.dir} was built with different inputs: {stored} vs {meta}")
        else:
            path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _paths(self, i):
        return self.dir / f"hidden_{i:05d}.npy", self.dir / f"margins_{i:05d}.npy"

    def rows_of(self, i) -> slice:
        return slice(i * self.shard, min((i + 1) * self.shard, len(self.ids)))

    def pending_shards(self) -> list[int]:
        return [i for i in range(self.count) if not all(p.exists() for p in self._paths(i))]

    def write(self, i: int, hidden: np.ndarray, margins: np.ndarray):
        n = self.rows_of(i).stop - self.rows_of(i).start
        if hidden.shape[0] != n or margins.shape != (n,):
            raise ValueError(f"Shard {i} expects {n} rows, got {hidden.shape[0]} / {margins.shape}")
        for path, array in zip(self._paths(i)[::-1], (margins.astype(np.float32), hidden.astype(np.float16))):
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as handle:
                np.save(handle, array)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)

    def _complete(self):
        if self.pending_shards():
            raise ValueError(f"Feature store {self.dir} is incomplete: {self.pending_shards()}")

    def load_layer(self, layer: int) -> np.ndarray:
        self._complete()
        return np.concatenate([np.load(self._paths(i)[0], mmap_mode="r")[:, layer] for i in range(self.count)])

    def load_margins(self) -> np.ndarray:
        self._complete()
        return np.concatenate([np.load(self._paths(i)[1]) for i in range(self.count)]).astype(np.float64)

    def iter_hidden(self):
        """Yield full [n_i, L+1, D] shards in order (for the logit lens)."""
        self._complete()
        for i in range(self.count):
            yield np.load(self._paths(i)[0], mmap_mode="r")
