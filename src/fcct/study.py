"""Rethinking FCCT/IRI: multi-model, resumable study stages.

Every stage appends one JSON line per question and skips questions already
done. Each output has a ``.meta.json`` signature (method spec, protocol, model,
manifest, code hashes); resuming with a different signature is refused.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .core import IRI, select_layers
from .io import append_jsonl, fingerprint, read_jsonl, read_results, sha256, write_json, write_jsonl
from .llava import pixel_noise

STUDY_CODE = ("src/fcct/core.py", "src/fcct/llava.py", "src/fcct/qwen.py", "src/fcct/study.py", "src/fcct/io.py")


def sample_seed(*parts) -> int:
    return int(fingerprint(list(parts))[:16], 16) % 2**63


# --------------------------------------------------------------------------- data

def article(name: str) -> str:
    return "an" if name[0].lower() in "aeiou" else "a"


def build_valset(repo: Path, study: dict) -> dict:
    """POPE-style held-out questions on the 500 tracing images (disjoint from POPE).

    Per image: up to k present categories (yes) and, for each, one absent
    category (no), cycling random / popular / adversarial negative sampling as
    in POPE. Co-occurrence and frequency use COCO val2014 annotations excluding
    the POPE images. Used only for lambda selection and mechanism analysis.
    """
    root = repo / "data/fcct"
    coco = json.loads((root / "sources/instances_val2014.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    present = defaultdict(set)
    for a in coco["annotations"]:
        if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
            present[a["image_id"]].add(a["category_id"])
    pope_images = {r["image_id"] for r in read_jsonl(root / "pope.jsonl")}
    trace = read_jsonl(root / "trace.jsonl")
    images = sorted({r["image_id"] for r in trace})
    if pope_images & set(images):
        raise ValueError("Validation images overlap POPE")
    pool = [i for i in present if i not in pope_images]
    frequency = Counter(c for i in pool for c in present[i])
    cooccur = defaultdict(Counter)
    for i in pool:
        for a in present[i]:
            for b in present[i]:
                if a != b:
                    cooccur[a][b] += 1
    meta = {r["image_id"]: (r["image"], r["image_sha256"]) for r in trace}
    rng = random.Random(study["seed"])
    rows = []
    for image_id in images:
        cats = sorted(present[image_id])
        positives = rng.sample(cats, min(study["val"]["positives_per_image"], len(cats)))
        absent = [c for c in sorted(names) if c not in present[image_id]]
        used = set()
        for index, positive in enumerate(positives):
            kind = ("random", "popular", "adversarial")[index % 3]
            candidates = [c for c in absent if c not in used]
            if kind == "random":
                negative = rng.choice(candidates)
            elif kind == "popular":
                negative = max(candidates, key=lambda c: (frequency[c], -c))
            else:
                score = Counter()
                for p in present[image_id]:
                    score.update(cooccur[p])
                negative = max(candidates, key=lambda c: (score[c], frequency[c], -c))
            used.add(negative)
            for cat, label, sampling in ((positive, "yes", "present"), (negative, "no", kind)):
                name = names[cat]
                rows.append({"sample_id": f"val-{image_id}-{cat}", "image_id": image_id, "image": meta[image_id][0],
                             "image_sha256": meta[image_id][1], "object": name, "label": label, "split": sampling,
                             "question": f"Is there {article(name)} {name} in the image?"})
    write_jsonl(root / "val.jsonl", rows)
    card = {"questions": len(rows), "images": len(images), "yes": sum(r["label"] == "yes" for r in rows),
            "negatives": Counter(r["split"] for r in rows if r["label"] == "no"), "overlap_with_pope_images": 0,
            "sha256": sha256(root / "val.jsonl")}
    write_json(root / "val_card.json", card)
    return card


# ----------------------------------------------------------------------- methods

def layer_sets(profile, mode, k_source=3, k_target=10, layers=None, seed=0):
    """Source/target layers for a location ablation (uniform-weight family)."""
    n = len(profile["rr"]["attention"])
    result = {}
    for c in ("attention", "mlp"):
        rr = profile["rr"][c]
        if mode == "random":
            rng = random.Random(fingerprint([seed, c]))
            result[c] = {"sources": sorted(rng.sample(range(n), k_source)),
                         "targets": sorted(rng.sample(range(n), k_target))}
        else:
            window = list(range(0, 10)) if mode == "first10" else list(range(n - 10, n))
            ranked = sorted(window, key=lambda i: (-rr[i], i))
            result[c] = {"sources": sorted(ranked[:k_source]), "targets": window}
    return result


def method_specs(profile, multiplier, grid=()):
    """All named methods. Lambda base is the paper value for the model family."""
    base = {"kind": "iri", "k_source": 3, "k_target": 10, "normalize": True, "attn": 1.0, "mlp": 1.0}
    c_iri = {**base, "weighting": "max_normalized", "m": multiplier}
    specs = {
        "regular": {"kind": "plain"},
        "iri_paper": {**base, "weighting": "raw", "m": 1.0},
        "iri_uniform": {**base, "weighting": "uniform", "m": 1.0},
        "c_iri": c_iri,
        "vcd": {"kind": "vcd"},
        # Component / structure ablations of C-IRI (cf. paper Table 6).
        "c_iri_attn_only": {**c_iri, "mlp": 0.0},
        "c_iri_mlp_only": {**c_iri, "attn": 0.0},
        "c_iri_no_norm": {**c_iri, "normalize": False},
        "c_iri_src1": {**c_iri, "k_source": 1},
        "c_iri_src5": {**c_iri, "k_source": 5},
        "c_iri_tgt5": {**c_iri, "k_target": 5},
        "c_iri_tgt15": {**c_iri, "k_target": 15},
        # Location ablations: uniform weights isolate where to inject.
        "loc_first10": {**base, "weighting": "uniform", "m": 1.0, "layers": layer_sets(profile, "first10")},
        "loc_last10": {**base, "weighting": "uniform", "m": 1.0, "layers": layer_sets(profile, "last10")},
        "loc_random_a": {**base, "weighting": "uniform", "m": 1.0, "layers": layer_sets(profile, "random", seed=1)},
        "loc_random_b": {**base, "weighting": "uniform", "m": 1.0, "layers": layer_sets(profile, "random", seed=2)},
    }
    for m in grid:
        specs[f"c_iri_m{m:g}"] = {**c_iri, "m": float(m)}
    return specs


def build_intervention(backend, profile, spec, lam):
    if spec["kind"] != "iri":
        return None
    return IRI(backend.layers, profile["rr"], k_source=spec["k_source"], k_target=spec["k_target"],
               attention_scale=lam[0] * spec["m"] * spec["attn"], mlp_scale=lam[1] * spec["m"] * spec["mlp"],
               normalize=spec["normalize"], rr_weighting=spec["weighting"], layer_override=spec.get("layers"))


def diffusion_noise(pixels, step, seed):
    """VCD's forward-diffusion corruption of the normalized image tensor (1000-step sigmoid schedule)."""
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (0.5e-2 - 1e-5) + 1e-5
    alpha_bar = torch.cumprod(1 - betas, dim=0)[step]
    noise = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    noisy = alpha_bar.sqrt() * pixels.float().cpu() + (1 - alpha_bar).sqrt() * noise
    return noisy.to(device=pixels.device, dtype=pixels.dtype)


def vcd_logits(clean, noisy, alpha, beta):
    """VCD contrast with adaptive plausibility constraint (Leng et al. 2024)."""
    cd = (1 + alpha) * clean - alpha * noisy
    return cd.masked_fill(clean < math.log(beta) + clean.max(), -float("inf"))


@torch.inference_mode()
def vcd_generate(backend, batch, noisy_pixels, max_new_tokens, protocol, seed, alpha, beta):
    """Token-by-token VCD with two KV caches (LLaVA backend)."""
    model, eos = backend.model, backend.processor.tokenizer.eos_token_id
    if protocol.get("do_sample"):
        torch.manual_seed(seed)
    out = model(**batch, use_cache=True)
    out_cd = model(**{**batch, "pixel_values": noisy_pixels}, use_cache=True)
    tokens = []
    for _ in range(max_new_tokens):
        scores = vcd_logits(out.logits[0, -1].float(), out_cd.logits[0, -1].float(), alpha, beta)
        if protocol.get("do_sample"):
            probs = torch.softmax(scores / protocol["temperature"], dim=-1)
            token = int(torch.multinomial(probs, 1))
        else:
            token = int(scores.argmax())
        if token == eos:
            break
        tokens.append(token)
        step = torch.tensor([[token]], device=backend.device)
        out = model(input_ids=step, past_key_values=out.past_key_values, use_cache=True)
        out_cd = model(input_ids=step, past_key_values=out_cd.past_key_values, use_cache=True)
    return backend.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------- running

class Runner:
    def __init__(self, repo: Path, study: dict, model_key: str, backend, profile: dict | None):
        self.repo, self.study, self.key, self.backend, self.profile = repo, study, model_key, backend, profile
        self.cfg = study["models"][model_key]
        self.out = repo / study.get("output_root", "outputs/rethink") / model_key
        self.out.mkdir(parents=True, exist_ok=True)
        self.code = {p: sha256(repo / p) for p in STUDY_CODE}

    def _open(self, path: Path, signature: dict, manifest: list[dict]):
        sig = fingerprint({**signature, "code": self.code, "model": self.key,
                           "manifest": fingerprint([r["sample_id"] for r in manifest])})
        meta = path.with_suffix(".meta.json")
        if meta.exists():
            stored = json.loads(meta.read_text(encoding="utf-8"))
            if stored["signature"] != sig:
                raise ValueError(f"Resume refused for {path}: inputs/code changed. Move the file away to rerun.")
        else:
            if path.exists():
                raise ValueError(f"{path} has no provenance sidecar")
            write_json(meta, {"signature": sig, **signature, "code": self.code, "model": self.key})
        done = {r["sample_id"] for r in read_results(path)} if path.exists() else set()
        return [r for r in manifest if r["sample_id"] not in done]

    def image(self, row):
        with Image.open(self.repo / "data/fcct" / row["image"]) as source:
            return source.convert("RGB")

    def _progress(self, label, index, total):
        if index % 250 == 0 or index == total:
            print(f"[{self.key}] {label} {index}/{total}", flush=True)

    def scores(self, name, spec, rows, path, lam, multiplier=None, noise_sigma=None):
        """First-token log p(Yes), log p(No) for a method (decoding-free)."""
        signature = {"stage": "scores", "method": name, "spec": spec, "lambda": lam, "noise_sigma": noise_sigma}
        pending = self._open(path, signature, rows)
        iri = build_intervention(self.backend, self.profile, spec, lam)
        vcd = self.study["vcd"]
        for index, row in enumerate(pending, 1):
            batch = self.backend.prepare(self.image(row), row["question"] + self.study["prompt_suffix"])
            pixels = None
            if noise_sigma is not None:
                pixels = pixel_noise(batch["pixel_values"], noise_sigma, sample_seed(self.study["seed"], row["sample_id"]))
            with iri.apply() if iri else nullcontext():
                logits = self.backend.logits(batch, pixels)
            if spec["kind"] == "vcd":
                noisy = diffusion_noise(batch["pixel_values"], vcd["noise_step"], sample_seed("vcd", row["sample_id"]))
                logits = vcd_logits(logits, self.backend.logits(batch, noisy), vcd["alpha"], vcd["beta"])
            logp = torch.log_softmax(logits, dim=-1)
            yes = float(torch.logsumexp(logp[self.backend.yes_ids], 0))
            no = float(torch.logsumexp(logp[self.backend.no_ids], 0))
            append_jsonl(path, {"sample_id": row["sample_id"], "split": row["split"], "label": row["label"],
                                "lp_yes": max(yes, -1e4), "lp_no": max(no, -1e4),
                                "top_token": int(logits.argmax())})
            self._progress(f"scores {name} {path.parent.name}", index, len(pending))

    def generate(self, name, spec, protocol_name, rows, path, lam):
        protocol = self.study["protocols"][protocol_name]
        signature = {"stage": "generate", "method": name, "spec": spec, "protocol": protocol, "lambda": lam}
        pending = self._open(path, signature, rows)
        iri = build_intervention(self.backend, self.profile, spec, lam)
        vcd = self.study["vcd"]
        for index, row in enumerate(pending, 1):
            seed = sample_seed(protocol.get("seed", 0), row["sample_id"]) if protocol.get("do_sample") else None
            text = row["question"] + self.study["prompt_suffix"]
            batch = self.backend.prepare(self.image(row), text)
            if spec["kind"] == "vcd":
                noisy = diffusion_noise(batch["pixel_values"], vcd["noise_step"], sample_seed("vcd", row["sample_id"]))
                answer = vcd_generate(self.backend, batch, noisy, self.study["max_new_tokens"], protocol, seed,
                                      vcd["alpha"], vcd["beta"])
            else:
                with iri.apply() if iri else nullcontext():
                    answer = self.backend.generate_batch(batch, self.study["max_new_tokens"], protocol, seed)
            append_jsonl(path, {"sample_id": row["sample_id"], "split": row["split"], "label": row["label"],
                                "seed": seed, "answer": answer})
            self._progress(f"generate {name}/{protocol_name}", index, len(pending))

    def trace_last(self, rows, path, sigma, label):
        pending = self._open(path, {"stage": "trace_last", "sigma": sigma, "label": label}, rows)
        for index, row in enumerate(pending, 1):
            batch = self.backend.prepare(self.image(row), row["trace_question"])
            result = self.backend.trace_last(batch, sigma, sample_seed(self.study["seed"], row["sample_id"]))
            append_jsonl(path, {"sample_id": row["sample_id"], "image_id": row["image_id"], **result})
            self._progress(f"trace_last {label}", index, len(pending))


def fit_last_profile(path: Path, yes_ids, min_gap, layers):
    """Image-balanced last-token RR curves; keeps clean-correct questions with a gap."""
    by_component = {c: defaultdict(list) for c in ("attention", "mlp", "hidden")}
    kept = 0
    rows = read_results(path)
    for row in rows:
        gap = row["p_clean"] - row["p_corrupted"]
        if row["clean_top_token"] not in yes_ids or gap < min_gap:
            continue
        kept += 1
        for c, values in row["p_patched"].items():
            by_component[c][row["image_id"]].append([(v - row["p_corrupted"]) / gap for v in values])
    curves = {c: np.mean([np.mean(v, axis=0) for v in images.values()], axis=0).tolist()
              for c, images in by_component.items()} if kept else None
    return {"rr": {c: curves[c] for c in ("attention", "mlp")} if curves else None, "curves_last": curves,
            "kept_questions": kept, "processed_questions": len(rows), "images": len(by_component["attention"]),
            "aggregation": "mean over questions within image, then over images; no clipping", "layers": layers}
