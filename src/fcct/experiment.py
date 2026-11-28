"""Resumable tracing, RR profile fitting, and paired POPE generation."""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import IMPLEMENTATION_VERSION
from .core import COMPONENTS, TOKEN_GROUPS, IRI, recovery_rate
from .data import validate_manifest
from .io import append_jsonl, environment, fingerprint, read_jsonl, read_results, sha256, write_json
from .llava import PrefixKV, pixel_noise

VISUAL_GROUPS = ("early_visual", "object_visual", "late_visual")
TEXT_GROUPS = ("early_text", "object_text", "late_text", "last")
TRACE_STATUSES = ("complete", "excluded_object_outside_crop", "excluded_clean_not_yes",
                  "excluded_small_gap")


def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def code_hashes(repo):
    paths = list((repo / "src/fcct").glob("*.py")) + [repo / "fcct.py"]
    return {str(p.relative_to(repo)).replace("\\", "/"): sha256(p) for p in sorted(paths)}


def sample_seed(*parts) -> int:
    """Stable per-sample seed, independent of execution and resume order."""
    return int(fingerprint(list(parts))[:16], 16)


def open_run(output: Path, manifest: Path, config, repo, extra=None):
    """Return prior results if provenance matches; refuse to mix runs otherwise."""
    provenance = {"implementation_version": IMPLEMENTATION_VERSION, "config": config,
                  "manifest_sha256": sha256(manifest), "code_sha256": code_hashes(repo),
                  "environment": environment(), "extra": extra or {}}
    signature = fingerprint(provenance)
    meta = output.with_suffix(".meta.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not meta.exists():
        raise ValueError("Results have no provenance sidecar; use a new output path")
    if meta.exists():
        previous = json.loads(meta.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError(f"Resume rejected for {output.name}: code/config/manifest/environment/profile "
                             "changed; move the old results away or use a new output path")
    else:
        write_json(meta, {"signature": signature, **provenance})
    existing = read_results(output) if output.exists() else []
    if len({r["sample_id"] for r in existing}) != len(existing):
        raise ValueError("Duplicate sample IDs in prior results")
    allowed_ids = {r["sample_id"] for r in read_jsonl(manifest)}
    if any(r["sample_id"] not in allowed_ids for r in existing):
        raise ValueError("Results contain unexpected sample IDs")
    return existing


def trace_sample(backend, image, row, config):
    """Clean, corrupted and all 3 x 7 x 32 restored runs for one question.

    Restorations are computed by exact suffix recomputation: a patch at layer
    ``l`` on positions ``>= p`` reuses the corrupted run's layer-``l`` input and
    prefix keys/values. Runs sharing ``(l, p)`` are batched.
    """
    batch, spans = backend.batch(image, row["question"], row["object"])
    base = {"sample_id": row["sample_id"], "image_id": row["image_id"], "patches": []}
    try:
        groups = backend.groups(image, row, batch, spans)
    except ValueError as error:
        if "Object must have visible" not in str(error):
            raise
        return {**base, "status": "excluded_object_outside_crop", "reason": str(error)}
    length = batch["input_ids"].shape[1]
    image_start = min(spans["image_positions"])
    clean = backend.run_decoder(backend.embed(batch), capture_positions=list(range(image_start, length)))
    p_clean = clean["p_yes"][0]
    noise_seed = sample_seed(config["seed"], row["sample_id"])
    record = {}
    noisy = pixel_noise(batch["pixel_values"], config["noise_sigma"], noise_seed)
    corrupted = backend.run_decoder(backend.embed(batch, noisy), record=record)
    p_corrupted = corrupted["p_yes"][0]
    result = {**base, "noise_seed": noise_seed, "p_clean": p_clean, "p_corrupted": p_corrupted,
              "clean_top_token": clean["top_token"][0], "corrupted_top_token": corrupted["top_token"][0],
              "token_groups": groups, "status": "complete"}
    if clean["top_token"][0] != backend.yes_token_id:
        result["status"] = "excluded_clean_not_yes"
        return result
    if recovery_rate(p_clean, p_corrupted, p_corrupted, config["min_probability_gap"]) is None:
        result["status"] = "excluded_small_gap"
        return result
    cache = clean["captured"]

    def values(layer, component, positions):
        return cache[layer, component][[p - image_start for p in positions]]

    def restore(layer, start, jobs):
        """jobs: list of (component, group); all positions are >= start."""
        hidden = record["hidden_in"][layer][:, start:].expand(len(jobs), -1, -1)
        patches = [(c, [p - start for p in groups[g]], values(layer, c, groups[g])) for c, g in jobs]
        prefix = PrefixKV(record["keys"], record["values"], start)
        return backend.run_decoder(hidden, layer, prefix, patches=patches)["p_yes"]

    cells = {}
    text = [g for g in TEXT_GROUPS if groups[g]]
    text_start = min(min(groups[g]) for g in text)
    for layer in range(len(backend.layers)):
        for group in VISUAL_GROUPS:
            if groups[group]:
                jobs = [(c, group) for c in COMPONENTS]
                cells.update(zip(jobs, restore(layer, min(groups[group]), jobs)))
        jobs = [(c, g) for g in text for c in COMPONENTS]
        cells.update(zip(jobs, restore(layer, text_start, jobs)))
        for component in COMPONENTS:
            for group in TOKEN_GROUPS:
                patched = cells.pop((component, group), None)
                rr = None if patched is None else recovery_rate(
                    p_clean, p_corrupted, patched, config["min_probability_gap"])
                result["patches"].append({"layer": layer, "component": component, "group": group,
                                          "p_patched": patched, "rr": rr})
    return result


def run_trace(backend, config, repo, manifest: Path, output: Path, limit=None):
    root = repo / config["data_root"]
    rows = read_jsonl(manifest)
    validate_manifest(rows, root, "trace")
    if len({r["image_id"] for r in rows}) != config["trace_images"]:
        raise ValueError("Manifest image count differs from config.trace_images")
    results = open_run(output, manifest, config, repo, {"stage": "trace"})
    done = {r["sample_id"] for r in results}
    pending = [r for r in rows if r["sample_id"] not in done]
    if limit is not None:
        pending = pending[:limit]
    started, count = time.perf_counter(), len(results)
    for index, row in enumerate(pending, 1):
        with Image.open(root / row["image"]) as source:
            result = trace_sample(backend, source.convert("RGB"), row, config)
        append_jsonl(output, result)  # one whole sample per line, committed atomically
        count += 1
        rate = (time.perf_counter() - started) / index
        print(f"Trace {count}/{len(rows)} {row['sample_id']} {result['status']} "
              f"p_clean={result.get('p_clean', float('nan')):.3f} p_corr={result.get('p_corrupted', float('nan')):.3f} "
              f"eta={rate * (len(pending) - index) / 60:.1f}min", flush=True)
    return {"completed_questions": count, "expected_questions": len(rows),
            "all_questions_processed": count == len(rows), "output": str(output)}


def fit_profile(trace: Path, manifest: Path, output: Path, allow_partial=False, layers=32):
    rows, samples = read_results(trace), read_jsonl(manifest)
    by_id = {r["sample_id"]: r for r in samples}
    if len(by_id) != len(samples):
        raise ValueError("Duplicate sample IDs in tracing manifest")
    expected = set(by_id)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate trace sample IDs")
    if not {r["sample_id"] for r in rows} <= expected:
        raise ValueError("Trace includes unknown samples")
    complete = {r["sample_id"] for r in rows} == expected
    if not complete and not allow_partial:
        raise ValueError("Tracing is incomplete; --allow-partial is for engineering checks only")
    meta_path = trace.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != sha256(manifest):
        raise ValueError("Trace manifest differs from supplied manifest")
    expected_cells = {(c, g, l) for c in COMPONENTS for g in TOKEN_GROUPS for l in range(layers)}
    grouped = defaultdict(lambda: defaultdict(list))
    probabilities = defaultdict(list)
    statuses = defaultdict(int)
    for row in rows:
        if row["image_id"] != by_id[row["sample_id"]]["image_id"]:
            raise ValueError("Trace image IDs differ from manifest")
        if row["status"] not in TRACE_STATUSES:
            raise ValueError(f"Unknown tracing status: {row['status']}")
        statuses[row["status"]] += 1
        if row["status"] != "complete":
            continue
        cells = {(p["component"], p["group"], p["layer"]) for p in row["patches"]}
        if len(row["patches"]) != len(expected_cells) or cells != expected_cells:
            raise ValueError("A completed trace must contain all component/group/layer cells")
        for cell in row["patches"]:
            key = cell["component"], cell["group"], cell["layer"]
            if cell["rr"] is not None:
                grouped[key][row["image_id"]].append(cell["rr"])
            if cell["p_patched"] is not None:
                probabilities[key].append((row["p_clean"], row["p_corrupted"], cell["p_patched"]))
    curves, counts, ratio_of_means = {}, {}, {}
    for component in COMPONENTS:
        curves[component], counts[component], ratio_of_means[component] = {}, {}, {}
        for group in TOKEN_GROUPS:
            values, support, pooled = [], [], []
            for layer in range(layers):
                by_image = grouped[component, group, layer]
                values.append(float(np.mean([np.mean(v) for v in by_image.values()])) if by_image else None)
                support.append(len(by_image))
                triples = np.array(probabilities[component, group, layer]).reshape(-1, 3)
                pooled.append(float((triples[:, 2].mean() - triples[:, 1].mean()) /
                                    (triples[:, 0].mean() - triples[:, 1].mean())) if len(triples) else None)
            curves[component][group], counts[component][group] = values, support
            ratio_of_means[component][group] = pooled
    rr = {c: curves[c]["last"] for c in ("attention", "mlp")}
    if any(v is None for values in rr.values() for v in values):
        raise ValueError("No eligible last-token RRs for one or more layers; cannot invent IRI weights")
    traced = [r for r in rows if r["status"] == "complete"]
    profile = {"status": "independent_reconstruction", "complete": complete,
               "trace_image_ids": sorted({r["image_id"] for r in samples}),
               "source_trace_sha256": sha256(trace), "source_meta_sha256": sha256(meta_path),
               "model_id": meta["config"]["model_id"], "revision": meta["config"]["revision"],
               "trace_config": meta["config"], "curves": curves, "image_support": counts,
               "ratio_of_means_curves": ratio_of_means, "rr": rr,
               "sample_status_counts": dict(statuses),
               "mean_p_clean": float(np.mean([r["p_clean"] for r in traced])) if traced else None,
               "mean_p_corrupted": float(np.mean([r["p_corrupted"] for r in traced])) if traced else None,
               "processed_questions": len(rows), "expected_questions": len(samples),
               "aggregation": "mean over questions within image, then mean over images; no clipping"}
    write_json(output, profile)
    return {k: profile[k] for k in ("status", "complete", "processed_questions", "sample_status_counts",
                                    "mean_p_clean", "mean_p_corrupted")}


def load_iri(backend, profile_path: Path, config, allow_partial=False, rr_weighting=None):
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if profile["model_id"] != config["model_id"] or profile["revision"] != config["revision"]:
        raise ValueError("RR profile belongs to a different model/revision")
    if not profile["complete"] and not allow_partial:
        raise ValueError("Incomplete RR profile; --allow-partial is only for engineering checks")
    return IRI(backend.layers, profile["rr"], k_source=config["k_source"], k_target=config["k_target"],
               attention_scale=config["attention_scale"], mlp_scale=config["mlp_scale"],
               normalize=config["normalize"], rr_weighting=rr_weighting or config.get("rr_weighting", "raw"))


def run_evaluation(backend, config, repo, manifest, output, profile_path, protocol_name, limit=None,
                   allow_partial=False):
    """Paired regular/IRI POPE answers under one decoding protocol.

    Regular and IRI share the per-question sampling seed, so their difference
    is attributable to the intervention rather than to sampling noise.
    """
    root = repo / config["data_root"]
    protocol = config["pope_protocols"][protocol_name]
    rows = read_jsonl(manifest)
    validate_manifest(rows, root, "pope")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if "trace_image_ids" not in profile:
        raise ValueError("RR profile lacks tracing image IDs")
    if any(r["image_id"] in set(profile["trace_image_ids"]) for r in rows):
        raise ValueError("Evaluation images overlap profile tracing images")
    iri = load_iri(backend, profile_path, config, allow_partial)
    results = open_run(output, manifest, config, repo, {"stage": "evaluate", "protocol": protocol_name,
                       "profile_sha256": sha256(profile_path), "allow_partial": allow_partial})
    done = {r["sample_id"] for r in results}
    pending = [r for r in rows if r["sample_id"] not in done]
    if limit is not None:
        pending = pending[:limit]
    started, count = time.perf_counter(), len(results)
    for index, row in enumerate(pending, 1):
        with Image.open(root / row["image"]) as source:
            image = source.convert("RGB")
        seed = sample_seed(protocol.get("seed", 0), row["sample_id"]) % 2**63 if protocol.get("do_sample") else None
        answers = {}
        for method in ("regular", "iri"):
            with iri.apply() if method == "iri" else nullcontext():
                answers[method] = backend.generate(image, row["question"], config["binary_max_new_tokens"],
                                                   protocol, seed)
        append_jsonl(output, {**row, "protocol": protocol_name, "seed": seed, "answers": answers})
        count += 1
        if index % 50 == 0 or index == len(pending):
            rate = (time.perf_counter() - started) / index
            print(f"Evaluate[{protocol_name}] {count}/{len(rows)} eta={rate * (len(pending) - index) / 60:.1f}min",
                  flush=True)
    return {"protocol": protocol_name, "completed_questions": count, "expected_questions": len(rows),
            "all_questions_processed": count == len(rows), "output": str(output)}


def run_ablation(backend, config, repo, manifest, baseline: Path, output: Path, profile_path, protocol_name,
                 rr_weighting, limit=None):
    """IRI-only answers for an RR-weighting variant, paired with the baseline run.

    Reuses the baseline regular answers and per-question seeds, so the
    comparison isolates the weighting change. Never replaces the main result.
    """
    root = repo / config["data_root"]
    protocol = config["pope_protocols"][protocol_name]
    base_rows = {r["sample_id"]: r for r in read_results(baseline)}
    rows = read_jsonl(manifest)
    if set(base_rows) != {r["sample_id"] for r in rows}:
        raise ValueError("Ablations need a complete baseline evaluation")
    base_meta = json.loads(baseline.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if base_meta["extra"]["profile_sha256"] != sha256(profile_path):
        raise ValueError("Baseline used a different RR profile")
    iri = load_iri(backend, profile_path, config, rr_weighting=rr_weighting)
    results = open_run(output, manifest, config, repo, {"stage": "ablation", "protocol": protocol_name,
                       "rr_weighting": rr_weighting, "profile_sha256": sha256(profile_path),
                       "baseline_sha256": sha256(baseline)})
    done = {r["sample_id"] for r in results}
    pending = [r for r in rows if r["sample_id"] not in done][:limit]
    started, count = time.perf_counter(), len(results)
    for index, row in enumerate(pending, 1):
        base = base_rows[row["sample_id"]]
        with Image.open(root / row["image"]) as source:
            image = source.convert("RGB")
        with iri.apply():
            answer = backend.generate(image, row["question"], config["binary_max_new_tokens"], protocol, base["seed"])
        append_jsonl(output, {**row, "protocol": protocol_name, "seed": base["seed"], "rr_weighting": rr_weighting,
                              "answers": {"regular": base["answers"]["regular"], "iri": answer}})
        count += 1
        if index % 500 == 0 or index == len(pending):
            rate = (time.perf_counter() - started) / index
            print(f"Ablation[{rr_weighting}/{protocol_name}] {count}/{len(rows)} "
                  f"eta={rate * (len(pending) - index) / 60:.1f}min", flush=True)
    return {"rr_weighting": rr_weighting, "protocol": protocol_name, "completed_questions": count,
            "expected_questions": len(rows), "output": str(output)}
