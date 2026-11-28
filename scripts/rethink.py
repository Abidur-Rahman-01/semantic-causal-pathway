"""Run the full 'Rethinking FCCT/IRI' study end to end (resumable).

    .venv/Scripts/python.exe -u scripts/rethink.py            # everything
    .venv/Scripts/python.exe -u scripts/rethink.py --models llava --limit 20 --out-tag smoke

Order: validation set -> LLaVA (lambda selection, mechanism, POPE scores,
POPE generation) -> Qwen2.5-VL (sigma calibration, FCCT last-token profile,
selection, mechanism, scores, generation) -> LLaVA ablations.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HOME"] = str(ROOT / ".venv/hf_home")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from fcct.experiment import deterministic
from fcct.io import append_jsonl, read_jsonl, read_results, sha256, write_json
from fcct.study import Runner, build_valset, fit_last_profile, method_specs, sample_seed
from fcct.llava import pixel_noise

LLAVA_SCORE_METHODS = ("regular", "iri_paper", "iri_uniform", "c_iri", "vcd")
QWEN_SCORE_METHODS = ("regular", "iri_paper", "iri_uniform", "c_iri")
ABLATIONS = ("c_iri_attn_only", "c_iri_mlp_only", "c_iri_no_norm", "c_iri_src1", "c_iri_src5", "c_iri_tgt5",
             "c_iri_tgt15", "loc_first10", "loc_last10", "loc_random_a", "loc_random_b")


def load_backend(key, study):
    cfg = study["models"][key]
    if cfg["backend"] == "llava":
        from fcct.llava import Llava15
        config = json.loads((ROOT / cfg["base_config"]).read_text(encoding="utf-8"))
        config["attn_implementation"] = "sdpa"
        return Llava15(config)
    from fcct.qwen import QwenVL
    return QwenVL(cfg)


def release(backend):
    del backend
    gc.collect()
    torch.cuda.empty_cache()


def limited(rows, limit):
    return rows if limit is None else rows[:limit]


def calibrate_sigma(runner, rows, study, out):
    """Choose sigma whose mean corrupted P(Yes) on clean-correct questions is closest to the target."""
    path = out / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())["sigma"]
    cfg = runner.cfg
    seen, sample = set(), []
    for row in rows:
        if row["image_id"] not in seen:
            seen.add(row["image_id"])
            sample.append(row)
        if len(sample) == cfg["calibration_questions"]:
            break
    backend, table = runner.backend, {}
    clean = []
    for row in sample:
        batch = backend.prepare(runner.image(row), row["question"])
        logits = backend.logits(batch)
        correct = int(logits.argmax()) in backend.yes_ids
        p = {s: float(torch.softmax(backend.logits(batch, pixel_noise(batch["pixel_values"], s,
                     sample_seed(study["seed"], row["sample_id"]))), -1)[backend.yes_ids].sum()) for s in cfg["sigma_grid"]}
        clean.append((correct, float(torch.softmax(logits, -1)[backend.yes_ids].sum()), p))
    for s in cfg["sigma_grid"]:
        kept = [(c, p[s]) for ok, c, p in clean if ok]
        table[s] = {"mean_p_clean": float(np.mean([c for c, _ in kept])), "mean_p_corrupted": float(np.mean([x for _, x in kept])),
                    "gap_ge_0.1": int(sum(c - x >= 0.1 for c, x in kept)), "n": len(kept)}
    sigma = min(cfg["sigma_grid"], key=lambda s: (abs(table[s]["mean_p_corrupted"] - cfg["sigma_target_p_corrupted"]), s))
    write_json(path, {"sigma": sigma, "target": cfg["sigma_target_p_corrupted"], "table": {str(k): v for k, v in table.items()}})
    print(f"[{runner.key}] calibrated sigma={sigma}", flush=True)
    return sigma


def select_multiplier(out, study, rows):
    """C-IRI lambda multiplier = argmax held-out first-token accuracy (ties -> smaller)."""
    ids = {r["sample_id"] for r in rows}
    results = {}
    for m in study["c_iri_grid"]:
        scores = [r for r in read_results(out / "val" / f"c_iri_m{m:g}.jsonl") if r["sample_id"] in ids]
        results[m] = float(np.mean([(r["lp_yes"] > r["lp_no"]) == (r["label"] == "yes") for r in scores]))
    regular = [r for r in read_results(out / "val" / "regular.jsonl") if r["sample_id"] in ids]
    baseline = float(np.mean([(r["lp_yes"] > r["lp_no"]) == (r["label"] == "yes") for r in regular]))
    best = max(study["c_iri_grid"], key=lambda m: (results[m], -m))
    write_json(out / "selection.json", {"criterion": "held-out first-token accuracy (val, disjoint from POPE)",
                                        "questions": len(ids), "regular": baseline,
                                        "grid": {str(k): v for k, v in results.items()}, "selected_multiplier": best})
    print(f"[selection] multiplier={best} grid={results} regular={baseline:.4f}", flush=True)
    return best


def mechanism_rows(out, val, study, gap):
    """Hallucinated-yes (FP) split by image dependence, plus matched true positives."""
    clean = {r["sample_id"]: r for r in read_results(out / "val" / "regular.jsonl")}
    noised = {r["sample_id"]: r for r in read_results(out / "val" / "regular_noised.jsonl")}
    by_id = {r["sample_id"]: r for r in val}
    groups = {"fp_image": [], "fp_prior": [], "tp": []}
    for sid, c in clean.items():
        if sid not in noised:
            continue
        says_yes = c["lp_yes"] > c["lp_no"]
        drop = math.exp(c["lp_yes"]) - math.exp(noised[sid]["lp_yes"])
        if c["label"] == "no" and says_yes:
            groups["fp_image" if drop >= gap else "fp_prior"].append(sid)
        elif c["label"] == "yes" and says_yes and drop >= gap:
            groups["tp"].append(sid)
    rng = random.Random(study["seed"])
    cap = study["mechanism"]["max_traced_per_group"]
    chosen = {g: sorted(rng.sample(ids, min(cap, len(ids)))) for g, ids in groups.items()}
    write_json(out / "mechanism_groups.json", {"counts": {g: len(v) for g, v in groups.items()},
                                               "traced": {g: len(v) for g, v in chosen.items()}, "ids": groups})
    suffix = study["prompt_suffix"]
    return {g: [{**by_id[s], "trace_question": by_id[s]["question"] + suffix} for s in ids] for g, ids in chosen.items()}


def import_llava_generations(out, multiplier):
    """Reuse the completed paper-protocol runs (identical prompts, seeds and decoding)."""
    sources = [("outputs/fcct/pope_vcd_sampling.jsonl", "regular", "regular", "sampling"),
               ("outputs/fcct/pope_vcd_sampling.jsonl", "iri", "iri_paper", "sampling"),
               ("outputs/fcct/pope_greedy.jsonl", "regular", "regular", "greedy"),
               ("outputs/fcct/pope_greedy.jsonl", "iri", "iri_paper", "greedy"),
               ("outputs/fcct/ablations/uniform_vcd_sampling.jsonl", "iri", "iri_uniform", "sampling")]
    if multiplier == 1:
        sources.append(("outputs/fcct/ablations/max_normalized_vcd_sampling.jsonl", "iri", "c_iri", "sampling"))
    imported = set()
    for source, field, method, protocol in sources:
        src, dst = ROOT / source, out / "gen" / f"{method}_{protocol}.jsonl"
        imported.add((method, protocol))
        if dst.exists():
            continue
        rows = read_results(src)
        if len(rows) != 9000:
            raise ValueError(f"Incomplete source for import: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps({"sample_id": r["sample_id"], "split": r["split"], "label": r["label"],
                                           "seed": r.get("seed"), "answer": r["answers"][field]}) + "\n" for r in rows),
                       encoding="utf-8")
        tmp.replace(dst)
        write_json(dst.with_suffix(".meta.json"), {"imported_from": source, "field": field,
                                                   "source_sha256": sha256(src),
                                                   "source_meta": json.loads(src.with_suffix(".meta.json").read_text())})
    return imported


def run_model(key, study, limit, data):
    pope, val, trace = data["pope"], data["val"], data["trace"]
    backend = load_backend(key, study)
    out = ROOT / study["output_root"] / key
    profile = None
    if key == "llava":
        profile = json.loads((ROOT / study["models"]["llava"]["profile"]).read_text())
        sigma = study["models"]["llava"]["noise_sigma"]
    runner = Runner(ROOT, study, key, backend, profile)
    lam = study["models"][key]["iri_lambda"]
    if key == "qwen":
        sigma = calibrate_sigma(runner, trace, study, out)
        rows = [{**r, "trace_question": r["question"]} for r in limited(trace, limit)]
        runner.trace_last(rows, out / "trace_last.jsonl", sigma, "fcct_profile")
        profile = fit_last_profile(out / "trace_last.jsonl", backend.yes_ids, study["min_probability_gap"],
                                   len(backend.layers))
        write_json(out / "profile.json", profile)
        runner.profile = profile
    # 1. Lambda selection on held-out validation questions.
    selection_images = sorted({r["image_id"] for r in val})[:study["val"]["selection_images"]]
    selection_rows = limited([r for r in val if r["image_id"] in set(selection_images)], limit)
    specs = method_specs(runner.profile, 1.0, study["c_iri_grid"])
    runner.scores("regular", specs["regular"], limited(val, limit), out / "val" / "regular.jsonl", lam)
    for m in study["c_iri_grid"]:
        runner.scores(f"c_iri_m{m:g}", specs[f"c_iri_m{m:g}"], selection_rows, out / "val" / f"c_iri_m{m:g}.jsonl", lam)
    multiplier = select_multiplier(out, study, selection_rows)
    specs = method_specs(runner.profile, multiplier, ())
    # 2. Mechanism: are hallucinated "yes" answers image-driven or prior-driven?
    runner.scores("regular_noised", specs["regular"], limited(val, limit), out / "val" / "regular_noised.jsonl", lam,
                  noise_sigma=sigma)
    for name in ("iri_paper", "c_iri"):
        runner.scores(name, specs[name], limited(val, limit), out / "val" / f"{name}.jsonl", lam)
    for group, rows in mechanism_rows(out, limited(val, limit), study, study["min_probability_gap"]).items():
        runner.trace_last(rows, out / f"mechanism_{group}.jsonl", sigma, f"mechanism_{group}")
    # 3. Decoding-free first-token scores on POPE.
    for name in (LLAVA_SCORE_METHODS if key == "llava" else QWEN_SCORE_METHODS):
        runner.scores(name, specs[name], limited(pope, limit), out / "scores" / f"{name}.jsonl", lam)
    # 4. Generation (POPE parse) under both protocols.
    imported = import_llava_generations(out, multiplier) if key == "llava" and limit is None else set()
    plan = ([("c_iri", "sampling"), ("c_iri", "greedy"), ("vcd", "sampling"), ("vcd", "greedy"),
             ("regular", "sampling_t05"), ("iri_uniform", "greedy")] if key == "llava" else
            [(m, p) for m in ("regular", "iri_paper", "c_iri") for p in ("sampling", "greedy")])
    if key == "llava" and limit is not None:
        plan = [(m, p) for m in ("regular", "iri_paper") for p in ("sampling", "greedy")] + plan
    for name, protocol in plan:
        if (name, protocol) not in imported:
            runner.generate(name, specs[name], protocol, limited(pope, limit), out / "gen" / f"{name}_{protocol}.jsonl", lam)
    release(backend)
    return multiplier


def run_ablations(study, limit, data):
    key = "llava"
    backend = load_backend(key, study)
    out = ROOT / study["output_root"] / key
    profile = json.loads((ROOT / study["models"][key]["profile"]).read_text())
    runner = Runner(ROOT, study, key, backend, profile)
    multiplier = json.loads((out / "selection.json").read_text())["selected_multiplier"]
    specs = method_specs(profile, multiplier, ())
    rows = limited([r for r in data["pope"] if r["split"] == study["ablation_split"]], limit)
    for name in ABLATIONS:
        runner.generate(name, specs[name], "sampling", rows, out / "ablations" / f"{name}_sampling.jsonl",
                        study["models"][key]["iri_lambda"])
    release(backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["llava", "qwen", "ablations"])
    parser.add_argument("--limit", type=int, help="Engineering check: first N questions per stage")
    parser.add_argument("--output-root", default="outputs/rethink", help="Use a separate root for engineering checks")
    args = parser.parse_args()
    study = json.loads((ROOT / "configs/rethink.json").read_text(encoding="utf-8"))
    if args.limit is not None and args.output_root == "outputs/rethink":
        parser.error("--limit runs must use a separate --output-root")
    study["output_root"] = args.output_root
    deterministic(study["seed"])
    if not (ROOT / "data/fcct/val.jsonl").exists():
        print(json.dumps(build_valset(ROOT, study)), flush=True)
    data = {k: read_jsonl(ROOT / f"data/fcct/{k}.jsonl") for k in ("pope", "val", "trace")}
    for key in args.models:
        if key == "ablations":
            run_ablations(study, args.limit, data)
        else:
            run_model(key, study, args.limit, data)
    print("STUDY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
