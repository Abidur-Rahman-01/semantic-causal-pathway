"""Render paper tables (markdown) directly from outputs/rethink/results.json.

    .venv/Scripts/python.exe scripts/rethink_tables.py [--root outputs/rethink]

No number in the generated tables is typed by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("random", "popular", "adversarial")
NAMES = {"regular": "Regular", "iri_paper": "IRI (paper weights)", "iri_uniform": "IRI w/o RR (uniform)",
         "c_iri": "C-IRI (held-out λ)", "vcd": "VCD"}
ABLATION_NAMES = {
    "c_iri_attn_only": "C-IRI, MHSA only", "c_iri_mlp_only": "C-IRI, MLP only", "c_iri_no_norm": "C-IRI, no normalization",
    "c_iri_src1": "C-IRI, 1 source layer", "c_iri_src5": "C-IRI, 5 source layers", "c_iri_tgt5": "C-IRI, 5 target layers",
    "c_iri_tgt15": "C-IRI, 15 target layers", "loc_first10": "Uniform, first 10 layers", "loc_last10": "Uniform, last 10 layers",
    "loc_random_a": "Uniform, random layers (seed 1)", "loc_random_b": "Uniform, random layers (seed 2)"}


def fmt_delta(d):
    if not d:
        return "—"
    lo, hi = d["ci95"]
    return f"{d['pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def generation_table(model, methods, protocols, paper=None):
    lines = ["| Method | Protocol | " + " | ".join(f"{s.capitalize()} Acc / F1" for s in SPLITS) +
             " | Δ Acc vs Regular (adv.) [95% CI] |", "|---|---|" + "---:|" * 4]
    for method in methods:
        for protocol in protocols:
            entry = model["generation"].get(f"{method}|{protocol}")
            if not entry:
                continue
            cells = [f"{entry[s]['accuracy']:.2f} / {entry[s]['f1']:.2f}" for s in SPLITS]
            lines.append(f"| {NAMES.get(method, method)} | {protocol} | " + " | ".join(cells) +
                         f" | {fmt_delta(entry['adversarial'].get('delta_vs_regular'))} |")
    if paper:
        for method in ("regular", "iri_paper", "vcd"):
            cells = [f"{paper[method][s][0]:.2f} / {paper[method][s][1]:.2f}" for s in SPLITS]
            lines.append(f"| *{NAMES[method]}, as published* | sampling | " + " | ".join(cells) + " | |")
    return "\n".join(lines)


def delta_table(model, methods, protocols):
    lines = ["| Method | Protocol | " + " | ".join(f"Δ {s} [95% CI], McNemar p" for s in SPLITS) + " |",
             "|---|---|" + "---|" * 3]
    for method in methods:
        for protocol in protocols:
            entry = model["generation"].get(f"{method}|{protocol}")
            if not entry or "delta_vs_regular" not in entry["adversarial"]:
                continue
            cells = [f"{fmt_delta(entry[s]['delta_vs_regular'])}, p={entry[s]['delta_vs_regular']['mcnemar_p']:.2g}"
                     for s in SPLITS]
            lines.append(f"| {NAMES.get(method, method)} | {protocol} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scores_table(model):
    lines = ["| Method | " + " | ".join(f"{s.capitalize()} AUROC" for s in SPLITS) +
             " | Adv. argmax Acc | Adv. expected Acc @T=1 |", "|---|" + "---:|" * 5]
    for method in ("regular", "iri_paper", "iri_uniform", "c_iri", "vcd"):
        s = model["scores"].get(method)
        if not s:
            continue
        lines.append(f"| {NAMES[method]} | " + " | ".join(f"{s[x]['auroc']:.2f}" for x in SPLITS) +
                     f" | {s['adversarial']['argmax_accuracy']:.2f} | {s['adversarial']['expected_sampled_accuracy_T1']:.2f} |")
    return "\n".join(lines)


def errors_table(model, protocols):
    lines = ["| Method | Protocol | FP (hallucinated yes) | FN (missed object) | Yes ratio % |", "|---|---|---:|---:|---:|"]
    for method in NAMES:
        for protocol in protocols:
            e = model["generation"].get(f"{method}|{protocol}")
            if e:
                lines.append(f"| {NAMES[method]} | {protocol} | {e['all']['fp']} | {e['all']['fn']} | {e['all']['yes_ratio']:.1f} |")
    return "\n".join(lines)


def ablation_table(model):
    base = model["generation"]
    lines = ["| Variant (adversarial, sampling T=1) | Acc | F1 | Yes % | Δ Acc vs Regular [95% CI] |", "|---|---:|---:|---:|---:|"]
    for method in ("regular", "iri_paper", "iri_uniform", "c_iri"):
        e = base.get(f"{method}|sampling", {}).get("adversarial")
        if e:
            lines.append(f"| {NAMES[method]} (reference) | {e['accuracy']:.2f} | {e['f1']:.2f} | {e['yes_ratio']:.1f} | "
                         f"{fmt_delta(e.get('delta_vs_regular'))} |")
    for key, name in ABLATION_NAMES.items():
        e = model["ablations"].get(key)
        if e:
            lines.append(f"| {name} | {e['accuracy']:.2f} | {e['f1']:.2f} | {e['yes_ratio']:.1f} | {fmt_delta(e.get('delta_vs_regular'))} |")
    return "\n".join(lines)


def selection_table(results):
    lines = ["| Model | Regular | " + " | ".join(f"m={m}" for m in (0.5, 1, 2, 4, 8)) + " | Selected m |", "|---|" + "---:|" * 7]
    for key, label in (("llava", "LLaVA-1.5-7B"), ("qwen", "Qwen2.5-VL-3B")):
        sel = results.get(key, {}).get("selection")
        if sel:
            lines.append(f"| {label} | {sel['regular'] * 100:.2f} | " + " | ".join(f"{sel['grid'][str(m)] * 100:.2f}"
                         for m in (0.5, 1, 2, 4, 8)) + f" | {sel['selected_multiplier']} |")
    return "\n".join(lines)


def mechanism_table(results):
    lines = ["| Model | Hallucinated yes (val) | Image-dependent | Prior-only | Fixed by IRI (paper) | Fixed by C-IRI |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, label in (("llava", "LLaVA-1.5-7B"), ("qwen", "Qwen2.5-VL-3B")):
        m = results.get(key, {}).get("mechanism")
        if not m:
            continue
        image, prior = m["fp_image"]["n"], m["fp_prior"]["n"]
        fixed = {}
        for method in ("iri_paper", "c_iri"):
            total = sum(m[g].get(f"{method}_fixed_pct", 0) / 100 * m[g]["n"] for g in ("fp_image", "fp_prior"))
            fixed[method] = f"{round(total)} / {image + prior}"
        lines.append(f"| {label} | {image + prior} | {image} ({m['fp_image_dependent_pct']:.0f}%) | {prior} | "
                     f"{fixed['iri_paper']} | {fixed['c_iri']} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/rethink")
    args = parser.parse_args()
    root = ROOT / args.root
    results = json.loads((root / "results.json").read_text())
    paper = results["paper_targets"]
    parts = []
    if "llava" in results:
        llava = results["llava"]
        parts += ["## T1. LLaVA-1.5-7B POPE (9,000 questions)", "",
                  generation_table(llava, NAMES, ("sampling", "greedy", "sampling_t05"), paper), "",
                  "## T2. Paired differences vs Regular (LLaVA)", "",
                  delta_table(llava, ("iri_paper", "iri_uniform", "c_iri", "vcd", "regular"), ("sampling", "greedy", "sampling_t05")), "",
                  "## T3. Decoding-free first-token analysis (LLaVA)", "", scores_table(llava), "",
                  "## T4. Error decomposition (LLaVA, all splits)", "", errors_table(llava, ("sampling", "greedy")), "",
                  "## T5. Ablations (LLaVA, POPE adversarial, sampling T=1)", "", ablation_table(llava), ""]
    if "qwen" in results:
        qwen = results["qwen"]
        parts += ["## T6. Qwen2.5-VL-3B POPE (9,000 questions)", "",
                  generation_table(qwen, ("regular", "iri_paper", "c_iri"), ("sampling", "greedy")), "",
                  "## T7. Paired differences vs Regular (Qwen2.5-VL-3B)", "",
                  delta_table(qwen, ("iri_paper", "c_iri"), ("sampling", "greedy")), "",
                  "## T8. Decoding-free first-token analysis (Qwen2.5-VL-3B)", "", scores_table(qwen), ""]
    parts += ["## T9. Held-out λ selection (first-token accuracy, %)", "", selection_table(results), "",
              "## T10. Hallucinated 'yes' on held-out questions", "", mechanism_table(results), ""]
    (root / "tables.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {root / 'tables.md'}")


if __name__ == "__main__":
    main()
