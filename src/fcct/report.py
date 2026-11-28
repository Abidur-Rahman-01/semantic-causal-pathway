"""Measured POPE scores and honest comparison to published reference numbers."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .core import COMPONENTS, TOKEN_GROUPS
from .io import read_jsonl, read_results, sha256, write_json

SPLITS = ("random", "popular", "adversarial")
PRIMARY_PROTOCOL = "vcd_sampling"


def pope_answer(text: str) -> str:
    """Classification rule of AoiDragon/POPE evaluate.py and VCD eval_pope.py.

    Upstream classifies any first sentence without No/not/no as yes. Keep that
    unusual rule for comparison and record empty/ambiguous generations too.
    """
    words = text.split(".", 1)[0].replace(",", "").split(" ")
    return "no" if any(token in words for token in ("No", "not", "no")) else "yes"


def binary_metrics(rows, method):
    if not rows:
        raise ValueError("Cannot score an empty evaluation")
    tp = tn = fp = fn = 0
    for row in rows:
        if row["label"] not in ("yes", "no"):
            raise ValueError("Invalid reference label")
        prediction = pope_answer(row["answers"][method])
        truth = row["label"]
        tp += prediction == truth == "yes"
        tn += prediction == truth == "no"
        fp += prediction == "yes" and truth == "no"
        fn += prediction == "no" and truth == "yes"
    return {"n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": 100 * (tp + tn) / len(rows),
            "precision": 100 * tp / (tp + fp) if tp + fp else 0.0,
            "recall": 100 * tp / (tp + fn) if tp + fn else 0.0,
            "f1": 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "yes_ratio": 100 * (tp + fp) / len(rows),
            "empty_generations": sum(not r["answers"][method].strip() for r in rows)}


def mcnemar(rows):
    """Exact two-sided McNemar test on paired correctness (regular vs IRI)."""
    only_regular = only_iri = 0
    for row in rows:
        regular = pope_answer(row["answers"]["regular"]) == row["label"]
        iri = pope_answer(row["answers"]["iri"]) == row["label"]
        only_regular += regular and not iri
        only_iri += iri and not regular
    n, k = only_regular + only_iri, min(only_regular, only_iri)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"regular_only_correct": only_regular, "iri_only_correct": only_iri, "p_value": p}


def plot_profile(profile_path: Path, destination: Path):
    """Fig. 3-style heatmaps (component x token group x layer) and line curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    labels = ["1 early visual", "2 object visual", "3 late visual", "4 early text",
              "5 object text", "6 late text", "7 last token"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.6))
    for axis, component in zip(axes, COMPONENTS):
        grid = np.array([[np.nan if v is None else v for v in profile["curves"][component][g]]
                         for g in TOKEN_GROUPS])
        bound = max(np.nanmax(np.abs(grid)), 1e-6)
        image = axis.imshow(grid, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        axis.set(title=f"Recovery rate: {component}", xlabel="Decoder layer", yticks=range(7))
        axis.set_yticklabels(labels, fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.03)
    fig.suptitle("FCCT on LLaVA-1.5-7B (independent reconstruction)" +
                 ("" if profile["complete"] else " — partial engineering run"))
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharex=True)
    for axis, component in zip(axes, COMPONENTS):
        for group, label in zip(TOKEN_GROUPS, labels):
            values = profile["curves"][component][group]
            axis.plot(range(len(values)), [float("nan") if v is None else v for v in values], label=label)
        axis.set(title=component, xlabel="Decoder layer (zero based)", ylabel="Mean recovery rate")
        axis.axhline(0, color="black", linewidth=0.5)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination.with_name(destination.stem + "_lines.png"), dpi=180)
    plt.close(fig)


def _load_protocol(results: Path, expected: dict, manifest: Path, profile_path: Path):
    rows = read_results(results)
    observed = {r["sample_id"]: r for r in rows}
    if len(observed) != len(rows) or not observed.keys() <= expected.keys():
        raise ValueError("Duplicate or unknown prediction sample IDs")
    for sample_id, row in observed.items():
        if any(row[key] != expected[sample_id][key] for key in ("image_id", "question", "label", "split", "image_sha256")):
            raise ValueError("Predictions do not match the supplied reference manifest")
    meta = json.loads(results.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != sha256(manifest) or meta["extra"]["profile_sha256"] != sha256(profile_path):
        raise ValueError("Evaluation provenance does not match supplied manifest/profile")
    if meta["config"]["model_id"] != "llava-hf/llava-1.5-7b-hf":
        raise ValueError("These published targets are only for LLaVA-1.5-7B")
    return rows, observed


def report(results: dict[str, Path], manifest: Path, profile_path: Path, repo: Path, output: Path, tolerance=1.0):
    """``results`` maps protocol name to its prediction file."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be nonnegative and finite")
    samples = read_jsonl(manifest)
    expected = {r["sample_id"]: r for r in samples}
    for split in SPLITS:
        if sum(r["split"] == split for r in samples) != 3000:
            raise ValueError("Expected the full original POPE manifest: 3000 rows per split")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    reference_path = repo / "configs/fcct_paper_targets.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    protocols = {}
    for name, path in results.items():
        if not path.exists():
            continue
        rows, observed = _load_protocol(path, expected, manifest, profile_path)
        complete = observed.keys() == expected.keys() and profile["complete"]
        metrics, comparisons, tests = {}, [], {}
        for split in SPLITS:
            group = [r for r in rows if r["split"] == split]
            metrics[split] = {m: binary_metrics(group, m) if group else None for m in ("regular", "iri")}
            tests[split] = mcnemar(group) if group else None
            for method in ("regular", "iri"):
                if not group:
                    continue
                for metric in ("accuracy", "f1"):
                    measured = metrics[split][method][metric]
                    target = reference["pope"][split][method][metric]
                    comparisons.append({"split": split, "method": method, "metric": metric,
                                        "measured": measured, "paper": target, "delta_pp": measured - target,
                                        "within_tolerance": abs(measured - target) <= tolerance if complete else None})
        gains = {split: {m: metrics[split]["iri"][m] - metrics[split]["regular"][m] for m in ("accuracy", "f1")}
                 for split in SPLITS if metrics[split]["regular"]}
        paper_gains = {split: {m: reference["pope"][split]["iri"][m] - reference["pope"][split]["regular"][m]
                               for m in ("accuracy", "f1")} for split in SPLITS}
        protocols[name] = {"complete": complete, "processed_questions": len(rows),
                           "metrics": metrics, "iri_gain_pp": gains, "paper_iri_gain_pp": paper_gains,
                           "mcnemar": tests, "comparison": comparisons,
                           "all_within_tolerance": all(c["within_tolerance"] for c in comparisons) if complete else None,
                           "predictions_sha256": sha256(path)}
    if not protocols:
        raise ValueError("No POPE prediction files found")
    primary = protocols.get(PRIMARY_PROTOCOL)
    summary = {"status": "complete_independent_reconstruction" if primary and primary["complete"] else "partial_engineering_run",
               "exact_reproduction": False, "paper": reference["source"], "tolerance_pp": tolerance,
               "primary_protocol": PRIMARY_PROTOCOL,
               "all_pope_metrics_within_tolerance": primary["all_within_tolerance"] if primary else None,
               "expected_questions": len(samples), "protocols": protocols,
               "trace": {k: profile.get(k) for k in ("sample_status_counts", "mean_p_clean", "mean_p_corrupted",
                                                     "processed_questions", "expected_questions")},
               "iri_layers": _iri_layers(profile, repo),
               "not_evaluated": ["MME", "CHAIR", "MMHal-Bench", "MHumanEval", "other paper models",
                                 "Table 6 ablations", "Table 7 latency", "Figure 4 attention"],
               "hashes": {"manifest": sha256(manifest), "profile": sha256(profile_path),
                          "paper_targets": sha256(reference_path)}}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", summary)
    (output / "report.md").write_text(_markdown(summary, profile, tolerance), encoding="utf-8")
    plot_profile(profile_path, output / "fcct_heatmaps.png")
    return {"status": summary["status"], "exact_reproduction": False,
            "all_pope_metrics_within_tolerance": summary["all_pope_metrics_within_tolerance"],
            "report": str(output / "report.md")}


def _iri_layers(profile, repo):
    from .core import select_layers
    if "rr" not in profile:
        return {}
    config = json.loads((repo / "configs/fcct_llava15.json").read_text(encoding="utf-8"))
    return {c: {"sources": select_layers(profile["rr"][c], config["k_source"]),
                "targets": select_layers(profile["rr"][c], config["k_target"]),
                "rr": [round(v, 4) for v in profile["rr"][c]]} for c in ("attention", "mlp")}


def _markdown(summary, profile, tolerance):
    lines = ["# FCCT/IRI reproduction on LLaVA-1.5-7B", "", f"Status: **{summary['status']}**. "
             "Independent reconstruction; the authors' code is unpublished, so exact reproduction cannot be established.", ""]
    trace = summary["trace"]
    lines += ["## FCCT tracing", "",
              f"Processed {trace['processed_questions']} / {trace['expected_questions']} tracing questions; "
              f"status counts: {trace['sample_status_counts']}.",
              f"Mean P(Yes) on traced questions: clean {_num(trace['mean_p_clean'])}, corrupted "
              f"{_num(trace['mean_p_corrupted'])} (paper Fig. 2 example: 0.99 -> 0.40).", ""]
    for component, layers in summary["iri_layers"].items():
        lines.append(f"- IRI {component}: source layers {layers['sources']}, target layers {layers['targets']}")
    lines += ["", "![FCCT heatmaps](fcct_heatmaps.png)", ""]
    for name, result in summary["protocols"].items():
        tag = " (primary: paper/VCD protocol)" if name == summary["primary_protocol"] else " (cross-check)"
        lines += [f"## POPE — {name}{tag}", "",
                  f"Processed {result['processed_questions']} / {summary['expected_questions']} questions. "
                  f"Tolerance for agreement: ±{tolerance:g} pp.", "",
                  "| Split | Method | Acc | Paper Acc | Δ | F1 | Paper F1 | Δ | Yes % |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for split in SPLITS:
            for method in ("regular", "iri"):
                m = result["metrics"][split][method]
                if not m:
                    continue
                acc = next(c for c in result["comparison"] if c["split"] == split and c["method"] == method and c["metric"] == "accuracy")
                f1 = next(c for c in result["comparison"] if c["split"] == split and c["method"] == method and c["metric"] == "f1")
                lines.append(f"| {split} | {method} | {m['accuracy']:.2f} | {acc['paper']:.2f} | {acc['delta_pp']:+.2f} | "
                             f"{m['f1']:.2f} | {f1['paper']:.2f} | {f1['delta_pp']:+.2f} | {m['yes_ratio']:.1f} |")
        lines += ["", "| Split | IRI gain Acc (ours) | (paper) | IRI gain F1 (ours) | (paper) | McNemar p |",
                  "|---|---:|---:|---:|---:|---:|"]
        for split, gain in result["iri_gain_pp"].items():
            paper = result["paper_iri_gain_pp"][split]
            lines.append(f"| {split} | {gain['accuracy']:+.2f} | {paper['accuracy']:+.2f} | {gain['f1']:+.2f} | "
                         f"{paper['f1']:+.2f} | {result['mcnemar'][split]['p_value']:.2g} |")
        lines.append("")
    lines += ["Other benchmark/model/ablation results are not reproduced by this report.", "",
              "## Reconstructed (unpublished) settings", ""]
    lines += [f"- {choice}" for choice in profile.get("trace_config", {}).get("known_reconstruction_choices", [])]
    return "\n".join(lines) + "\n"


def _num(value):
    return "n/a" if value is None else f"{value:.3f}"


def ablation_report(directory: Path, repo: Path):
    """Summarize RR-weighting variants against the paper adversarial Table 6 rows."""
    reference = json.loads((repo / "configs/fcct_paper_targets.json").read_text(encoding="utf-8"))
    summary = {"note": "Sensitivity analysis of the unpublished RR scale; not the primary reproduction",
               "paper_table6_adversarial": reference.get("table6_adversarial"), "variants": {}}
    for path in sorted(directory.glob("*.jsonl")):
        rows = read_results(path)
        entry = {"questions": len(rows)}
        for split in SPLITS:
            group = [r for r in rows if r["split"] == split]
            if group:
                entry[split] = {m: {k: binary_metrics(group, m)[k] for k in ("accuracy", "f1", "yes_ratio")}
                                for m in ("regular", "iri")}
                entry[split]["mcnemar"] = mcnemar(group)
        summary["variants"][path.stem] = entry
    write_json(directory / "summary.json", summary)
    return summary
