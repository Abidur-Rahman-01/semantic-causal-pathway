"""Evidence Read-Back analysis for one model: selection on dev, one evaluation on test.

    .venv/Scripts/python.exe -u scripts/readback_analysis.py --model llava

Writes outputs/readback/<model>/{results.json,erb_params.npz,test_scores.npz},
outputs/readback/<model>/figures/*.png and outputs/readback/<model>/tables.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fcct.io import read_jsonl, read_results, write_json
from fcct.rb_analysis import TEST_SPLITS, run_analysis

SPLIT_FILES = {"probe_train": "data/fcct/probe_train.jsonl", "dev": "data/fcct/val.jsonl", "test": "data/fcct/pope.jsonl"}
NAMES = {"output": "Output margin", "lens_best": "Logit lens (best layer)", "probe_best": "Probe (best layer, detector)",
         "erb_ll": "ERB-LL (training-free)", "object_prior": "Object prior (control)",
         "output_plus_prior": "Output + object prior (control)", "erb_p": "ERB-P (read-back)", "iri_paper": "IRI (paper weights)",
         "iri_uniform": "IRI w/o RR (uniform)", "c_iri": "C-IRI", "vcd": "VCD"}


def external_scores(model: str, names, data) -> dict:
    out = {}
    base = ROOT / "outputs/rethink" / model
    for name in names:
        test_path = base / "scores" / f"{name}.jsonl"
        if not test_path.exists():
            continue
        test = {r["sample_id"]: r["lp_yes"] - r["lp_no"] for r in read_results(test_path)}
        if len(test) != len(data["test"]):
            print(f"skip {name}: {len(test)}/{len(data['test'])} test scores", flush=True)
            continue
        entry = {"test": np.array([test[r["sample_id"]] for r in data["test"]])}
        dev_path = base / "val" / f"{name}.jsonl"
        if dev_path.exists():
            dev = {r["sample_id"]: r["lp_yes"] - r["lp_no"] for r in read_results(dev_path)}
            if all(r["sample_id"] in dev for r in data["dev"]):
                entry["dev"] = np.array([dev[r["sample_id"]] for r in data["dev"]])
        out[name] = entry
    return out


def fmt_ci(stats) -> str:
    return f"{stats['estimate']:+.2f} [{stats['lo']:+.2f}, {stats['hi']:+.2f}]"


def tables(model: str, results: dict) -> str:
    lines = [f"# Evidence Read-Back: {model}", "",
             f"Rows: {results['counts']}; RePOPE kept {results['repope_kept']} of {results['counts']['test']} test questions.",
             f"Decision: **{results['go']['decision']}** ({results['go']['rule']}); passing: {results['go']['passing_methods']}", ""]
    sel = results["selection"]
    lines += [f"Dev selection: lens layer {sel['lens_best_layer']}, probe layer {sel['probe_best_layer']}, "
              f"ERB-LL window {sel['erb_ll']['window']} beta {sel['erb_ll']['beta']}, ERB-P window {sel['erb_p']['window']}.", ""]
    for labelset in ("pope", "repope"):
        for split in TEST_SPLITS:
            block = results["test"][labelset][split]
            lines += [f"## {labelset.upper()} / {split} (n={block['output']['n']})", "",
                      "| Method | AUROC | ΔAUROC vs output [95% CI] | Acc@dev-τ | F1 | Yes % | FN | FP | Acc native | "
                      "Acc @ matched yes-ratio | Oracle acc | ECE | ΔAcc vs output [95% CI] |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for name, row in block.items():
                at = row["at_dev_tau"]
                dev_cells = (f"{at['accuracy']:.2f} | {at['f1']:.2f} | {at['yes_ratio']:.1f} | {at['fn']} | {at['fp']}"
                             if at else "– | – | – | – | –")
                d_auc = fmt_ci(row["delta_auroc_vs_output"]) if "delta_auroc_vs_output" in row else "—"
                d_acc = fmt_ci(row["delta_accuracy_vs_output"]) if "delta_accuracy_vs_output" in row else "—"
                ece = f"{row['ece']:.2f}" if "ece" in row else "–"
                lines.append(f"| {NAMES.get(name, name)} | {row['auroc']:.2f} | {d_auc} | {dev_cells} | "
                             f"{row['native']['accuracy']:.2f} | {row['matched_yes_ratio_accuracy']:.2f} | "
                             f"{row['oracle_accuracy']:.2f} | {ece} | {d_acc} |")
            lines.append("")
    for labelset, err in results["errors"].items():
        lines += [f"## Error repair ({labelset})", "", "```", json.dumps({k: v for k, v in err.items()
                                                                          if k != "mean_lens_by_outcome"}, indent=1), "```", ""]
    return "\n".join(lines)


def figures(model: str, results: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    layers = results["layers"]
    x = np.arange(len(layers["probe_test_auroc"]))
    output_all = results["test"]["pope"]["all"]["output"]["auroc"]
    output_adv = results["test"]["pope"]["adversarial"]["output"]["auroc"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, suffix, ref, title in ((axes[0], "", output_all, "POPE (all)"),
                                   (axes[1], "_adversarial", output_adv, "POPE adversarial")):
        ax.plot(x, layers[f"probe_test_auroc{suffix}"], label="linear probe (fit on probe-train)", color="#2a6f97")
        ax.plot(x, layers[f"lens_test_auroc{suffix}"], label="logit lens (training-free)", color="#c8553d")
        ax.axhline(ref, color="#444", linestyle="--", label=f"output margin ({ref:.2f})")
        ax.set_title(f"{model}: {title}")
        ax.set_xlabel("residual stream after layer l")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test AUROC (%)")
    axes[0].set_ylim(30, 100)
    for ax in axes:
        ax.axhline(50, color="#bbb", linewidth=0.8)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "layer_auroc.png", dpi=160)
    plt.close(fig)

    lens = results["errors"]["pope"]["mean_lens_by_outcome"]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"tp": "#2a9d8f", "fn": "#e76f51", "tn": "#264653", "fp": "#f4a261"}
    for key, values in lens.items():
        ax.plot(np.arange(len(values)), values, label=key.upper(), color=colors[key])
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("mean logit-lens margin (yes − no)")
    ax.set_title(f"{model}: evidence trajectory by output outcome")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "lens_trajectory.png", dpi=160)
    plt.close(fig)

    share = layers.get("present_share_repope")
    if share:
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {"tp": "#2a9d8f", "true_miss": "#e76f51", "tn": "#264653", "true_false_yes": "#f4a261"}
        counts = layers.get("present_share_counts", {})
        for key, values in share.items():
            ax.plot(np.arange(len(values)), values, label=f"{key} (n={counts.get(key, '?')})", color=colors.get(key))
        ax.set_xlabel("residual stream after layer l")
        ax.set_ylabel("% called present by the layer-l probe (dev threshold)")
        ax.set_title(f"{model}: per-item evidence by greedy outcome (RePOPE labels)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "present_share.png", dpi=160)
        plt.close(fig)

    bins = results["errors"]["pope"].get("fn_by_area_quintile")
    if bins:
        fig, ax = plt.subplots(figsize=(6, 4))
        idx = np.arange(len(bins))
        ax.bar(idx - 0.2, [b["output_fn_rate"] for b in bins], 0.4, label="output", color="#e76f51")
        ax.bar(idx + 0.2, [b["erb_fn_rate"] for b in bins], 0.4, label="ERB-P", color="#2a6f97")
        ax.set_xticks(idx, [f"Q{i + 1}" for i in idx])
        ax.set_xlabel("object area quintile (Q1 = smallest)")
        ax.set_ylabel("missed-object rate (%)")
        ax.set_title(f"{model}: false negatives by object size")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fn_by_area.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--figures-only", action="store_true", help="Redraw figures and tables from results.json")
    args = parser.parse_args()
    root = ROOT / "outputs/readback" / args.model
    if args.figures_only:
        results = json.loads((root / "results.json").read_text(encoding="utf-8"))
        (root / "tables.md").write_text(tables(args.model, results), encoding="utf-8")
        figures(args.model, results, root / "figures")
        return
    config = json.loads((ROOT / "configs/readback.json").read_text(encoding="utf-8"))
    data = {k: read_jsonl(ROOT / v) for k, v in SPLIT_FILES.items()}
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    areas = json.loads((ROOT / "data/fcct/object_areas.json").read_text(encoding="utf-8"))
    external = external_scores(args.model, config["external_methods"], data)
    print(f"external methods: {sorted(external)}", flush=True)
    results = run_analysis(root, data, repope, areas, config, external, log=lambda m: print(m, flush=True))
    results["model"] = args.model
    results["config"] = config
    write_json(root / "results.json", results)
    (root / "tables.md").write_text(tables(args.model, results), encoding="utf-8")
    figures(args.model, results, root / "figures")
    print(json.dumps(results["go"], indent=1), flush=True)
    print("ANALYSIS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
