"""Analyse the 'Rethinking FCCT/IRI' study outputs into tables, figures and results.json.

    .venv/Scripts/python.exe scripts/rethink_analysis.py [--root outputs/rethink]

Pure CPU; reads only completed artifacts. Missing artifacts are reported, never invented.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fcct.io import read_results, write_json
from fcct.report import mcnemar, pope_answer

SPLITS = ("random", "popular", "adversarial")
# Reference categorical palette (fixed order, never cycled) and neutral ink.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHOD_COLOR = {"regular": SLOTS[0], "iri_paper": SLOTS[1], "c_iri": SLOTS[2], "vcd": SLOTS[3], "iri_uniform": SLOTS[4]}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
LABEL = {"regular": "Regular", "iri_paper": "IRI (paper weights)", "iri_uniform": "IRI w/o RR (uniform)",
         "c_iri": "C-IRI (calibrated)", "vcd": "VCD"}
PAPER = {  # Table 2 (LLaVA-1.5-7B); VCD row equals VCD's published MSCOCO numbers.
    "regular": {"random": (83.29, 81.33), "popular": (81.88, 80.06), "adversarial": (78.96, 77.57)},
    "iri_paper": {"random": (89.76, 89.32), "popular": (87.67, 87.07), "adversarial": (85.17, 84.18)},
    "vcd": {"random": (87.73, 87.16), "popular": (85.38, 85.06), "adversarial": (80.88, 81.33)},
}


def correct_vector(rows):
    return np.array([pope_answer(r["answer"]) == r["label"] for r in rows], dtype=float)


def metrics(rows):
    pred = [pope_answer(r["answer"]) for r in rows]
    gold = [r["label"] for r in rows]
    tp = sum(p == g == "yes" for p, g in zip(pred, gold))
    tn = sum(p == g == "no" for p, g in zip(pred, gold))
    fp = sum(p == "yes" and g == "no" for p, g in zip(pred, gold))
    fn = sum(p == "no" and g == "yes" for p, g in zip(pred, gold))
    n = len(rows)
    return {"n": n, "accuracy": 100 * (tp + tn) / n, "f1": 200 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "precision": 100 * tp / (tp + fp) if tp + fp else 0.0, "recall": 100 * tp / (tp + fn) if tp + fn else 0.0,
            "yes_ratio": 100 * (tp + fp) / n, "fp": fp, "fn": fn}


def paired_bootstrap(a, b, resamples, seed=0):
    """95% CI of mean(b - a) in percentage points, resampling questions."""
    rng = np.random.default_rng(seed)
    diff = (b - a) * 100
    idx = rng.integers(0, len(diff), size=(resamples, len(diff)))
    stats = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_stats(rows, temperatures):
    if not rows:
        return None
    lp_yes = np.array([r["lp_yes"] for r in rows])
    lp_no = np.array([r["lp_no"] for r in rows])
    label = np.array([r["label"] == "yes" for r in rows], dtype=bool)
    margin = lp_yes - lp_no
    correct_margin = np.where(label, margin, -margin)
    p_yes, p_no = np.exp(lp_yes), np.exp(lp_no)
    expected = {}
    for t in temperatures:  # two-way (Yes/No) first-token approximation of sampled accuracy
        expected[f"{t:g}"] = float(np.mean(1 / (1 + np.exp(-np.clip(correct_margin / t, -60, 60))))) * 100
    return {"n": len(rows), "auroc": auroc(margin, label.astype(int)) * 100,
            "argmax_accuracy": float(np.mean((margin > 0) == label)) * 100,
            "expected_sampled_accuracy_T1": float(np.mean(np.where(label, p_yes, p_no) / (p_yes + p_no))) * 100,
            "yes_no_mass": float(np.mean(p_yes + p_no)), "expected_accuracy_by_T": expected,
            "fp_argmax": int(np.sum((margin > 0) & ~label)), "fn_argmax": int(np.sum((margin <= 0) & label))}


def load(path):
    return read_results(path) if path.exists() else None


def analyse_model(root, key, resamples, temps):
    base = root / key
    result = {"generation": {}, "scores": {}, "missing": []}
    gen = {}
    for path in sorted((base / "gen").glob("*.jsonl")):
        method, protocol = path.stem.rsplit("_", 1) if not path.stem.endswith("_t05") else (path.stem[:-len("_sampling_t05")], "sampling_t05")
        gen[method, protocol] = read_results(path)
    for (method, protocol), rows in gen.items():
        entry = {}
        regular = gen.get(("regular", "sampling" if protocol == "sampling_t05" else protocol))
        for split in SPLITS + ("all",):
            group = rows if split == "all" else [r for r in rows if r["split"] == split]
            if not group:
                continue
            entry[split] = metrics(group)
            if regular and method != "regular" or (regular and protocol == "sampling_t05"):
                ref = {r["sample_id"]: r for r in regular}
                paired = [r for r in group if r["sample_id"] in ref]
                if len(paired) == len(group):
                    a = correct_vector([ref[r["sample_id"]] for r in paired])
                    b = correct_vector(paired)
                    mean, lo, hi = paired_bootstrap(a, b, resamples)
                    entry[split]["delta_vs_regular"] = {"pp": mean, "ci95": [lo, hi],
                                                        "mcnemar_p": mcnemar([{"label": r["label"], "answers": {
                                                            "regular": ref[r["sample_id"]]["answer"], "iri": r["answer"]}}
                                                            for r in paired])["p_value"]}
        result["generation"][f"{method}|{protocol}"] = entry
    for path in sorted((base / "scores").glob("*.jsonl")):
        rows = read_results(path)
        result["scores"][path.stem] = {s: score_stats([r for r in rows if r["split"] == s], temps) for s in SPLITS}
        result["scores"][path.stem]["all"] = score_stats(rows, temps)
    for name in ("selection.json", "calibration.json", "profile.json", "mechanism_groups.json"):
        if (base / name).exists():
            data = json.loads((base / name).read_text())
            if name == "mechanism_groups.json":
                data = {"counts": data["counts"], "traced": data["traced"]}
            result[name.split(".")[0]] = data
    result["mechanism"] = mechanism(base)
    ablations = {}
    for path in sorted((base / "ablations").glob("*.jsonl")):
        rows = read_results(path)
        ref = {r["sample_id"]: r for r in gen.get(("regular", "sampling"), [])}
        paired = [r for r in rows if r["sample_id"] in ref]
        entry = metrics(rows)
        if paired and len(paired) == len(rows):
            mean, lo, hi = paired_bootstrap(correct_vector([ref[r["sample_id"]] for r in paired]), correct_vector(paired), resamples)
            entry["delta_vs_regular"] = {"pp": mean, "ci95": [lo, hi]}
        ablations[path.stem.rsplit("_", 1)[0]] = entry
    result["ablations"] = ablations
    return result


def mechanism(base):
    out = {}
    val = {p.stem: {r["sample_id"]: r for r in read_results(p)} for p in (base / "val").glob("*.jsonl")}
    groups_path = base / "mechanism_groups.json"
    if not groups_path.exists():
        return None
    groups = json.loads(groups_path.read_text())["ids"]
    for g, ids in groups.items():
        entry = {"n": len(ids)}
        for method in ("iri_paper", "c_iri"):
            if method in val and ids:
                after = [val[method][i] for i in ids if i in val[method]]
                if g.startswith("fp"):
                    entry[f"{method}_fixed_pct"] = 100 * float(np.mean([r["lp_yes"] <= r["lp_no"] for r in after]))
                else:
                    entry[f"{method}_kept_pct"] = 100 * float(np.mean([r["lp_yes"] > r["lp_no"] for r in after]))
        trace = base / f"mechanism_{g}.jsonl"
        if trace.exists():
            curves = {}
            rows = [r for r in read_results(trace) if r["p_clean"] - r["p_corrupted"] > 0]
            for c in ("attention", "mlp", "hidden"):
                rr = np.array([[(v - r["p_corrupted"]) / (r["p_clean"] - r["p_corrupted"]) for v in r["p_patched"][c]]
                               for r in rows])
                curves[c] = {"mean": rr.mean(0).tolist(), "sem": (rr.std(0, ddof=1) / math.sqrt(len(rr))).tolist(),
                             "n": len(rr)} if len(rr) > 1 else None
            entry["last_token_rr"] = curves
        out[g] = entry
    total_fp = len(groups.get("fp_image", [])) + len(groups.get("fp_prior", []))
    out["fp_image_dependent_pct"] = 100 * len(groups.get("fp_image", [])) / total_fp if total_fp else None
    return out


# ------------------------------------------------------------------------ figures

def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(root, results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK, "text.color": INK,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    out.mkdir(parents=True, exist_ok=True)
    made = []
    # F1: FCCT heatmaps for LLaVA (diverging blue - neutral gray - red).
    profile = json.loads((ROOT / "outputs/fcct/profile.json").read_text())
    diverging = LinearSegmentedColormap.from_list("div", ["#104281", "#86b6ef", "#f0efec", "#f2a19a", "#a51f1e"])
    labels = ["early visual", "object visual", "late visual", "early text", "object text", "late text", "last token"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.1))
    for ax, comp, title in zip(axes, ("attention", "mlp", "hidden"), ("MHSA output", "MLP output", "Hidden state")):
        grid = np.array([[np.nan if v is None else v for v in profile["curves"][comp][g]] for g in profile["curves"][comp]])
        bound = np.nanmax(np.abs(grid))
        im = ax.imshow(grid, cmap=diverging, vmin=-bound, vmax=bound, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(7), labels, fontsize=8)
        ax.set_xlabel("Decoder layer")
        ax.set_title(title, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=7, colors=MUTED)
        cb.outline.set_visible(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Figure 1. FCCT recovery rate on LLaVA-1.5-7B (1,088 traced questions, 500 images)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig1_fcct_heatmaps.png", dpi=200)
    plt.close(fig)
    made.append("fig1_fcct_heatmaps.png")
    # F2: last-token RR curves on relative depth, both models.
    curves = {"LLaVA-1.5-7B": {c: profile["curves"][c]["last"] for c in ("attention", "mlp")}}
    if "profile" in results.get("qwen", {}) and results["qwen"]["profile"].get("curves_last"):
        curves["Qwen2.5-VL-3B"] = {c: results["qwen"]["profile"]["curves_last"][c] for c in ("attention", "mlp")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
    for ax, comp, title in zip(axes, ("attention", "mlp"), ("Last-token MHSA", "Last-token MLP")):
        for (model, data), color in zip(curves.items(), SLOTS):
            values = data[comp]
            x = np.arange(len(values)) / (len(values) - 1)
            ax.plot(x, values, color=color, linewidth=2, label=model)
        style(ax)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set(xlabel="Relative layer depth (0 = first, 1 = last)", ylabel="Mean recovery rate")
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 2. Last-token causal effect by depth", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig2_last_token_curves.png", dpi=200)
    plt.close(fig)
    made.append("fig2_last_token_curves.png")
    # F3: decoding-temperature confound (LLaVA adversarial).
    llava = results.get("llava", {})
    scores = llava.get("scores", {})
    if "regular" in scores:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        split = "adversarial"
        for method in ("regular", "c_iri", "vcd"):
            if method not in scores:
                continue
            if not scores[method].get(split):
                continue
            curve = scores[method][split]["expected_accuracy_by_T"]
            ts = [float(t) for t in curve]
            ax.plot(ts, list(curve.values()), color=METHOD_COLOR[method], linewidth=2, label=LABEL[method] + " (first-token model)")
        measured = [("greedy", 0.0), ("sampling_t05", 0.5), ("sampling", 1.0)]
        for method in ("regular", "c_iri", "vcd"):
            for protocol, t in measured:
                entry = llava["generation"].get(f"{method}|{protocol}", {}).get(split)
                if entry:
                    ax.plot([max(t, 0.02)], [entry["accuracy"]], marker="o", markersize=7, color=METHOD_COLOR[method],
                            markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none")
        ax.axhline(PAPER["iri_paper"][split][0], color=MUTED, linewidth=1, linestyle="--")
        ax.text(0.03, PAPER["iri_paper"][split][0] + 0.15, "IRI as published (85.17)", color=MUTED, fontsize=7, va="bottom")
        style(ax)
        ax.set(xlabel="Sampling temperature (greedy plotted at 0)", ylabel="Accuracy (%)", xlim=(0, 1.25))
        ax.set_title("Figure 3. POPE-adversarial accuracy vs decoding temperature (LLaVA)\nlines: first-token prediction; dots: measured generations",
                     loc="left", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "fig3_temperature_confound.png", dpi=200)
        plt.close(fig)
        made.append("fig3_temperature_confound.png")
    # F4: error decomposition (FP vs FN), LLaVA, all splits, both protocols.
    methods = [m for m in ("regular", "iri_paper", "iri_uniform", "c_iri", "vcd")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, protocol in zip(axes, ("sampling", "greedy")):
        present = [m for m in methods if f"{m}|{protocol}" in llava.get("generation", {})]
        x = np.arange(len(present))
        fp = [llava["generation"][f"{m}|{protocol}"]["all"]["fp"] for m in present]
        fn = [llava["generation"][f"{m}|{protocol}"]["all"]["fn"] for m in present]
        ax.bar(x - 0.2, fp, width=0.38, color=SLOTS[7], label="False positive (hallucinated yes)")
        ax.bar(x + 0.2, fn, width=0.38, color=SLOTS[0], label="False negative (missed object)")
        ax.set_xticks(x, [LABEL[m].replace(" (", "\n(") for m in present], fontsize=7)
        style(ax)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{'Sampling T=1 (paper protocol)' if protocol == 'sampling' else 'Greedy'}", loc="left")
    axes[0].set_ylabel("Errors over 9,000 questions")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Figure 4. Error decomposition on POPE (LLaVA-1.5-7B)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "fig4_error_decomposition.png", dpi=200)
    plt.close(fig)
    made.append("fig4_error_decomposition.png")
    # F5: mechanism: last-token RR for true positives vs image-driven hallucinations.
    mech = llava.get("mechanism") or {}
    if mech.get("tp", {}).get("last_token_rr") and mech.get("fp_image", {}).get("last_token_rr"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
        for ax, comp, title in zip(axes, ("attention", "mlp"), ("Last-token MHSA", "Last-token MLP")):
            for group, color, name in (("tp", SLOTS[0], "Correct yes (present object)"),
                                       ("fp_image", SLOTS[7], "Hallucinated yes (absent object)")):
                c = mech[group]["last_token_rr"][comp]
                if not c:
                    continue
                mean, sem = np.array(c["mean"]), np.array(c["sem"])
                ax.plot(range(len(mean)), mean, color=color, linewidth=2, label=f"{name}, n={c['n']}")
                ax.fill_between(range(len(mean)), mean - 1.96 * sem, mean + 1.96 * sem, color=color, alpha=0.15, linewidth=0)
            style(ax)
            ax.axhline(0, color=MUTED, linewidth=0.6)
            ax.set(xlabel="Decoder layer", ylabel="Recovery rate")
            ax.set_title(title, loc="left")
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Figure 5. Hallucinated and correct 'yes' use the same causal pathway (LLaVA, 95% CI)", x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out / "fig5_mechanism.png", dpi=200)
        plt.close(fig)
        made.append("fig5_mechanism.png")
    # F6: lambda selection on held-out data.
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    drawn = False
    for (model, data), color in zip(((k, results[k]) for k in ("llava", "qwen") if k in results), SLOTS):
        sel = data.get("selection")
        if not sel:
            continue
        grid = {float(k): v * 100 for k, v in sel["grid"].items()}
        ax.plot(list(grid), list(grid.values()), color=color, linewidth=2, marker="o", markersize=6,
                label=f"{'LLaVA-1.5-7B' if model == 'llava' else 'Qwen2.5-VL-3B'} (regular {sel['regular'] * 100:.1f})")
        drawn = True
    if drawn:
        style(ax)
        ax.set_xscale("log", base=2)
        ax.set(xlabel="λ multiplier m (C-IRI uses λ = m · λ_paper)", ylabel="Held-out accuracy (%)")
        ax.set_title("Figure 6. Held-out selection of injection strength", loc="left")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig6_lambda_selection.png", dpi=200)
        made.append("fig6_lambda_selection.png")
    plt.close(fig)
    return made


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/rethink")
    args = parser.parse_args()
    root = ROOT / args.root
    study = json.loads((ROOT / "configs/rethink.json").read_text())
    temps = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    results = {key: analyse_model(root, key, study["bootstrap_resamples"], temps)
               for key in ("llava", "qwen") if (root / key).exists()}
    results["paper_targets"] = PAPER
    results["figures"] = figures(root, results, root / "figures")
    write_json(root / "results.json", results)
    print(json.dumps({k: list(v) if isinstance(v, dict) else v for k, v in results.items()}, indent=1)[:2000])


if __name__ == "__main__":
    main()
