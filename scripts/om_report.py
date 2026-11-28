"""Cross-model summary and figures for the omission-flow study, generated from saved results only.

    .venv/Scripts/python.exe -u scripts/om_report.py

Reads outputs/omission/<model>/analysis.json, captions.json, followups.json and the int8 control store.
Writes outputs/omission/summary.md, outputs/omission/int8_control.json and outputs/omission/figures/*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

MODELS = ["llava", "qwen", "qwen7b", "internvl"]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B (int8)", "internvl": "InternVL3-8B (int8)"}
CONFIG_NAMES = {"base": "base", "pad": "pad", "tiles": "tiles", "half": "×0.5", "high": "×2", "low": "1 tile"}
# Reference palette (dataviz skill, references/palette.md), light mode, fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
OUT = ROOT / "outputs/omission"


def ci(stats, digits=2) -> str:
    return f"{stats['estimate']:+.{digits}f} [{stats['lo']:+.{digits}f}, {stats['hi']:+.{digits}f}]"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def stage_label(name: str, layers_total: dict, model: str) -> str:
    if name == "Q":
        return "Q (last token)"
    stage, supervision = name.split("_")
    tag = "" if supervision == "matched" else " (80-label)"
    if stage.startswith("I"):
        return f"I{stage[1:]} (LLM image tokens){tag}"
    return {"E": "E (encoder)", "P": "P (projector)"}[stage] + tag


def int8_control():
    """Qwen2.5-VL-3B int8 vs bf16, both prefix-cached in the base configuration."""
    from fcct.io import read_jsonl
    from fcct.om_analysis import paired_auroc_delta, unique_first
    from fcct.om_capture import RaggedStore
    from fcct.rb_data import question_object
    from fcct.rb_metrics import auroc
    stores = {}
    for key in ("qwen", "qwen3b_int8"):
        if not (OUT / key / "base" / "test" / "meta.json").exists():
            return None
    rows = {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in (("test", "pope.jsonl"), ("dashb", "dashb.jsonl"))}
    for key in ("qwen", "qwen3b_int8"):
        run = load(OUT / key / "base" / "run.json")
        captured = [] if run.get("margins_only") else ["E", "P"] + [f"I{l}" for l in run["layers"]]
        stages = {"test": captured, "dashb": []}
        stores[key] = {s: RaggedStore(OUT / key / "base" / s, rows[s], model=key, config="base", stages=stages[s],
                                      n_pass=1, readonly=True).load_margins()[:, 0] for s in rows}
    repope = load(ROOT / "data/fcct/repope_labels.json")
    test = rows["test"]
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    mask = unique_first(keys) & np.array([r["sample_id"] in repope for r in test])
    idx = np.flatnonzero(mask)
    y = np.array([repope.get(r["sample_id"]) == "yes" for r in test])[idx]
    g = np.array([str(r["image_id"]) for r in test])[idx]
    out = {}
    for bench, (a, b, labels, groups) in {
            "repope": (stores["qwen3b_int8"]["test"][idx], stores["qwen"]["test"][idx], y, g),
            "dashb": (stores["qwen3b_int8"]["dashb"], stores["qwen"]["dashb"],
                      np.array([r["label"] == "yes" for r in rows["dashb"]]), np.array([r["image_id"] for r in rows["dashb"]]))}.items():
        out[bench] = {"auroc_bf16": 100 * auroc(b, labels), "auroc_int8": 100 * auroc(a, labels),
                      "delta_int8_minus_bf16": paired_auroc_delta(a, b, labels, groups, 2000),
                      "decision_agreement": 100 * float(((a > 0) == (b > 0)).mean()),
                      "mean_abs_margin_diff": float(np.abs(a - b).mean())}
    (OUT / "int8_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------ figures

def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figure_law(A: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fcct.om_analysis import logistic_predict
    present = [m for m in MODELS if m in A]
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, present):
        _style(ax)
        laws = A[model]["R2"]["per_config"]
        configs = [c for c in A[model]["configs"] if c in laws]
        for k, c in enumerate(configs[:3]):
            bins = laws[c]["bins"]
            centres = [1 + b.get("median_tokens", b["lo"]) for b in bins]  # the law is fitted on log2(1 + k)
            rates = [b["miss_rate"] for b in bins]
            ax.plot(centres, rates, "o", color=SERIES[k], markersize=5, markeredgecolor=SURFACE, markeredgewidth=1,
                    zorder=3)
            fit = laws[c]["tokens_law"]
            x = np.logspace(0, np.log10(2001), 200)  # 1 + k
            p = 100 * logistic_predict(np.array([fit["intercept"], fit["slope"]]),
                                       np.stack([np.ones_like(x), np.log2(x)], 1))
            ax.plot(x, p, color=SERIES[k], linewidth=2, label=f"{CONFIG_NAMES[c]}")
        ax.set_xscale("log")
        ax.set_title(NAMES[model], fontsize=9, color=TEXT)
        ax.set_xlabel("1 + visual tokens covering the object", fontsize=8, color=TEXT2)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    axes[0].set_ylabel("miss rate of present objects (%)", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def figure_stages(A: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    present = [m for m in MODELS if m in A]
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, present):
        _style(ax)
        r1 = A[model]["R1"]
        order = r1["stage_order"]
        est = [r1["stages"][s]["all"]["delta_vs_output"]["estimate"] for s in order]
        lo = [r1["stages"][s]["all"]["delta_vs_output"]["lo"] for s in order]
        hi = [r1["stages"][s]["all"]["delta_vs_output"]["hi"] for s in order]
        xs = np.arange(len(order))
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.vlines(xs, lo, hi, color=SERIES[0], linewidth=2)
        ax.plot(xs, est, "o", color=SERIES[0], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.set_xticks(xs, [s.split("_")[0] for s in order], fontsize=8)
        ax.set_title(NAMES[model], fontsize=9, color=TEXT)
        ax.set_xlabel("stage (pixels → answer)", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("AUROC − output AUROC (points, RePOPE)", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def figure_ebr(A: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    present = [m for m in MODELS if m in A]
    fig, axes = plt.subplots(2, len(present), figsize=(3.2 * len(present), 5.4))
    axes = np.array(axes).reshape(2, len(present))
    for j, model in enumerate(present):
        r5 = A[model]["R5"]
        for i, bench in enumerate(("repope", "dashb")):
            ax = axes[i, j]
            _style(ax)
            e = r5[bench]
            points = [("cheap", 1.0, e["auroc_cheap"], SERIES[0]), ("EBR", e["relative_cost"], e["auroc_ebr"], SERIES[1]),
                      ("always rich", e["rich_relative_cost"], e["auroc_always_rich"], SERIES[2])]
            for name, x, yv, color in points:
                ax.plot([x], [yv], "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
                ax.annotate(name, (x, yv), textcoords="offset points", xytext=(6, 4), fontsize=7, color=TEXT)
            ax.set_xscale("log")
            ticks = sorted({1.0, round(e["relative_cost"], 2), round(e["rich_relative_cost"], 1)})
            ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_title(f"{NAMES[model]} — {'RePOPE' if bench == 'repope' else 'DASH-B'}", fontsize=8, color=TEXT)
            if i == 1:
                ax.set_xlabel("visual tokens per question (× cheap)", fontsize=8, color=TEXT2)
            if j == 0:
                ax.set_ylabel("AUROC (%)", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ tables

def main():
    A = {m: load(OUT / m / "analysis.json") for m in MODELS}
    A = {m: v for m, v in A.items() if v is not None}
    captions = load(OUT / "captions.json")
    followups = load(OUT / "followups.json")
    int8 = int8_control()
    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    L = ["# Where omission is born: stage-wise evidence flow and resolution in LVLMs", "",
         "Generated by `scripts/om_report.py` from saved results. Spec: "
         "`docs/superpowers/specs/2026-11-28-omission-flow-design.md`. AUROC in %; CIs are image-clustered paired "
         "bootstraps (2,000). Test = POPE with RePOPE labels: *all* = unique questions, *adv* = adversarial split.", ""]

    L += ["## R1. Where is the evidence for object presence lost?", "",
          "Δ = stage AUROC − output AUROC. A stage *retains evidence the output loses* if Δ ≥ +1.0 with CI > 0. "
          "Q1 recall: recall of the smallest-area fifth of present objects at the output's false-positive rate "
          "(output recall shown in the model row).", ""]
    for m, a in A.items():
        r1 = a["R1"]
        L += [f"**{NAMES[m]}** — output AUROC {r1['output']['all']:.2f} (all) / {r1['output']['adversarial']:.2f} (adv); "
              f"output Q1 recall {r1['output_recall_q1']:.1f}% at FPR {r1['output_fpr_all']:.1f}%. "
              f"**Verdict: {r1['verdict']}.**", "",
              "| Stage | AUROC all | Δ all [95% CI] | AUROC adv | Δ adv [95% CI] | Q1 recall | ΔQ1 recall [95% CI] | Probe τ / L2 (dev AUROC) |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
        names = r1["stage_order"] + [k for k in r1["stages"] if k not in r1["stage_order"]]
        for s in names:
            e = r1["stages"][s]
            sel = r1["probe_selection"].get(s)
            sel_text = f"{sel['tau']} / {sel['l2']:g} ({sel['dev_auroc']:.2f})" if sel else "read-back probe"
            L.append(f"| {stage_label(s, {}, m)} | {e['all']['auroc']:.2f} | {ci(e['all']['delta_vs_output'])} | "
                     f"{e['adversarial']['auroc']:.2f} | {ci(e['adversarial']['delta_vs_output'])} | "
                     f"{e['q1_recall_at_output_fpr']:.1f} | {ci(e['q1_recall_delta'], 1)} | {sel_text} |")
        L.append("")
    if A:
        figure_stages(A, figures / "stage_deltas.png")
        L += ["![Stage AUROC minus output AUROC](figures/stage_deltas.png)", ""]

    L += ["## R2. The coverage law: misses follow the number of visual tokens on the object", "",
          "Logistic regression of *miss* (output margin ≤ 0) on log2(1 + tokens) over unique RePOPE-confirmed positives. "
          "The law holds if the slope's CI is below 0. Area law: the same on log2(relative area).", "",
          "| Model | Config | n | Miss rate | Median tokens | Out of view | Slope tokens [95% CI] | Holds | Log-lik tokens | Log-lik area |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for m, a in A.items():
        for c, e in a["R2"]["per_config"].items():
            t, ar = e["tokens_law"], e["area_law"]
            L.append(f"| {NAMES[m]} | {CONFIG_NAMES[c]} | {t['n']} | {t['miss_rate']:.1f}% | {e['median_tokens']:.0f} | "
                     f"{e['out_of_view_share']:.1f}% | {t['slope']:+.3f} [{t['slope_lo']:+.3f}, {t['slope_hi']:+.3f}] | "
                     f"{'yes' if t['holds'] else 'no'} | {t['loglik']:.1f} | {ar['loglik']:.1f} |" if ar else "")
    L += ["", "**Out-of-sample:** the earlier-configuration law predicts each intervention's miss rate from its token "
          "coverage alone.", "",
          "| Model | Config | Earlier miss rate | Predicted | Observed [95% CI] | Prediction inside CI |", "|---|---|---:|---:|---:|---|"]
    for m, a in A.items():
        for c, e in a["R2"]["out_of_sample"].items():
            o = e["observed"]
            L.append(f"| {NAMES[m]} | {CONFIG_NAMES[c]} | {e['earlier_config_miss_rate']:.1f}% | {e['predicted_miss_rate']:.1f}% | "
                     f"{o['estimate']:.1f}% [{o['lo']:.1f}, {o['hi']:.1f}] | {'yes' if e['holds'] else 'no'} |")
    uni = None
    laws = {m: np.load(OUT / m / "law_data.npz") for m in A if (OUT / m / "law_data.npz").exists()}
    if len(laws) >= 2:
        from fcct.om_analysis import universality
        uni = universality({m: (d["x"], d["miss"]) for m, d in laws.items()})
        area_uni = universality({m: (np.log2(d["area"]), d["miss"]) for m, d in laws.items()})
        uni["area_lrt_vs_shared"] = area_uni["lrt_vs_shared"]
        (OUT / "universality.json").write_text(json.dumps(uni, indent=2), encoding="utf-8")
    if uni:
        L += ["", f"**Universality across models** (earlier configurations): shared curve slope {uni['shared']['slope']:+.3f}; "
              f"LRT model-specific vs shared χ²={uni['lrt_vs_shared']['chi2']:.1f} (df {uni['lrt_vs_shared']['df']}, "
              f"p={uni['lrt_vs_shared']['p']:.2g}); slope-only χ²={uni['lrt_slope_only']['chi2']:.1f} "
              f"(df {uni['lrt_slope_only']['df']}, p={uni['lrt_slope_only']['p']:.2g}); common slope with model intercepts "
              f"{uni['common_slope']:+.3f}. For comparison, the same test on log relative area: "
              f"χ²={uni['area_lrt_vs_shared']['chi2']:.1f} (p={uni['area_lrt_vs_shared']['p']:.2g}). A smaller χ² for "
              f"tokens than for area means token coverage brings the models' curves closer together."]
    if A:
        figure_law(A, figures / "coverage_law.png")
        L += ["", "![Coverage law](figures/coverage_law.png)", ""]

    L += ["## R3. Resolution is causal: within-model interventions", "",
          "Recall of the two smallest area fifths and the false-positive rate, both at margin > 0; AUROC threshold-free. "
          "LLaVA `tiles` answers yes if any of its five views does (for this table only).", "",
          "| Model | Config | Recall Q1+Q2 earlier → config | Δ [95% CI] | FPR earlier → config | ΔFPR [95% CI] | ΔAUROC RePOPE [95% CI] | ΔAUROC DASH-B [95% CI] | Repairs omissions |",
          "|---|---|---|---:|---|---:|---:|---:|---|"]
    for m, a in A.items():
        for c, e in a["R3"].items():
            L.append(f"| {NAMES[m]} | {CONFIG_NAMES[c]} | {e['recall_q1q2']['earlier']:.1f} → {e['recall_q1q2']['config']:.1f} | "
                     f"{ci(e['recall_q1q2']['delta'], 1)} | {e['fpr']['earlier']:.1f} → {e['fpr']['config']:.1f} | "
                     f"{ci(e['fpr']['delta'], 1)} | {ci(e['auroc_repope_all']['delta'])} | {ci(e['auroc_dashb']['delta'])} | "
                     f"{'**yes**' if e['repairs_omissions'] else 'no'} |")

    L += ["", "## R4. Taxonomy of the earlier configuration's true misses", "",
          "| Model | True misses | Out of view | Not encoded (E below its threshold) | Encoded, lost downstream | Repaired by (share of class) |",
          "|---|---:|---:|---:|---:|---|"]
    for m, a in A.items():
        r4 = a["R4"]
        if "classes" not in r4:
            continue
        cl = r4["classes"]
        cell = lambda k: f"{cl[k]['n']} ({cl[k]['share']['estimate']:.0f}% [{cl[k]['share']['lo']:.0f}, {cl[k]['share']['hi']:.0f}])"
        repaired = "; ".join(f"{k.replace('_', ' ')}: " + ", ".join(f"{CONFIG_NAMES[c]} {v:.0f}%" for c, v in cl[k]["repaired_by"].items()
                                                                if v is not None) for k in cl if cl[k]["n"])
        L.append(f"| {NAMES[m]} | {r4['n_true_misses']} | {cell('out_of_view')} | {cell('not_encoded')} | "
                 f"{cell('lost_downstream')} | {repaired} |")

    L += ["", "## R5. Evidence-Budgeted Resolution (EBR)", "",
          "Escalate to the rich configuration only when the cheap margin is near the dev threshold; budget ≤ 1.5× the cheap "
          "configuration's visual tokens. WORKS if ΔAUROC ≥ +0.5 (RePOPE) and ≥ +1.0 (DASH-B) with CI > 0 and EBR beats "
          "random escalation at the same rate on at least one benchmark.", "",
          "| Model | Cheap → rich | Bench | Escalated | Cost (× cheap) | AUROC cheap | EBR | Always rich (cost) | ΔEBR [95% CI] | EBR − random [95% CI] | Rich gain kept | Verdict |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m, a in A.items():
        r5 = a["R5"]
        for bench in ("repope", "dashb"):
            e = r5[bench]
            kept = f"{e['share_of_rich_gain_kept']:.0f}%" if e["share_of_rich_gain_kept"] is not None else "—"
            L.append(f"| {NAMES[m]} | {' → '.join(CONFIG_NAMES[c] for c in r5['pair'])} | {'RePOPE' if bench == 'repope' else 'DASH-B'} | "
                     f"{e['escalation_rate']:.1f}% | {e['relative_cost']:.2f} | {e['auroc_cheap']:.2f} | {e['auroc_ebr']:.2f} | "
                     f"{e['auroc_always_rich']:.2f} ({e['rich_relative_cost']:.1f}×) | {ci(e['delta_vs_cheap'])} | "
                     f"{ci(e['delta_vs_random_escalation'])} | {kept} | {'**' + r5['verdict'] + '**' if bench == 'repope' else ''} |")
    L += ["", "**Flip diagnostic (post hoc, descriptive).** Items whose decision (margin > 0) the rich configuration "
          "flips, and the share of them inside EBR's escalation band:", "",
          "| Model | Bench | Items in band | Repaired misses (in band) | New false yes (in band) | Lost hits (in band) | Fixed false yes (in band) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for m, a in A.items():
        for bench in ("repope", "dashb"):
            f = a["R5"][bench].get("flip_diagnostic")
            if not f:
                continue
            cell = lambda k: f"{f[k]['n']} ({'—' if f[k]['share_in_band'] is None else format(f[k]['share_in_band'], '.0f') + '%'})"
            L.append(f"| {NAMES[m]} | {'RePOPE' if bench == 'repope' else 'DASH-B'} | {f['share_of_all_items_in_band']:.1f}% | "
                     f"{cell('repaired_misses')} | {cell('new_false_positives')} | {cell('lost_hits')} | {cell('fixed_false_positives')} |")
    claimed = sum(a["R5"]["verdict"] == "WORKS" for a in A.values())
    L += ["", f"EBR WORKS for {claimed} of {len(A)} models; the pre-registered method claim needs ≥ 3 of 4: "
          f"**{'CLAIMED' if claimed >= 3 else 'NOT CLAIMED'}**."]
    if A:
        figure_ebr(A, figures / "ebr_cost.png")
        L += ["", "![EBR cost vs AUROC](figures/ebr_cost.png)"]

    if captions:
        L += ["", "## Generation: CHAIR, object recall and the omission law in captions", "",
              f"Protocol: {captions['protocol']['prompt']!r}, greedy, {captions['protocol']['max_new_tokens']} new tokens; "
              f"CHAIR {captions['protocol']['chair_source']}.", "",
              "| Model | Config | CHAIR_s | CHAIR_i | Object recall | Words | Omission-law slope [95% CI] |", "|---|---|---:|---:|---:|---:|---:|"]
        for m in MODELS:
            if m not in captions:
                continue
            for c in captions[m]["delta"]["configs"]:
                e = captions[m][c]
                law = e["omission_law"]
                L.append(f"| {NAMES[m]} | {CONFIG_NAMES[c]} | {e['CHAIR_s']:.1f} | {e['CHAIR_i']:.2f} | {e['object_recall']:.1f} | "
                         f"{e['mean_words']:.0f} | {law['slope']:+.3f} [{law['slope_lo']:+.3f}, {law['slope_hi']:+.3f}] |")
            d = captions[m]["delta"]
            L.append(f"| {NAMES[m]} | Δ {CONFIG_NAMES[d['configs'][1]]} − {CONFIG_NAMES[d['configs'][0]]} | | "
                     f"{ci(d['CHAIR_i'])} | {ci(d['object_recall'], 1)} | | |")

    if int8:
        L += ["", "## Quantisation control (Qwen2.5-VL-3B, int8 vs bf16, same answer tokens and cached path)", "",
              "| Bench | AUROC bf16 | AUROC int8 | Δ int8 − bf16 [95% CI] | Decision agreement | Mean abs Δmargin |", "|---|---:|---:|---:|---:|---:|"]
        for bench, e in int8.items():
            L.append(f"| {'RePOPE' if bench == 'repope' else 'DASH-B'} | {e['auroc_bf16']:.2f} | {e['auroc_int8']:.2f} | "
                     f"{ci(e['delta_int8_minus_bf16'])} | {e['decision_agreement']:.1f}% | {e['mean_abs_margin_diff']:.3f} |")

    if followups:
        b3, b4 = followups["B3_llava_dashb"], followups["B4_internvl_c3"]
        c = b3["contributions"]
        L += ["", "## Open items of the read-back study", "",
              f"**LLaVA on DASH-B (read-back +{b3['delta_auroc']:.2f} AUROC).** The output answers yes to "
              f"{b3['output_yes_rate_on_negatives']:.1f}% of absent objects. The AUROC gain splits into "
              f"{c['negatives_output_yes']:+.2f} (absent objects the output called present), {c['positives_output_yes']:+.2f} "
              f"(present objects called present), {c['positives_output_no']:+.2f} and {c['negatives_output_no']:+.2f} (items the "
              f"output called absent): read-back re-ranks the collapsed yes mass. At the output's yes-ratio, false yes "
              f"{b3['at_output_yes_ratio']['false_yes_output']} → {b3['at_output_yes_ratio']['false_yes_erb']}, misses "
              f"{b3['at_output_yes_ratio']['missed_output']} → {b3['at_output_yes_ratio']['missed_erb']}.", "",
              "**InternVL3 C3 against a calibrated confidence.** Correctness probe vs confidence AUROC:", "",
              "| Bench | Probe | |margin| | Platt (dev) | Platt + object prior | Probe − Platt [95% CI] | Survives |", "|---|---:|---:|---:|---:|---:|---|"]
        for bench in ("pope", "dashb"):
            e = b4[bench]
            L.append(f"| {'POPE adv (RePOPE)' if bench == 'pope' else 'DASH-B'} | {e['probe_auroc']:.2f} | {e['abs_margin']['auroc']:.2f} | "
                     f"{e['calibrated']['auroc']:.2f} | {e['calibrated_with_prior']['auroc']:.2f} | "
                     f"{ci(e['calibrated']['probe_minus'])} | {'yes' if e['survives_calibration'] else '**no**'} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
