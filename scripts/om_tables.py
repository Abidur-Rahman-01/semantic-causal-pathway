"""LaTeX tables for the paper, generated from saved results only (no number is typed by hand).

    .venv/Scripts/python.exe -u scripts/om_tables.py

Reads outputs/omission/geometry/*.json, <model>/analysis.json, captions.json, int8_control.json,
universality.json; writes paper/tables/*.tex (booktabs). A table whose inputs are missing is skipped.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

OUT = ROOT / "outputs/omission"
TABLES = ROOT / "paper/tables"
MODELS = ["llava", "qwen", "qwen7b", "internvl"]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
CFG = {"base": r"\texttt{base}", "pad": r"\texttt{pad}", "tiles": r"\texttt{tiles}", "half": r"$\times0.5$",
       "high": r"$\times2$", "low": r"\texttt{1 tile}"}
DESCRIPTION = {
    ("llava", "base"): "HF default: short side 336, centre crop",
    ("llava", "pad"): "pad to square (CLIP mean), as original LLaVA-1.5",
    ("llava", "tiles"): r"\texttt{pad} view + $2{\times}2$ tiles (5 passes)",
    ("qwen", "half"): r"native resolution $\times0.5$", ("qwen", "base"): "native resolution (HF default)",
    ("qwen", "high"): r"native resolution $\times2$ (cap 4096 tokens)",
    ("internvl", "low"): r"one $448{\times}448$ view", ("internvl", "base"): "HF default: up to 12 tiles + thumbnail",
}
for c in ("half", "base", "high"):
    DESCRIPTION[("qwen7b", c)] = DESCRIPTION[("qwen", c)]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ci(s, d=1) -> str:
    return f"{s['estimate']:+.{d}f} \\scriptsize[{s['lo']:+.{d}f}, {s['hi']:+.{d}f}]"


def bold_if(text: str, cond: bool) -> str:
    return f"\\textbf{{{text}}}" if cond else text


def write(name: str, lines: list[str]):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {TABLES / name}.tex", flush=True)


def table_configs():
    from fcct.om_views import CONFIGS
    rows = []
    for m in MODELS:
        for c in CONFIGS[m]:
            g = load(OUT / "geometry" / f"{m}_{c}.json")
            if g is None:
                continue
            per_image = np.array(list(g["image_tokens"].values()), float)
            objs = list(g["objects"].values())
            tokens = np.array([o["tokens"] for o in objs], float)
            visible = np.array([o["visible"] for o in objs], float)
            rows.append(f"{NAMES[m]} & {CFG[c]} & {DESCRIPTION[(m, c)]} & {np.median(per_image):.0f} & "
                        f"{np.median(tokens):.0f} & {100 * (visible < 0.1).mean():.1f} \\\\")
        rows.append(r"\midrule")
    if not rows:
        return
    write("configs", [r"\begin{tabular}{llp{5.2cm}rrr}", r"\toprule",
                      r"Model & Config & Image $\to$ tokens & Tokens / image & Tokens / object & Out of view (\%) \\",
                      r"\midrule", *rows[:-1], r"\bottomrule", r"\end{tabular}"])


def table_r1(A):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Stage & AUROC & $\Delta$ vs.\ output & $\Delta$ adv. & $\Delta$ Q1 recall \\", r"\midrule"]
    for m, a in A.items():
        r1 = a["R1"]
        lines.append(f"{NAMES[m]} & O (output) & {r1['output']['all']:.2f} & -- & -- & -- \\\\")
        for s in r1["stage_order"] + [k for k in r1["stages"] if k not in r1["stage_order"]]:
            e = r1["stages"][s]
            stage, _, sup = s.partition("_")
            label = {"E": "E encoder", "P": "P projector", "Q": "Q last token"}.get(stage, f"I$_{{{stage[1:]}}}$ LLM image tok.")
            if sup == "full":
                label += " (80-label)"
            hit = e.get("retains_evidence_output_loses", False)
            lines.append(f" & {label} & {e['all']['auroc']:.2f} & {bold_if(ci(e['all']['delta_vs_output'], 2), hit)} & "
                         f"{ci(e['adversarial']['delta_vs_output'], 2)} & {ci(e['q1_recall_delta'])} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r1_stages", lines + [r"\end{tabular}"])


def table_r2(A, uni):
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Config & $n$ & Miss (\%) & Slope $b$ [95\% CI] & $\Delta$LL tokens$-$area & Predicted / observed miss (\%) \\",
             r"\midrule"]
    for m, a in A.items():
        r2 = a["R2"]
        for c, e in r2["per_config"].items():
            t, ar = e["tokens_law"], e["area_law"]
            oos = r2["out_of_sample"].get(c)
            pred = (f"{oos['predicted_miss_rate']:.1f} / {oos['observed']['estimate']:.1f} "
                    f"\\scriptsize[{oos['observed']['lo']:.1f}, {oos['observed']['hi']:.1f}]") if oos else "--"
            lines.append(f"{NAMES[m] if c == list(r2['per_config'])[0] else ''} & {CFG[c]} & {t['n']} & {t['miss_rate']:.1f} & "
                         f"{t['slope']:+.2f} \\scriptsize[{t['slope_lo']:+.2f}, {t['slope_hi']:+.2f}] & "
                         f"{t['loglik'] - ar['loglik']:+.1f} & {pred} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r2_law", lines + [r"\end{tabular}"])
    if uni:
        write("r2_universality", [
            f"% generated by scripts/om_tables.py from outputs/omission/universality.json",
            f"\\newcommand{{\\uniSlope}}{{{uni['shared']['slope']:+.2f}}}",
            f"\\newcommand{{\\uniCommonSlope}}{{{uni['common_slope']:+.2f}}}",
            f"\\newcommand{{\\uniChi}}{{{uni['lrt_vs_shared']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniDf}}{{{uni['lrt_vs_shared']['df']}}}",
            f"\\newcommand{{\\uniP}}{{{uni['lrt_vs_shared']['p']:.2g}}}",
            f"\\newcommand{{\\uniSlopeChi}}{{{uni['lrt_slope_only']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniSlopeP}}{{{uni['lrt_slope_only']['p']:.2g}}}",
            f"\\newcommand{{\\uniAreaChi}}{{{uni['area_lrt_vs_shared']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniSlopeDf}}{{{uni['lrt_slope_only']['df']}}}",
            f"\\newcommand{{\\uniNModels}}{{{len(uni['models'])}}}",
        ])


def table_r3(A):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Config & $\Delta$ recall Q1+Q2 & $\Delta$ FPR & $\Delta$AUROC RePOPE & $\Delta$AUROC DASH-B \\", r"\midrule"]
    for m, a in A.items():
        for k, (c, e) in enumerate(a["R3"].items()):
            lines.append(f"{NAMES[m] if k == 0 else ''} & {CFG[c]} & {bold_if(ci(e['recall_q1q2']['delta']), e['repairs_omissions'])} & "
                         f"{ci(e['fpr']['delta'])} & {ci(e['auroc_repope_all']['delta'], 2)} & {ci(e['auroc_dashb']['delta'], 2)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r3_resolution", lines + [r"\end{tabular}"])


def table_r4(A):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & True misses & Out of view & Not encoded & Encoded, lost downstream \\", r"\midrule"]
    for m, a in A.items():
        cl = a["R4"].get("classes")
        if not cl:
            continue
        cell = lambda k: f"{cl[k]['share']['estimate']:.0f}\\% \\scriptsize[{cl[k]['share']['lo']:.0f}, {cl[k]['share']['hi']:.0f}]"
        lines.append(f"{NAMES[m]} & {a['R4']['n_true_misses']} & {cell('out_of_view')} & {cell('not_encoded')} & {cell('lost_downstream')} \\\\")
    write("r4_taxonomy", lines + [r"\bottomrule", r"\end{tabular}"])


def table_r5(A):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Bench & Escalated & Cost & AUROC cheap & EBR & Always rich (cost) & EBR $-$ random \\", r"\midrule"]
    for m, a in A.items():
        r5 = a["R5"]
        for bench in ("repope", "dashb"):
            e = r5[bench]
            lines.append(f"{NAMES[m] if bench == 'repope' else ''} & {'RePOPE' if bench == 'repope' else 'DASH-B'} & "
                         f"{e['escalation_rate']:.1f}\\% & {e['relative_cost']:.2f}$\\times$ & {e['auroc_cheap']:.2f} & "
                         f"{e['auroc_ebr']:.2f} & {e['auroc_always_rich']:.2f} ({e['rich_relative_cost']:.1f}$\\times$) & "
                         f"{ci(e['delta_vs_random_escalation'], 2)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r5_ebr", lines + [r"\end{tabular}"])
    # Post-hoc diagnostic: where the items the rich configuration flips sit relative to the escalation band.
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Bench & In band (all) & Repaired misses & \ldots\ in band & New false yes & \ldots\ in band \\", r"\midrule"]
    for m, a in A.items():
        for bench in ("repope", "dashb"):
            f = a["R5"][bench].get("flip_diagnostic")
            if not f:
                continue
            share = lambda k: "--" if f[k]["share_in_band"] is None else f"{f[k]['share_in_band']:.0f}\\%"
            lines.append(f"{NAMES[m] if bench == 'repope' else ''} & {'RePOPE' if bench == 'repope' else 'DASH-B'} & "
                         f"{f['share_of_all_items_in_band']:.0f}\\% & {f['repaired_misses']['n']} & {share('repaired_misses')} & "
                         f"{f['new_false_positives']['n']} & {share('new_false_positives')} \\\\")
    write("r5_flips", lines + [r"\bottomrule", r"\end{tabular}"])


def table_captions(C):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Config & CHAIR$_s$ & CHAIR$_i$ & Object recall & Omission-law slope \\", r"\midrule"]
    for m in MODELS:
        if m not in C:
            continue
        d = C[m]["delta"]
        for c in d["configs"]:
            e, law = C[m][c], C[m][c]["omission_law"]
            lines.append(f"{NAMES[m] if c == d['configs'][0] else ''} & {CFG[c]} & {e['CHAIR_s']:.1f} & {e['CHAIR_i']:.2f} & "
                         f"{e['object_recall']:.1f} & {law['slope']:+.2f} \\scriptsize[{law['slope_lo']:+.2f}, {law['slope_hi']:+.2f}] \\\\")
        lines.append(f" & $\\Delta$ & & {ci(d['CHAIR_i'], 2)} & {ci(d['object_recall'])} & \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("captions", lines + [r"\end{tabular}"])


def table_int8(I):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Bench & AUROC bf16 & AUROC int8 & $\Delta$ [95\% CI] & Decision agreement & Mean $|\Delta$margin$|$ \\", r"\midrule"]
    for bench, e in I.items():
        lines.append(f"{'RePOPE' if bench == 'repope' else 'DASH-B'} & {e['auroc_bf16']:.2f} & {e['auroc_int8']:.2f} & "
                     f"{ci(e['delta_int8_minus_bf16'], 2)} & {e['decision_agreement']:.1f}\\% & {e['mean_abs_margin_diff']:.3f} \\\\")
    write("int8_control", lines + [r"\bottomrule", r"\end{tabular}"])


STATUS = {"pass": "pass", "pass_within_noise": r"pass$^\dagger$"}  # dagger: see app:amendments (int8 within noise)


def table_checks():
    """Implementation checks from every run.json: cached vs full forwards, and the read-back cross-check."""
    from fcct.om_views import CONFIGS
    verify, cross = [], []
    for m in MODELS:
        for c in CONFIGS[m]:
            run = load(OUT / m / c / "run.json")
            if run is None:
                continue
            splits = run["splits"]
            n = sum(s.get("verified_full_forwards", 0) for s in splits.values())
            worst = max(s.get("cached_vs_full_max_abs_diff", 0.0) for s in splits.values())
            verify.append(f"{NAMES[m]} & {CFG[c]} & {run['n_pass']} & {n} & {worst:.3f} \\\\")
            for split, s in splits.items():
                x = s.get("readback_cross_check")
                if not x or "skipped" in x:
                    continue
                cross.append(f"{NAMES[m]} & {split} & {x['rows']} & {100 * x['share_within_tolerance']:.2f} ({x['tolerance']:g}) & "
                             f"{100 * x['decision_agreement']:.2f} & {x['mean_abs_diff']:.3f} & "
                             f"{x['auroc_reference']:.2f} / {x['auroc_cached']:.2f} & {STATUS[x.get('status', 'pass')]}"
                             f"{' (uncached)' if s.get('path') == 'uncached' else ''} \\\\")
    if verify:
        write("checks_cached", [r"\begin{tabular}{llrrr}", r"\toprule",
                                r"Model & Config & Passes & Full forwards checked & Max $|\Delta$margin$|$ \\", r"\midrule",
                                *verify, r"\bottomrule", r"\end{tabular}"])
    if cross:
        write("checks_readback", [r"\begin{tabular}{llrrrrrl}", r"\toprule",
                                  r"Model & Split & Items & Within tol.\ (\%) (tol.) & Decision agr.\ (\%) & Mean $|\Delta|$ & AUROC uncached / cached & Status \\",
                                  r"\midrule", *cross, r"\bottomrule", r"\end{tabular}"])


def table_sensitivity(A):
    """R1 under the extended L2 grid (analysis_l2ext.json) against the pre-registered grid."""
    lines = [r"\begin{tabular}{lllrl}", r"\toprule",
             r"Model & Selection changed & New $\lambda$ & Max $|\Delta$AUROC$|$ change & R1 verdict (primary / extended) \\",
             r"\midrule"]
    any_row = False
    for m, a in A.items():
        s = load(OUT / m / "analysis_l2ext.json")
        if s is None:
            continue
        primary, ext = a["R1"], s["R1"]
        missing = set(primary["probe_selection"]) - set(ext["probe_selection"])
        if missing:  # an older, partial sensitivity run: never report it as complete
            print(f"sensitivity: {m} skipped, analysis_l2ext.json lacks {sorted(missing)}", flush=True)
            continue
        any_row = True
        changed = [k for k in primary["probe_selection"] if ext["probe_selection"].get(k) != primary["probe_selection"][k]]
        new_l2 = ", ".join(f"{k.replace('_', ' ')}: {ext['probe_selection'][k]['l2']:g}" for k in changed) or "--"
        diff = max((abs(ext["stages"][k]["all"]["auroc"] - primary["stages"][k]["all"]["auroc"])
                    for k in primary["stages"] if k in ext["stages"]), default=0.0)
        verdict = lambda v: r"\textsc{no loss}" if v.startswith("NO") else v.replace("DOWNSTREAM LOSS after", "loss after").replace("_", " ")
        lines.append(f"{NAMES[m]} & {len(changed)} & {new_l2} & {diff:.2f} & {verdict(primary['verdict'])} / {verdict(ext['verdict'])} \\\\")
    if any_row:
        write("sensitivity", lines + [r"\bottomrule", r"\end{tabular}"])


def table_macros(A, C, I):
    """Numbers quoted in the prose, as \\res{model}{key} (a missing key prints ?? in the PDF, never a stale value)."""
    defs = []

    def put(m, key, value):
        value = str(value)
        if re.fullmatch(r"[\[\]\d\s,.+-]+", value):  # numbers: typeset minus, not a hyphen
            value = value.replace("-", "$-$")
        defs.append(f"\\expandafter\\def\\csname res@{m}@{key}\\endcsname{{{value}}}")

    def put_ci(m, key, s, d=1, scale=1.0):
        put(m, key, f"{scale * s['estimate']:+.{d}f}")
        put(m, key + "CI", f"[{scale * s['lo']:+.{d}f}, {scale * s['hi']:+.{d}f}]")

    no_loss, ebr_works, law_holds, law_total, oos_holds, oos_total = 0, 0, 0, 0, 0, 0
    for m, a in A.items():
        r1 = a["R1"]
        put(m, "name", NAMES[m])
        put(m, "outAll", f"{r1['output']['all']:.1f}")
        no_loss += r1["verdict"].startswith("NO")
        token_stages = {k: v for k, v in r1["stages"].items() if k != "Q"}
        best = max(token_stages, key=lambda k: token_stages[k]["all"]["delta_vs_output"]["estimate"])
        put(m, "bestStage", best.split("_")[0] + (" (80-label)" if best.endswith("full") else ""))
        put_ci(m, "bestStageDelta", token_stages[best]["all"]["delta_vs_output"], 2)
        put_ci(m, "EDelta", r1["stages"]["E_matched"]["all"]["delta_vs_output"], 2)
        put_ci(m, "QDelta", r1["stages"]["Q"]["all"]["delta_vs_output"], 2)
        put_ci(m, "QSmall", r1["stages"]["Q"]["q1_recall_delta"], 1)
        put_ci(m, "ESmall", r1["stages"]["E_matched"]["q1_recall_delta"], 1)
        for c, e in a["R2"]["per_config"].items():
            law_total += 1
            law_holds += bool(e["tokens_law"]["holds"])
            put(m, f"miss@{c}", f"{e['tokens_law']['miss_rate']:.1f}")
            put(m, f"slope@{c}", f"{e['tokens_law']['slope']:+.2f}")
            put(m, f"medTok@{c}", f"{e['median_tokens']:.0f}")
        for c, o in a["R2"].get("out_of_sample", {}).items():
            oos_total += 1
            oos_holds += bool(o["holds"])
            put(m, f"pred@{c}", f"{o['predicted_miss_rate']:.1f}")
            put(m, f"obs@{c}", f"{o['observed']['estimate']:.1f}")
        for c, e in a["R3"].items():
            put_ci(m, f"recall@{c}", e["recall_q1q2"]["delta"], 1)
            put_ci(m, f"fpr@{c}", e["fpr"]["delta"], 1)
            put_ci(m, f"aurocDashb@{c}", e["auroc_dashb"]["delta"], 2)
        cl = a["R4"].get("classes", {})
        put(m, "misses", a["R4"].get("n_true_misses", "??"))
        for k in ("out_of_view", "not_encoded", "lost_downstream"):
            if k in cl:
                put(m, k.replace("_", ""), f"{cl[k]['share']['estimate']:.0f}")
        r5 = a["R5"]
        ebr_works += r5["verdict"] == "WORKS"
        for bench in ("repope", "dashb"):
            put_ci(m, f"ebr@{bench}", r5[bench]["delta_vs_cheap"], 2)
            put_ci(m, f"rich@{bench}", r5[bench]["delta_always_rich_vs_cheap"], 2)
            put(m, f"cost@{bench}", f"{r5[bench]['relative_cost']:.2f}")
        sens = load(OUT / m / "analysis_l2ext.json")
        if sens is not None:
            put(m, "sensVerdictSame", "yes" if sens["R1"]["verdict"] == r1["verdict"] else "no")
    put("all", "nModels", len(A))
    put("all", "nNoLoss", no_loss)
    put("all", "nEbrWorks", ebr_works)
    put("all", "nLawHolds", law_holds)
    put("all", "nLaw", law_total)
    put("all", "nOosHolds", oos_holds)
    put("all", "nOos", oos_total)
    if C:
        cap_holds = cap_total = chair_null = recall_up = cap_models = 0
        for m in MODELS:
            if m in C:
                cap_models += 1
                chair_null += C[m]["delta"]["CHAIR_i"]["lo"] <= 0 <= C[m]["delta"]["CHAIR_i"]["hi"]
                recall_up += C[m]["delta"]["object_recall"]["lo"] > 0
                for c in C[m]["delta"]["configs"]:  # every captioned configuration: slope CI entirely below 0
                    cap_total += 1
                    cap_holds += C[m][c]["omission_law"]["slope_hi"] < 0
                law = C[m]["base"]["omission_law"]  # the default configuration (InternVL's pair is low, base)
                put(m, "capSlope", f"{law['slope']:+.2f}")
                put(m, "capSlopeCI", f"[{law['slope_lo']:+.2f}, {law['slope_hi']:+.2f}]")
                put_ci(m, "capRecall", C[m]["delta"]["object_recall"], 1)
                put_ci(m, "capChairI", C[m]["delta"]["CHAIR_i"], 2)
        put("all", "nCapLawHolds", cap_holds)
        put("all", "nCapLaw", cap_total)
        put("all", "nCapModels", cap_models)
        put("all", "nCapChairNull", chair_null)  # CHAIR_i change: 95% CI includes 0
        put("all", "nCapRecallUp", recall_up)    # object recall change: 95% CI above 0
    if I:
        put("all", "int8Repope", f"{I['repope']['delta_int8_minus_bf16']['estimate']:+.2f}")
        put("all", "int8Dashb", f"{I['dashb']['delta_int8_minus_bf16']['estimate']:+.2f}")
    write("macros", ["% generated by scripts/om_tables.py; use \\res{model}{key}", r"\makeatletter",
                     r"\newcommand{\res}[2]{\@ifundefined{res@#1@#2}{\textbf{??}}{\csname res@#1@#2\endcsname}}",
                     *defs, r"\makeatother"])


def main():
    table_configs()
    table_checks()
    A = {m: load(OUT / m / "analysis.json") for m in MODELS}
    A = {m: v for m, v in A.items() if v is not None}
    if A:
        table_r1(A)
        table_r2(A, load(OUT / "universality.json"))
        table_r3(A)
        table_r4(A)
        table_r5(A)
        table_sensitivity(A)
    if (C := load(OUT / "captions.json")) is not None:
        table_captions(C)
    if (I := load(OUT / "int8_control.json")) is not None:
        table_int8(I)
    if A:
        table_macros(A, C, I)


if __name__ == "__main__":
    main()
