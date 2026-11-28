"""Omission-flow analysis: pre-registered rules R1-R5 (docs/superpowers/specs/2026-11-28-omission-flow-design.md).

    .venv/Scripts/python.exe -u scripts/om_analyze.py --model qwen

Evaluation sets (RePOPE labels; questions RePOPE removed are excluded):
  all          unique POPE test questions (each repeated positive counted once)
  adversarial  every question of the adversarial split (no repeats within a split)
R1 compares token-stage MIL probes and the last-token probe (Q) with the read-back output margin O, both
from the uncached read-back path. R2-R5 use this study's prefix-cached margins for every configuration.
Writes outputs/omission/<model>/analysis.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

N_BOOT = 2000
SEED = 17
RANDOM_DRAWS = 10


def load_rows():
    from fcct.io import read_jsonl
    return {s: read_jsonl(ROOT / "data/fcct" / f) for s, f in
            (("dev", "val.jsonl"), ("test", "pope.jsonl"), ("dashb", "dashb.jsonl"))}


def margins(model, config, split, rows):
    from fcct.om_capture import RaggedStore
    base = ROOT / "outputs/omission" / model / config
    run = json.loads((base / "run.json").read_text(encoding="utf-8"))
    stages = []
    if split in ("dev", "test"):
        stages = ["E", "P"] + [f"I{l}" for l in run["layers"]]
    return RaggedStore(base / split, rows, model=model, config=config, stages=stages, n_pass=run["n_pass"], readonly=True).load_margins()


def decision_margin(model, config, m):
    """Single yes/no margin per question: pass 0, or the most confident 'yes' over LLaVA's five tile passes."""
    return m.max(1) if (model == "llava" and config == "tiles") else m[:, 0]


def stat_ci(fn, groups):
    from fcct.rb_metrics import cluster_bootstrap
    return cluster_bootstrap(fn, groups, n=N_BOOT, seed=SEED)


def main():
    global N_BOOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b", "internvl"])
    parser.add_argument("--probe-dir", default="probes", help="probes_quick for a pipeline check")
    parser.add_argument("--out", help="default outputs/omission/<model>/analysis.json")
    parser.add_argument("--n-boot", type=int, default=2000, help="pipeline checks only; results use 2,000")
    args = parser.parse_args()
    N_BOOT = args.n_boot
    model = args.model

    from fcct.io import write_json
    from fcct.om_analysis import (coverage_x, ebr_apply, ebr_fit, law_fit, logistic_predict, paired_auroc_delta,
                                  random_escalation_auroc, recall_at_output_fpr, scale, threshold_at_fpr,
                                  unique_first)
    from fcct.om_views import CONFIGS, EARLIER, METHOD_PAIR
    from fcct.rb_data import question_object
    from fcct.rb_metrics import auroc

    rows = load_rows()
    test = rows["test"]
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    areas = json.loads((ROOT / "data/fcct/object_areas.json").read_text(encoding="utf-8"))
    ids = [r["sample_id"] for r in test]
    groups = np.array([str(r["image_id"]) for r in test])
    keep = np.array([i in repope for i in ids])
    y = np.array([repope.get(i) == "yes" for i in ids])
    keys = [(r["image_id"], question_object(r), r["label"]) for r in test]
    sets = {"all": unique_first(keys) & keep,
            "adversarial": np.array([r["split"] == "adversarial" for r in test]) & keep}
    configs = list(CONFIGS[model])
    earlier = EARLIER[model]
    geometry = {c: json.loads((ROOT / f"outputs/omission/geometry/{model}_{c}.json").read_text(encoding="utf-8"))
                for c in configs}
    M = {c: {s: margins(model, c, s, rows[s]) for s in ("dev", "test", "dashb")} for c in configs}
    decision = {c: {s: decision_margin(model, c, M[c][s]) for s in M[c]} for c in configs}

    # Unique RePOPE-confirmed positives with COCO boxes and an area; area quintiles over them.
    positives = sets["all"] & y
    area = np.array([areas.get(i, np.nan) for i in ids])
    with_area = positives & np.isfinite(area)
    edges = np.quantile(area[with_area], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintile = np.full(len(ids), -1)
    for k in range(5):
        lo, hi = edges[k], edges[k + 1]
        quintile[with_area & (area >= lo) & ((area < hi) if k < 4 else (area <= hi))] = k
    small1, small2 = quintile == 0, (quintile == 0) | (quintile == 1)
    negatives_all = sets["all"] & ~y
    result = {"model": model, "configs": configs, "earlier_config": earlier, "n_boot": N_BOOT,
              "counts": {k: int(v.sum()) for k, v in sets.items()} | {"positives_all": int(positives.sum()),
                                                                       "q1_positives": int(small1.sum())},
              "area_quintile_edges": edges.tolist()}

    # ---------------- R1: localisation --------------------------------------------------------------
    readback = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")
    if list(readback["ids"]) != ids:
        raise ValueError("Read-back test scores are not aligned with pope.jsonl")
    O = readback["output"]
    scores = {"Q": readback["probe_best"]}
    probe_dir = ROOT / "outputs/omission" / model / earlier / args.probe_dir
    probe_meta = {}
    for path in sorted(probe_dir.glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        npz = np.load(path.with_suffix(".npz"))
        if list(npz["test_ids"]) != ids:
            raise ValueError(f"{path} is not aligned with pope.jsonl")
        name = f"{meta['stage']}_{meta['supervision']}"
        scores[name] = npz["test"]
        probe_meta[name] = {k: meta[k] for k in ("tau", "l2", "dev_auroc", "train_pairs")}
    r1 = {"output": {}, "stages": {}, "probe_selection": probe_meta}
    for subset, mask in sets.items():
        idx = np.flatnonzero(mask)
        r1["output"][subset] = 100 * auroc(O[idx], y[idx])
    fpr_out = float((O[negatives_all] > 0).mean())
    r1["output_fpr_all"] = 100 * fpr_out
    r1["output_recall_q1"] = 100 * float((O[small1] > 0).mean())
    for name, s in scores.items():
        entry = {}
        for subset, mask in sets.items():
            idx = np.flatnonzero(mask)
            entry[subset] = {"auroc": 100 * auroc(s[idx], y[idx]),
                             "delta_vs_output": paired_auroc_delta(s[idx], O[idx], y[idx], groups[idx], N_BOOT)}
        idx = np.flatnonzero(sets["all"])
        s_all, o_all, y_all, q1_all = s[idx], O[idx], y[idx], small1[idx]

        def recall_delta(i, s_all=s_all):
            return (recall_at_output_fpr(s_all[i], o_all[i], y_all[i], q1_all[i])
                    - 100 * float((o_all[i][q1_all[i]] > 0).mean()))
        entry["q1_recall_at_output_fpr"] = recall_at_output_fpr(s_all, o_all, y_all, q1_all)
        entry["q1_recall_delta"] = stat_ci(recall_delta, groups[idx])
        qualifies = [sub for sub in sets if entry[sub]["delta_vs_output"]["estimate"] >= 1.0
                     and entry[sub]["delta_vs_output"]["lo"] > 0]
        entry["retains_evidence_output_loses"] = bool(qualifies)
        entry["small_object_gain"] = bool(entry["q1_recall_delta"]["estimate"] >= 5.0 and entry["q1_recall_delta"]["lo"] > 0)
        r1["stages"][name] = entry
    order = ["E_matched", "P_matched"] + sorted([k for k in scores if k.startswith("I") and k.endswith("matched")],
                                                key=lambda k: int(k[1:].split("_")[0])) + ["Q"]
    losing = [k for k in order if k in r1["stages"] and r1["stages"][k]["retains_evidence_output_loses"]]
    r1["verdict"] = f"DOWNSTREAM LOSS after {losing[0]}" if losing else "NO DETECTABLE DOWNSTREAM LOSS"
    r1["stage_order"] = [k for k in order if k in r1["stages"]]
    result["R1"] = r1

    # ---------------- R2: coverage law -------------------------------------------------------------
    def law_inputs(config):
        objects = geometry[config]["objects"]
        sel = np.array([p and (i in objects) for p, i in zip(positives, ids)])
        tokens = np.array([objects[i]["tokens"] if s else 0 for s, i in zip(sel, ids)])
        visible = np.array([objects[i]["visible"] if s else 0 for s, i in zip(sel, ids)])
        return sel, tokens, visible
    r2 = {"per_config": {}, "out_of_sample": {}}
    law_configs = [c for c in configs if not (model == "llava" and c == "tiles")]
    for c in law_configs:
        sel, tokens, visible = law_inputs(c)
        miss = decision[c]["test"] <= 0
        fit = law_fit(coverage_x(tokens[sel]), miss[sel], groups[sel], N_BOOT)
        area_fit = law_fit(np.log2(area[sel]), miss[sel], groups[sel], N_BOOT) if np.isfinite(area[sel]).all() else None
        bins = []
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 9)):
            b = sel & (tokens >= lo) & (tokens < hi)
            if b.sum() >= 10:
                bins.append({"lo": lo, "hi": hi, "n": int(b.sum()), "miss_rate": 100 * float(miss[b].mean()),
                             "median_tokens": float(np.median(tokens[b]))})
        r2["per_config"][c] = {"tokens_law": fit, "area_law": area_fit, "bins": bins,
                               "median_tokens": float(np.median(tokens[sel])), "n": int(sel.sum()),
                               "out_of_view_share": 100 * float((visible[sel] < 0.1).mean())}
    sel, tokens, _ = law_inputs(earlier)
    law_path = (Path(args.out).with_suffix(".law.npz") if args.out else ROOT / "outputs/omission" / model / "law_data.npz")
    np.savez(law_path, x=coverage_x(tokens[sel]),
             miss=(decision[earlier]["test"] <= 0)[sel], tokens=tokens[sel], area=area[sel], groups=groups[sel])
    base_fit = r2["per_config"][earlier]["tokens_law"]
    coef = np.array([base_fit["intercept"], base_fit["slope"]])
    for c in law_configs:
        if c == earlier:
            continue
        sel, tokens, _ = law_inputs(c)
        miss = decision[c]["test"] <= 0
        x = coverage_x(tokens[sel])
        predicted = 100 * float(logistic_predict(coef, np.stack([np.ones_like(x), x], 1)).mean())
        idx = np.flatnonzero(sel)
        observed = stat_ci(lambda i: 100 * float(miss[idx][i].mean()), groups[idx])
        base_sel = law_inputs(earlier)[0]
        r2["out_of_sample"][c] = {"predicted_miss_rate": predicted, "observed": observed,
                                  "earlier_config_miss_rate": 100 * float((decision[earlier]["test"] <= 0)[base_sel].mean()),
                                  "holds": bool(observed["lo"] <= predicted <= observed["hi"])}
    result["R2"] = r2

    # ---------------- R3: resolution intervention ----------------------------------------------------
    r3 = {}
    dash_y = np.array([r["label"] == "yes" for r in rows["dashb"]])
    dash_groups = np.array([r["image_id"] for r in rows["dashb"]])
    for c in configs:
        if c == earlier:
            continue
        d1, d0 = decision[c]["test"], decision[earlier]["test"]
        idx = np.flatnonzero(sets["all"])
        yy, s2 = y[idx], small2[idx]

        def d_recall(i):
            return 100 * float((d1[idx][i][s2[i]] > 0).mean() - (d0[idx][i][s2[i]] > 0).mean())

        def d_fpr(i):
            neg = ~yy[i]
            return 100 * float((d1[idx][i][neg] > 0).mean() - (d0[idx][i][neg] > 0).mean())
        entry = {"recall_q1q2": {"earlier": 100 * float((d0[small2] > 0).mean()), "config": 100 * float((d1[small2] > 0).mean()),
                                 "delta": stat_ci(d_recall, groups[idx])},
                 "fpr": {"earlier": 100 * float((d0[negatives_all] > 0).mean()), "config": 100 * float((d1[negatives_all] > 0).mean()),
                         "delta": stat_ci(d_fpr, groups[idx])},
                 "auroc_repope_all": {"earlier": 100 * auroc(d0[idx], yy), "config": 100 * auroc(d1[idx], yy),
                                      "delta": paired_auroc_delta(d1[idx], d0[idx], yy, groups[idx], N_BOOT)},
                 "auroc_dashb": {"earlier": 100 * auroc(decision[earlier]["dashb"], dash_y),
                                 "config": 100 * auroc(decision[c]["dashb"], dash_y),
                                 "delta": paired_auroc_delta(decision[c]["dashb"], decision[earlier]["dashb"], dash_y,
                                                             dash_groups, N_BOOT)}}
        entry["repairs_omissions"] = bool(entry["recall_q1q2"]["delta"]["estimate"] >= 5 and entry["recall_q1q2"]["delta"]["lo"] > 0)
        r3[c] = entry
    result["R3"] = r3

    # ---------------- R4: taxonomy of true misses --------------------------------------------------
    sel, tokens, visible = law_inputs(earlier)
    true_miss = sel & (decision[earlier]["test"] <= 0)
    E = scores.get("E_matched")
    r4 = {"n_true_misses": int(true_miss.sum())}
    if E is not None:
        tE = threshold_at_fpr(E, negatives_all, fpr_out)
        classes = {"out_of_view": true_miss & (visible < 0.1)}
        classes["not_encoded"] = true_miss & ~classes["out_of_view"] & (E <= tE)
        classes["lost_downstream"] = true_miss & ~classes["out_of_view"] & (E > tE)
        tm_idx = np.flatnonzero(true_miss)
        r4["classes"] = {}
        for name, mask in classes.items():
            share = stat_ci(lambda i, m=mask[tm_idx]: 100 * float(m[i].mean()), groups[tm_idx])
            repaired = {c: (100 * float((decision[c]["test"][mask] > 0).mean()) if mask.any() else None)
                        for c in configs if c != earlier}
            r4["classes"][name] = {"n": int(mask.sum()), "share": share, "repaired_by": repaired,
                                   "median_tokens": float(np.median(tokens[mask])) if mask.any() else None}
        r4["E_threshold_at_output_fpr"] = tE
    result["R4"] = r4

    # ---------------- R5: Evidence-Budgeted Resolution ------------------------------------------------
    cheap, rich = METHOD_PAIR[model]

    def features(split):
        m = M[rich][split]
        return np.column_stack([m[:, 0], m[:, 1:].max(1)]) if (model == "llava" and rich == "tiles") else m[:, :1]

    def cost(config, split):
        spent = geometry[config]["image_tokens"]
        return np.array([spent[r["image"]] for r in rows[split]], dtype=float)
    dev_y = np.array([r["label"] == "yes" for r in rows["dev"]])
    params = ebr_fit(M[cheap]["dev"][:, 0], features("dev"), dev_y, cost(cheap, "dev"), cost(rich, "dev"), budget=1.5)
    r5 = {"pair": [cheap, rich], "params": {k: v for k, v in params.items() if k != "grid"}, "dev_grid": params["grid"]}
    for bench in ("repope", "dashb"):
        if bench == "repope":
            idx = np.flatnonzero(sets["all"])
            labels, grp, split = y[idx], groups[idx], "test"
        else:
            idx = np.arange(len(rows["dashb"]))
            labels, grp, split = dash_y, dash_groups, "dashb"
        m0 = M[cheap][split][:, 0][idx]
        feats = features(split)[idx]
        ebr, escalated = ebr_apply(params, m0, feats)
        always = ebr_apply({**params, "band": np.inf}, m0, feats)[0]
        c0, c1 = cost(cheap, split)[idx], cost(rich, split)[idx]
        rate = float(escalated.mean())
        rng_seed = SEED + (0 if bench == "repope" else 1)

        def vs_random(i, ebr=ebr, m0=m0, feats=feats, labels=labels):
            rand = random_escalation_auroc(params, m0[i], feats[i], labels[i], rate, RANDOM_DRAWS, rng_seed)
            return auroc(ebr[i], labels[i]) - float(rand.mean())
        entry = {"n": int(len(idx)), "escalation_rate": 100 * rate,
                 "relative_cost": float((c0 + escalated * c1).mean() / c0.mean()),
                 "rich_relative_cost": float((c0 + c1).mean() / c0.mean()),
                 "auroc_cheap": 100 * auroc(m0, labels), "auroc_ebr": 100 * auroc(ebr, labels),
                 "auroc_always_rich": 100 * auroc(always, labels),
                 "delta_vs_cheap": paired_auroc_delta(ebr, m0, labels, grp, N_BOOT),
                 "delta_always_rich_vs_cheap": paired_auroc_delta(always, m0, labels, grp, N_BOOT),
                 "delta_vs_random_escalation": scale(stat_ci(vs_random, grp))}
        # Diagnostic (descriptive, not part of the rule): where do the items the rich configuration flips lie
        # relative to the escalation band? Decisions at margin > 0, as in R3.
        rich_dec = decision_margin(model, rich, M[rich][split])[idx] > 0
        cheap_dec = m0 > 0
        in_band = np.abs(m0 - params["tau"]) <= params["band"]
        flips = {"repaired_misses": labels & ~cheap_dec & rich_dec, "new_false_positives": ~labels & ~cheap_dec & rich_dec,
                 "lost_hits": labels & cheap_dec & ~rich_dec, "fixed_false_positives": ~labels & cheap_dec & ~rich_dec}
        entry["flip_diagnostic"] = {
            "share_of_all_items_in_band": 100 * float(in_band.mean()),
            **{k: {"n": int(f.sum()), "share_in_band": 100 * float(in_band[f].mean()) if f.any() else None,
                   "median_distance_to_threshold": float(np.median(np.abs(m0[f] - params["tau"]))) if f.any() else None}
               for k, f in flips.items()}}
        gain_rich = entry["auroc_always_rich"] - entry["auroc_cheap"]
        entry["share_of_rich_gain_kept"] = (100 * (entry["auroc_ebr"] - entry["auroc_cheap"]) / gain_rich
                                            if abs(gain_rich) > 1e-9 else None)
        r5[bench] = entry
    need = {"repope": 0.5, "dashb": 1.0}
    meets = all(r5[b]["delta_vs_cheap"]["estimate"] >= need[b] and r5[b]["delta_vs_cheap"]["lo"] > 0 for b in need)
    beats_random = any(r5[b]["delta_vs_random_escalation"]["lo"] > 0 for b in need)
    r5["verdict"] = "WORKS" if (meets and beats_random) else "DOES NOT WORK"
    result["R5"] = r5

    out = Path(args.out) if args.out else ROOT / "outputs/omission" / model / "analysis.json"
    result["n_boot"] = N_BOOT
    write_json(out, result)
    print(json.dumps({"model": model, "R1": r1["verdict"], "R5": r5["verdict"],
                      "R3": {c: v["repairs_omissions"] for c, v in r3.items()},
                      "R2_holds": {c: v["tokens_law"]["holds"] for c, v in r2["per_config"].items()}}, indent=1))


if __name__ == "__main__":
    main()
