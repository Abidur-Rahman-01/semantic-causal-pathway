"""Latent-knowledge claims (C1-C3) and their pre-registered decisions; image-swap control (K5).

Spec: docs/superpowers/specs/2026-11-25-latent-knowledge-audit-design.md
"""
from __future__ import annotations

import random

import numpy as np


def swap_rows(rows, seed: int) -> list[dict]:
    """Same questions and labels, each asked about a different image (a derangement of images).

    Images are shuffled with ``seed`` and every image is mapped to the next one in that order,
    so no row keeps its own image and the mapping is deterministic.
    """
    images = {}
    for row in rows:
        images.setdefault(row["image_id"], (row["image"], row["image_sha256"]))
    order = sorted(images, key=str)
    random.Random(seed).shuffle(order)
    if len(order) < 2:
        raise ValueError("An image swap needs at least two images")
    target = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
    out = []
    for row in rows:
        new_id = target[row["image_id"]]
        out.append({**row, "sample_id": row["sample_id"] + "-swap", "image_id": new_id,
                    "image": images[new_id][0], "image_sha256": images[new_id][1]})
    return out


def correctness_targets(margin, labels) -> tuple[np.ndarray, np.ndarray]:
    """(kept, correct): the greedy answer (margin > 0) against ``labels`` ('yes'/'no'/None = removed)."""
    labels = np.asarray(labels, dtype=object)
    keep = np.array([label is not None for label in labels])
    says_yes = np.asarray(margin) > 0
    correct = np.zeros(len(labels), dtype=bool)
    correct[keep] = says_yes[keep] == (labels[keep] == "yes")
    return keep, correct


def decide_c1(gold_minus_wrong: float, label_minus_true: float | None) -> dict:
    """C1 (encoded answer): non-diagnostic if EAS(gold)-EAS(wrong) <= 10 on errors, or
    |EAS(POPE gold) on label errors - on true errors| <= 10 (POPE only)."""
    reasons = []
    if gold_minus_wrong <= 10:
        reasons.append(f"EAS(gold)-EAS(wrong) = {gold_minus_wrong:+.1f} <= 10")
    if label_minus_true is not None and abs(label_minus_true) <= 10:
        reasons.append(f"|label-error - true-error| = {abs(label_minus_true):.1f} <= 10")
    return {"verdict": "NON-DIAGNOSTIC" if reasons else "DIAGNOSTIC", "reasons": reasons}


def decide_c2(delta_vs_output: dict, swap_selectivity: float, delta_vs_output_plus_prior: dict) -> dict:
    """C2 (decodable beyond output): supported only if probe - output >= 2 with CI > 0, image-swap
    selectivity >= 10 and probe - (output + prior) >= 2."""
    checks = {"beats_output": delta_vs_output["estimate"] >= 2.0 and delta_vs_output["lo"] > 0,
              "image_selective": swap_selectivity >= 10.0,
              "beats_output_plus_prior": delta_vs_output_plus_prior["estimate"] >= 2.0}
    return {"verdict": "SUPPORTED" if all(checks.values()) else "NOT SUPPORTED", "checks": checks}


def decide_c3(delta_vs_confidence: dict, swap_selectivity: float) -> dict:
    """C3 (error predictability): supported only if probe - |margin| confidence >= 2 with CI > 0 and
    image-swap selectivity >= 10."""
    checks = {"beats_confidence": delta_vs_confidence["estimate"] >= 2.0 and delta_vs_confidence["lo"] > 0,
              "image_selective": swap_selectivity >= 10.0}
    return {"verdict": "SUPPORTED" if all(checks.values()) else "NOT SUPPORTED", "checks": checks}


# ----------------------------------------------------------------------------- driver

def _probe_layers(S, target_train, target_dev, l2_grid, eval_splits, log):
    """Per layer: L2 chosen on dev AUROC; decisions on every eval split."""
    from . import rb_metrics as M
    from .rb_methods import Logistic
    n_layers = S["probe_train"]["layers"].shape[0]
    dev_auc, decisions = [], []
    for layer in range(n_layers):
        X = np.asarray(S["probe_train"]["layers"][layer], dtype=np.float32)
        Xd = np.asarray(S["dev"]["layers"][layer], dtype=np.float32)
        best = None
        for l2 in l2_grid:
            model = Logistic().fit(X, target_train, l2)
            auc = M.auroc(model.decision(Xd), target_dev)
            if best is None or auc > best[0] + 1e-12:
                best = (auc, model)
        dev_auc.append(best[0])
        decisions.append({k: best[1].decision(np.asarray(S[k]["layers"][layer], dtype=np.float32)) for k in eval_splits})
        log(f"layer {layer}: dev AUROC {100 * best[0]:.2f}")
    return dev_auc, decisions


def _object_prior(data, S):
    """Object-identity prior and output + prior stacker, trained on probe-train only (unseen objects -> zeros)."""
    from .rb_data import question_object
    from .rb_methods import Logistic, oof_decisions
    vocab = sorted({question_object(r) for r in data["probe_train"]})
    column = {n: i for i, n in enumerate(vocab)}

    def onehot(rows):
        X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
        for i, r in enumerate(rows):
            j = column.get(question_object(r))
            if j is not None:
                X[i, j] = 1.0
        return X

    y = S["probe_train"]["y"]
    X = onehot(data["probe_train"])
    prior = Logistic().fit(X, y, 1e-2)
    oof = oof_decisions(X, y, S["probe_train"]["groups"], 1e-2)
    stacker = Logistic().fit(np.column_stack([S["probe_train"]["margin"], oof]), y, 1e-4)
    return lambda split: stacker.decision(np.column_stack([S[split]["margin"], prior.decision(onehot(data[split]))]))


def _pct(stats: dict) -> dict:
    return {k: (100 * v if k != "n" else v) for k, v in stats.items()}


def _delta(a, b, y, groups, config):
    from . import rb_metrics as M
    return _pct(M.cluster_bootstrap(lambda idx: M.auroc(a[idx], y[idx]) - M.auroc(b[idx], y[idx]), groups,
                                    config["bootstrap"], config["seed"]))


def _eas(S, split, idx, window, unembed, answer_sets, device):
    from .rb_eas import eas_hits, lens_argmax
    head = S["_head"]
    H = np.swapaxes(np.asarray(S[split]["layers"][list(range(window[0], window[1] + 1))][:, idx]), 0, 1)
    argmax = lens_argmax(H, head["norm_weight"], float(head["eps"]), unembed, device=device)
    return eas_hits(argmax, [answer_sets["yes"]] * len(idx)), eas_hits(argmax, [answer_sets["no"]] * len(idx))


def _c1(S, data, real, idx, labels_pub, status, window, unembed, answer_sets, device, config):
    from . import rb_metrics as M
    yes_hit, no_hit = _eas(S, real, idx, window, unembed, answer_sets, device)
    err = (S[real]["margin"][idx] > 0) != labels_pub
    gold, wrong = np.where(labels_pub, yes_hit, no_hit), np.where(labels_pub, no_hit, yes_hit)
    c1 = {"window": list(window), "errors": int(err.sum()), "eas_gold_on_errors": 100 * float(gold[err].mean()),
          "eas_wrong_on_errors": 100 * float(wrong[err].mean()),
          "eas_both_on_errors": 100 * float((yes_hit & no_hit)[err].mean()),
          "eas_wrong_on_correct": 100 * float(wrong[~err].mean())}
    c1["gold_minus_wrong"] = c1["eas_gold_on_errors"] - c1["eas_wrong_on_errors"]
    e = np.flatnonzero(err)
    c1["gold_minus_wrong_ci"] = _pct(M.cluster_bootstrap(lambda s: gold[e][s].mean() - wrong[e][s].mean(),
                                                         S[real]["groups"][idx][e], config["bootstrap"], config["seed"]))
    label_minus_true = None
    if status is not None:
        t_mask, l_mask = err & (status == "true"), err & (status == "label_error")
        c1["n_true_errors"], c1["n_label_errors"] = int(t_mask.sum()), int(l_mask.sum())
        c1["eas_gold_true_errors"] = 100 * float(gold[t_mask].mean()) if t_mask.any() else None
        c1["eas_gold_label_errors"] = 100 * float(gold[l_mask].mean()) if l_mask.any() else None
        if t_mask.any() and l_mask.any():
            label_minus_true = c1["eas_gold_label_errors"] - c1["eas_gold_true_errors"]
    c1["label_minus_true"] = label_minus_true
    c1["decision"] = decide_c1(c1["gold_minus_wrong"], label_minus_true)
    return c1


def run_claims(root, data: dict, repope: dict, config: dict, unembed, answer_sets: dict, window, prior: str,
               log=print) -> dict:
    """C1-C3 with controls K1-K6 on POPE adversarial (RePOPE labels) and DASH-B. See the spec."""
    from pathlib import Path

    import torch

    from . import rb_metrics as M
    from .rb_analysis import load_split
    root = Path(root)
    head = dict(np.load(root / "head.npz"))
    head["eps"] = float(head["eps"])
    S = {k: load_split(root, k, data[k], head) for k in ("probe_train", "dev", "test", "dashb", "test_swap", "dashb_swap")}
    S["_head"] = head
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evals = ("test", "dashb", "test_swap", "dashb_swap")

    tr, dv = S["probe_train"], S["dev"]
    log("presence probes")
    pres_dev, pres = _probe_layers(S, tr["y"], dv["y"], config["l2_grid"], evals, log)
    log("correctness probes")
    corr_dev, corr = _probe_layers(S, (tr["margin"] > 0) == tr["y"], (dv["margin"] > 0) == dv["y"],
                                   config["l2_grid"], evals, log)
    best_pres, best_corr = int(np.argmax(pres_dev)), int(np.argmax(corr_dev))
    prior_stack = _object_prior(data, S)

    test = S["test"]
    adv = np.flatnonzero(test["splits"] == "adversarial")
    if [data["test"][i]["sample_id"] + "-swap" for i in adv] != [r["sample_id"] for r in data["test_swap"]]:
        raise ValueError("test_swap is not aligned with the adversarial POPE rows")
    kept = np.array([data["test"][i]["sample_id"] in repope for i in adv])
    n_dashb = len(data["dashb"])
    benches = {
        "pope": {"real": "test", "swap": "test_swap", "rows": adv[kept], "swap_rows": np.flatnonzero(kept),
                 "y": np.array([repope[data["test"][i]["sample_id"]] == "yes" for i in adv[kept]])},
        "dashb": {"real": "dashb", "swap": "dashb_swap", "rows": np.arange(n_dashb), "swap_rows": np.arange(n_dashb),
                  "y": S["dashb"]["y"]}}
    plus_prior = {"test": prior_stack("test"), "dashb": prior_stack("dashb")}
    results = {"selection": {"presence_probe_layer": best_pres, "correctness_probe_layer": best_corr,
                             "presence_dev_auroc": [100 * a for a in pres_dev],
                             "correctness_dev_auroc": [100 * a for a in corr_dev], "c1_window": list(window),
                             "prior_answer": prior}}
    for bench, E in benches.items():
        real, swap, rows, srows, y = E["real"], E["swap"], E["rows"], E["swap_rows"], E["y"]
        groups = S[real]["groups"][rows]
        margin = S[real]["margin"][rows]
        probe, probe_swap = pres[best_pres][real][rows], pres[best_pres][swap][srows]
        c2 = {"layer": best_pres, "n": int(len(rows)), "output_auroc": 100 * M.auroc(margin, y),
              "probe_auroc": 100 * M.auroc(probe, y),
              "output_plus_prior_auroc": 100 * M.auroc(plus_prior[real][rows], y),
              "probe_auroc_swapped_image": 100 * M.auroc(probe_swap, y),
              "output_auroc_swapped_image": 100 * M.auroc(S[swap]["margin"][srows], y),
              "probe_auroc_by_layer": [100 * M.auroc(d[real][rows], y) for d in pres]}
        c2["swap_selectivity"] = c2["probe_auroc"] - c2["probe_auroc_swapped_image"]
        c2["delta_vs_output"] = _delta(probe, margin, y, groups, config)
        c2["delta_vs_output_plus_prior"] = _delta(probe, plus_prior[real][rows], y, groups, config)
        c2["decision"] = decide_c2(c2["delta_vs_output"], c2["swap_selectivity"], c2["delta_vs_output_plus_prior"])

        correct = (margin > 0) == y
        cprobe, cprobe_swap = corr[best_corr][real][rows], corr[best_corr][swap][srows]
        confidence = np.abs(margin)
        c3 = {"layer": best_corr, "n": int(len(rows)), "error_rate": 100 * float(1 - correct.mean()),
              "confidence_auroc": 100 * M.auroc(confidence, correct), "probe_auroc": 100 * M.auroc(cprobe, correct),
              "probe_auroc_swapped_image": 100 * M.auroc(cprobe_swap, correct)}
        c3["swap_selectivity"] = c3["probe_auroc"] - c3["probe_auroc_swapped_image"]
        c3["delta_vs_confidence"] = _delta(cprobe, confidence, correct, groups, config)
        c3["decision"] = decide_c3(c3["delta_vs_confidence"], c3["swap_selectivity"])

        if bench == "pope":
            status = np.array([("removed" if data["test"][i]["sample_id"] not in repope else
                                "true" if (repope[data["test"][i]["sample_id"]] == "yes") == test["y"][i]
                                else "label_error") for i in adv])
            c1 = _c1(S, data, "test", adv, test["y"][adv], status, window, unembed, answer_sets, device, config)
        else:
            c1 = _c1(S, data, "dashb", np.arange(n_dashb), S["dashb"]["y"], None, window, unembed, answer_sets,
                     device, config)
        results[bench] = {"C1": c1, "C2": c2, "C3": c3}
        params = root / "erb_params.npz"
        if params.exists():
            results[bench]["readback"] = _readback(S, real, rows, y, groups, margin, params, config)
    return results


def decide_readback(delta: dict) -> dict:
    """Read-back works if ERB-P raises the answer's own AUROC by >= 2 points with CI > 0 (phase-1 rule)."""
    works = delta["estimate"] >= 2.0 and delta["lo"] > 0
    return {"verdict": "WORKS" if works else "DOES NOT WORK"}


def _readback(S, real, rows, y, groups, margin, params_path, config) -> dict:
    """ERB-P fitted on COCO probe-train/dev (phase 1), applied unchanged to this benchmark."""
    from . import rb_metrics as M
    from .rb_methods import ERBScorer
    scorer = ERBScorer.load(params_path)
    layers = S[real]["layers"]  # [L+1, n, D]
    hidden = np.swapaxes(np.asarray(layers[:, rows]), 0, 1)
    erb = np.array([scorer.score(hidden[i], margin[i]) for i in range(len(rows))])
    yes_ratio = float(np.mean(margin > 0))
    out = {"n": int(len(rows)), "output_auroc": 100 * M.auroc(margin, y), "erb_auroc": 100 * M.auroc(erb, y),
           "delta": _delta(erb, margin, y, groups, config), "window": scorer.window,
           "accuracy_output_native": 100 * float(np.mean((margin > 0) == y)), "output_yes_ratio": 100 * yes_ratio,
           "accuracy_erb_dev_tau": 100 * float(np.mean((erb > scorer.tau) == y)),
           "erb_yes_ratio_dev_tau": 100 * float(np.mean(erb > scorer.tau)),
           "accuracy_erb_at_output_yes_ratio": 100 * float(np.mean((erb > M.threshold_for_yes_ratio(erb, yes_ratio)) == y))}
    out["decision"] = decide_readback(out["delta"])
    return out
