"""Evidence Read-Back analysis: per-layer evidence, dev-only selection, one test evaluation.

Layer index l in [0, L] is the residual stream after l decoder layers (0 = embeddings).
All selections (probe L2 per layer, best layers, ERB windows, beta, thresholds, Platt
calibration) use the dev split only; the test split is scored once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import rb_metrics as M
from .rb_data import question_object
from .rb_features import ShardStore, lens_margins
from .rb_methods import Logistic, erb_ll, oof_decisions, stack_features

TEST_SPLITS = ("random", "popular", "adversarial", "all")


# ----------------------------------------------------------------------------- loading

def layer_major(store: ShardStore, path: Path) -> np.ndarray:
    """[L+1, n, D] float16 copy of a store (one sequential pass), reused across runs."""
    first = next(store.iter_hidden())
    shape = (first.shape[1], len(store.ids), first.shape[2])
    done = path.with_name(path.name + ".done")
    if done.exists():
        array = np.load(path, mmap_mode="r")
        if array.shape == shape:
            return array
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    for i, block in enumerate(store.iter_hidden()):
        array[:, store.rows_of(i)] = np.swapaxes(np.asarray(block), 0, 1)
    array.flush()
    done.write_text("ok")
    return np.load(path, mmap_mode="r")


def load_split(root: Path, split: str, rows, head: dict) -> dict:
    store = ShardStore(root / "features" / split, rows, model=json.loads(
        (root / "features" / split / "meta.json").read_text())["model"], shard=json.loads(
        (root / "features" / split / "meta.json").read_text())["shard"])
    layers = layer_major(store, root / "features" / split / "layers.npy")
    lens_path = root / "features" / split / "lens.npy"
    if lens_path.exists():
        lens = np.load(lens_path)
    else:
        lens = np.concatenate([lens_margins(block, head) for block in store.iter_hidden()])
        np.save(lens_path, lens)
    margin = store.load_margins()
    lens = lens.copy()
    lens[:, -1] = margin  # the exact output margin replaces its fp16 lens reconstruction
    return {"ids": store.ids, "layers": layers, "lens": lens, "margin": margin,
            "y": np.array([r["label"] == "yes" for r in rows]), "groups": np.array([r["image_id"] for r in rows]),
            "splits": np.array([r["split"] for r in rows])}


# ------------------------------------------------------------------------- selection

def windows(n_decoder_layers: int, widths) -> list[list[int]]:
    """Contiguous layer windows inside [0, L-1] (the final layer is the output itself)."""
    out = []
    for width in widths:
        for start in range(0, n_decoder_layers - width + 1):
            out.append(list(range(start, start + width)))
    return out


def fit_probes(train, dev, test, l2_grid, folds, seed, log=print) -> dict:
    """Per layer: L2 chosen by dev AUROC; dev/test decisions from the full-train probe;
    out-of-fold train decisions (for stacking) with the chosen L2."""
    n_layers = train["layers"].shape[0]
    result = {}
    for layer in range(n_layers):
        X_train = np.asarray(train["layers"][layer], dtype=np.float32)
        X_dev = np.asarray(dev["layers"][layer], dtype=np.float32)
        best = None
        for l2 in l2_grid:
            model = Logistic().fit(X_train, train["y"], l2)
            auc = M.auroc(model.decision(X_dev), dev["y"])
            if best is None or auc > best[0] + 1e-12:
                best = (auc, l2, model)
        auc, l2, model = best
        result[layer] = {"l2": l2, "dev_auroc": auc, "dev": model.decision(X_dev),
                         "test": model.decision(np.asarray(test["layers"][layer], dtype=np.float32)),
                         "oof": oof_decisions(X_train, train["y"], train["groups"], l2, folds, seed),
                         "params": {"w": model.w.cpu().numpy(), "b": float(model.b.cpu()),
                                    "mean": model.mean.cpu().numpy(), "std": model.std.cpu().numpy()}}
        log(f"probe layer {layer}: l2={l2:g} dev AUROC={100 * auc:.2f}")
    return result


def select_erb_ll(dev, window_list, betas) -> dict:
    best = None
    for window in window_list:
        for beta in betas:
            auc = M.auroc(erb_ll(dev["lens"], window, beta), dev["y"])
            if best is None or auc > best["dev_auroc"] + 1e-12:
                best = {"window": window, "beta": beta, "dev_auroc": auc}
    return best


def select_erb_p(train, dev, probes, window_list, seed) -> dict:
    best = None
    for window in window_list:
        features_train = stack_features(train["margin"], {l: probes[l]["oof"] for l in window}, window)
        stacker = Logistic().fit(features_train, train["y"], l2=1e-4)
        features_dev = stack_features(dev["margin"], {l: probes[l]["dev"] for l in window}, window)
        auc = M.auroc(stacker.decision(features_dev), dev["y"])
        if best is None or auc > best["dev_auroc"] + 1e-12:
            best = {"window": window, "dev_auroc": auc, "stacker": stacker}
    return best


def prior_controls(train, dev, test, data) -> tuple[dict, dict]:
    """Language-prior controls fitted on probe-train labels: object identity alone, and the
    output margin stacked with it. Returns (dev scores, test scores)."""
    names = sorted({question_object(r) for split in data.values() for r in split})
    column = {n: i for i, n in enumerate(names)}

    def onehot(rows):
        X = np.zeros((len(rows), len(names)), dtype=np.float32)
        X[np.arange(len(rows)), [column[question_object(r)] for r in rows]] = 1.0
        return X

    X = {k: onehot(data[k]) for k in ("probe_train", "dev", "test")}
    prior = Logistic().fit(X["probe_train"], train["y"], l2=1e-2)
    oof = oof_decisions(X["probe_train"], train["y"], train["groups"], 1e-2)
    stacker = Logistic().fit(np.column_stack([train["margin"], oof]), train["y"], l2=1e-4)
    dev_prior, test_prior = prior.decision(X["dev"]), prior.decision(X["test"])
    return ({"object_prior": dev_prior, "output_plus_prior": stacker.decision(np.column_stack([dev["margin"], dev_prior]))},
            {"object_prior": test_prior, "output_plus_prior": stacker.decision(np.column_stack([test["margin"], test_prior]))})


# ------------------------------------------------------------------------ evaluation

def evaluate(scores: dict, labels, groups, subsets: dict, calibration: dict, config: dict) -> dict:
    """Metrics of every method on every subset; paired bootstrap deltas versus 'output'."""
    out = {}
    for subset, mask in subsets.items():
        y, g = labels[mask], groups[mask]
        reference = scores["output"][mask]
        ref_tau = calibration["output"]["tau"]
        ref_yes = float(np.mean(reference > ref_tau))
        out[subset] = {}
        for name, values in scores.items():
            s, cal = values[mask], calibration[name]
            row = {"n": int(mask.sum()), "auroc": 100 * M.auroc(s, y), "oracle_accuracy": M.oracle_accuracy(s, y),
                   "at_dev_tau": M.binary_summary(s, y, cal["tau"]) if cal["tau"] is not None else None,
                   "native": M.binary_summary(s, y, 0.0),
                   "matched_yes_ratio_accuracy": M.binary_summary(s, y, M.threshold_for_yes_ratio(s, ref_yes))["accuracy"]}
            if cal["platt"] is not None:
                probs = M.platt_apply(s, cal["platt"])
                row["ece"], row["brier"] = 100 * M.ece(probs, y), M.brier(probs, y)
            if name != "output":
                row["delta_auroc_vs_output"] = scale(M.cluster_bootstrap(
                    lambda idx: M.auroc(s[idx], y[idx]) - M.auroc(reference[idx], y[idx]), g,
                    config["bootstrap"], config["seed"]), 100)
                # Methods without dev scores have no tuned threshold: compare native against native.
                tau, base_tau = (cal["tau"], ref_tau) if cal["tau"] is not None else (0.0, 0.0)
                correct, correct_ref = (s > tau) == y, (reference > base_tau) == y
                row["delta_accuracy_vs_output"] = scale(M.cluster_bootstrap(
                    lambda idx: correct[idx].mean() - correct_ref[idx].mean(), g, config["bootstrap"], config["seed"]), 100)
                row["mcnemar_vs_output"] = M.mcnemar(correct, correct_ref)
            out[subset][name] = row
    return out


def scale(stats: dict, factor: float) -> dict:
    return {k: (v * factor if k != "n" else v) for k, v in stats.items()}


def calibrate(dev_scores, y_dev) -> dict:
    if dev_scores is None:
        return {"tau": None, "platt": None}
    return {"tau": M.best_threshold(dev_scores, y_dev), "platt": M.platt_fit(dev_scores, y_dev)}


def area_bins(area, missed_output, missed_erb, keys, minimum: int = 50) -> list[dict] | None:
    """Miss rates by object-area quintile over unique positives (POPE repeats positives per split).
    Bins are half-open [lo, hi) except the last, so no item is counted twice."""
    first = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    idx = np.array(sorted(first.values()), dtype=int)
    area, missed_output, missed_erb = np.asarray(area)[idx], np.asarray(missed_output)[idx], np.asarray(missed_erb)[idx]
    if len(idx) < minimum:
        return None
    edges = np.quantile(area, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    bins = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (area >= lo) & ((area < hi) if k < 4 else (area <= hi))
        bins.append({"area_lo": float(lo), "area_hi": float(hi), "n": int(sel.sum()),
                     "output_fn_rate": 100 * float(np.mean(missed_output[sel])) if sel.any() else None,
                     "erb_fn_rate": 100 * float(np.mean(missed_erb[sel])) if sel.any() else None})
    return bins


def layerwise_present_share(probes: dict, dev_y, groups: dict) -> dict:
    """Per layer, the share (%) of each group's items that the layer's probe calls present at a
    threshold chosen on dev for that layer. A late override would show as a high mid-layer share
    for missed objects that falls at the last layers."""
    taus = {l: M.best_threshold(probes[l]["dev"], dev_y) for l in sorted(probes)}
    return {name: [100 * float(np.mean(probes[l]["test"][mask] > taus[l])) for l in sorted(probes)]
            for name, mask in groups.items() if mask.any()}


def optimal_yes_ratio(scores, labels) -> float:
    """Yes-ratio (%) at the accuracy-maximising threshold."""
    scores = np.asarray(scores, dtype=np.float64)
    return 100 * float(np.mean(scores > M.best_threshold(scores, labels)))


def error_analysis(test, scores, calibration, labels, areas: dict, mask, keys) -> dict:
    """Which output errors does ERB fix, at each method's dev threshold; FN by object size."""
    out_pred = scores["output"] > calibration["output"]["tau"]
    erb_pred = scores["erb_p"] > calibration["erb_p"]["tau"]
    y = labels
    fn = mask & y & ~out_pred
    fp = mask & ~y & out_pred
    result = {"output_fn": int(fn.sum()), "output_fp": int(fp.sum()),
              "erb_fixes_fn": int((fn & erb_pred).sum()), "erb_fixes_fp": int((fp & ~erb_pred).sum()),
              "erb_new_fn": int((mask & y & out_pred & ~erb_pred).sum()),
              "erb_new_fp": int((mask & ~y & ~out_pred & erb_pred).sum())}
    ids = np.array(test["ids"])
    area = np.array([areas.get(i, np.nan) for i in ids])
    positives = np.flatnonzero(mask & y & np.isfinite(area))
    bins = area_bins(area[positives], ~out_pred[positives], ~erb_pred[positives], [keys[i] for i in positives])
    if bins:
        result["fn_by_area_quintile"] = bins
    groups = {"tp": mask & y & out_pred, "fn": fn, "tn": mask & ~y & ~out_pred, "fp": fp}
    result["mean_lens_by_outcome"] = {k: test["lens"][v].mean(0).tolist() for k, v in groups.items() if v.any()}
    return result


def label_audit(rows, margins: dict, tau: float, repope: dict) -> dict:
    """Classify the model's POPE errors with RePOPE labels, counting each (image, object,
    label) question once (POPE repeats every positive in all three splits).

    misses: POPE 'yes' answered no -> true_miss (RePOPE yes) / label_error (RePOPE no) /
    removed_ambiguous (dropped by RePOPE). false_yes: the same for POPE 'no' answered yes.
    """
    from .rb_data import question_object
    order = {"random": 0, "popular": 1, "adversarial": 2}
    unique = {}
    for row in sorted(rows, key=lambda r: order.get(r["split"], 3)):
        unique.setdefault((row["image_id"], question_object(row), row["label"]), row)
    misses = {"total": 0, "true_miss": 0, "label_error": 0, "removed_ambiguous": 0}
    false_yes = {"total": 0, "true_false_yes": 0, "label_error": 0, "removed_ambiguous": 0}
    for row in unique.values():
        says_yes = margins[row["sample_id"]] > tau
        corrected = repope.get(row["sample_id"])
        if row["label"] == "yes" and not says_yes:
            bucket, true_key = misses, "true_miss"
        elif row["label"] == "no" and says_yes:
            bucket, true_key = false_yes, "true_false_yes"
        else:
            continue
        bucket["total"] += 1
        if corrected is None:
            bucket["removed_ambiguous"] += 1
        elif corrected == row["label"]:
            bucket[true_key] += 1
        else:
            bucket["label_error"] += 1
    return {"unique_questions": len(unique), "unique_positives": sum(k[2] == "yes" for k in unique),
            "misses": misses, "false_yes": false_yes}


def yes_shift_curve(scores, labelsets: dict, shifts) -> list[dict]:
    """Accuracy under each label set when the yes-ratio is raised from the native one
    (score > 0) by each value in ``shifts`` (fractions), on the same questions."""
    scores = np.asarray(scores, dtype=np.float64)
    native = float(np.mean(scores > 0))
    out = []
    for shift in shifts:
        tau = M.threshold_for_yes_ratio(scores, min(1.0, native + shift))
        out.append({"shift": 100 * shift, "yes_ratio": 100 * float(np.mean(scores > tau)),
                    "accuracy": {k: M.binary_summary(scores, y, tau)["accuracy"] for k, y in labelsets.items()}})
    return out


# ----------------------------------------------------------------------------- driver

def run_analysis(root: Path, data: dict, repope: dict, areas: dict, config: dict, external: dict,
                 log=print) -> dict:
    """``data``: split -> rows (probe_train, dev, test). ``external``: name -> {"test": scores,
    "dev": scores or None} for existing methods (IRI, VCD, ...), aligned to the rows."""
    root = Path(root)
    head = dict(np.load(root / "head.npz"))
    head["eps"] = float(head["eps"])
    train, dev, test = (load_split(root, s, data[s], head) for s in ("probe_train", "dev", "test"))
    n_layers = train["layers"].shape[0]  # L + 1
    window_list = windows(n_layers - 1, config["window_widths"])

    # Per-layer evidence.
    probes = fit_probes(train, dev, test, config["l2_grid"], config["folds"], config["seed"], log)
    lens_dev = [M.auroc(dev["lens"][:, l], dev["y"]) for l in range(n_layers)]
    lens_test = [M.auroc(test["lens"][:, l], test["y"]) for l in range(n_layers)]
    adversarial = (test["splits"] == "adversarial")
    layers = {"lens_dev_auroc": [100 * v for v in lens_dev], "lens_test_auroc": [100 * v for v in lens_test],
              "probe_dev_auroc": [100 * probes[l]["dev_auroc"] for l in range(n_layers)],
              "probe_test_auroc": [100 * M.auroc(probes[l]["test"], test["y"]) for l in range(n_layers)],
              "probe_test_auroc_adversarial": [100 * M.auroc(probes[l]["test"][adversarial], test["y"][adversarial])
                                               for l in range(n_layers)],
              "lens_test_auroc_adversarial": [100 * M.auroc(test["lens"][adversarial, l], test["y"][adversarial])
                                              for l in range(n_layers)],
              "probe_l2": [probes[l]["l2"] for l in range(n_layers)]}

    # Dev-only selection.
    lens_best = int(np.argmax(lens_dev[:-1]))
    probe_best = int(np.argmax([probes[l]["dev_auroc"] for l in range(n_layers)]))
    ll = select_erb_ll(dev, window_list, config["betas"])
    pp = select_erb_p(train, dev, probes, window_list, config["seed"])
    stacker = pp["stacker"]
    selection = {"lens_best_layer": lens_best, "probe_best_layer": probe_best,
                 "erb_ll": {k: v for k, v in ll.items()}, "erb_p": {"window": pp["window"], "dev_auroc": pp["dev_auroc"]}}

    def erb_p_scores(split, key):
        return stacker.decision(stack_features(split["margin"], {l: probes[l][key] for l in pp["window"]}, pp["window"]))

    dev_scores = {"output": dev["margin"], "lens_best": dev["lens"][:, lens_best], "probe_best": probes[probe_best]["dev"],
                  "erb_ll": erb_ll(dev["lens"], ll["window"], ll["beta"]), "erb_p": erb_p_scores(dev, "dev")}
    test_scores = {"output": test["margin"], "lens_best": test["lens"][:, lens_best], "probe_best": probes[probe_best]["test"],
                   "erb_ll": erb_ll(test["lens"], ll["window"], ll["beta"]), "erb_p": erb_p_scores(test, "test")}
    prior_dev, prior_test = prior_controls(train, dev, test, data)
    dev_scores.update(prior_dev)
    test_scores.update(prior_test)
    for name, ext in external.items():
        test_scores[name], dev_scores[name] = ext["test"], ext.get("dev")
    calibration = {name: calibrate(dev_scores.get(name), dev["y"]) for name in test_scores}
    selection["thresholds"] = {k: v["tau"] for k, v in calibration.items()}
    selection["platt"] = {k: v["platt"] for k, v in calibration.items()}

    # Persist everything needed to apply ERB live (generation check).
    np.savez(root / "erb_params.npz", window=np.array(pp["window"]), stacker_w=stacker.w.cpu().numpy(),
             stacker_b=float(stacker.b.cpu()), stacker_mean=stacker.mean.cpu().numpy(),
             stacker_std=stacker.std.cpu().numpy(), tau=calibration["erb_p"]["tau"],
             **{f"probe{l}_{k}": v for l in pp["window"] for k, v in probes[l]["params"].items()})
    np.savez(root / "test_scores.npz", ids=np.array(test["ids"]), **test_scores)

    # One evaluation on test (POPE labels) and on RePOPE labels.
    subsets = {s: (test["splits"] == s) if s != "all" else np.ones(len(test["ids"]), bool) for s in TEST_SPLITS}
    results_test = {"pope": evaluate(test_scores, test["y"], test["groups"], subsets, calibration, config)}
    keep = np.array([i in repope for i in test["ids"]])
    re_labels = np.array([repope.get(i) == "yes" for i in test["ids"]])
    re_subsets = {s: m & keep for s, m in subsets.items()}
    results_test["repope"] = evaluate(test_scores, re_labels, test["groups"], re_subsets, calibration, config)

    keys = [(r["image_id"], question_object(r), r["label"]) for r in data["test"]]
    errors = {"pope": error_analysis(test, test_scores, calibration, test["y"], areas, subsets["all"], keys),
              "repope": error_analysis(test, test_scores, calibration, re_labels, areas, re_subsets["all"], keys),
              "pope_adversarial": error_analysis(test, test_scores, calibration, test["y"], areas, subsets["adversarial"], keys)}

    # Per-item test of late override on RePOPE-confirmed outcomes of the greedy answer, unique questions.
    first = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    unique = np.zeros(len(keys), bool)
    unique[list(first.values())] = True
    says_yes = test["margin"] > 0
    outcome = {"true_miss": unique & keep & re_labels & ~says_yes, "tp": unique & keep & re_labels & says_yes,
               "tn": unique & keep & ~re_labels & ~says_yes, "true_false_yes": unique & keep & ~re_labels & says_yes}
    layers["present_share_repope"] = layerwise_present_share(probes, dev["y"], outcome)
    layers["present_share_counts"] = {k: int(v.sum()) for k, v in outcome.items()}

    threshold = config["go_min_delta_auroc"]
    checks = {}
    for labelset in ("pope", "repope"):
        adv = results_test[labelset]["adversarial"]
        checks[labelset] = {m: {"delta": adv[m]["delta_auroc_vs_output"]["estimate"],
                                "lo": adv[m]["delta_auroc_vs_output"]["lo"]} for m in ("erb_p", "erb_ll")}
    passed = [m for m in ("erb_p", "erb_ll")
              if all(checks[ls][m]["delta"] >= threshold and checks[ls][m]["lo"] > 0 for ls in checks)]
    go = {"rule": f"adversarial dAUROC >= {threshold} pts with 95% CI lower bound > 0 on POPE and RePOPE",
          "checks": checks, "passing_methods": passed, "decision": "GO" if passed else "NO-GO"}
    return {"selection": selection, "layers": layers, "test": results_test, "errors": errors, "go": go,
            "counts": {k: int(len(v["ids"])) for k, v in (("probe_train", train), ("dev", dev), ("test", test))},
            "repope_kept": int(keep.sum())}
