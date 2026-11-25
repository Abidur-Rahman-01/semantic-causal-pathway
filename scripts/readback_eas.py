"""Is 'encoded but disconnected' (arXiv 2610.00024) a property of the model or of the measurement?

    .venv/Scripts/python.exe -u scripts/readback_eas.py

Reuses the saved last-token residual streams (outputs/readback/<model>/features/test/layers.npy)
and the checkpoints' full unembedding; no model forward pass. POPE adversarial split, the
model's own first-token decision (margin > 0, i.e. greedy), POPE and RePOPE labels.

Pre-registered decision rule (fixed before the run):
  EAS is NON-DIAGNOSTIC if, on the paper's window,
    (a) among errors, EAS(model's own wrong answer) >= EAS(gold) - 10 points, or
    (b) among errors that RePOPE shows are POPE label errors, EAS(POPE gold) is within 10 points
        of its rate among RePOPE-confirmed true errors.
  Otherwise EAS is DIAGNOSTIC.
Windows: LLaVA-1.5-7B uses the paper's L12-L24. The paper's Qwen is Qwen2.5-VL-7B (28 layers,
window L10-L21); ours is the 3B (36 layers), so the window is mapped by relative depth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fcct.io import read_jsonl, read_results, write_json
from fcct.rb_eas import answer_token_sets, classify, eas_hits, lens_argmax, load_unembedding

MODELS = {
    "llava": {"snapshot": ".venv/hf_home/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
              "paper_window": (12, 24), "paper_layers": 32, "prior": "yes", "paper_eas": 74.5},
    "qwen": {"snapshot": ".venv/hf_home/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3",
             "paper_window": (10, 21), "paper_layers": 28, "prior": "no", "paper_eas": 91.0},
}


def rate(mask) -> float | None:
    return None if mask.size == 0 else 100 * float(mask.mean())


def run(model: str, cfg: dict) -> dict:
    from transformers import AutoTokenizer
    snapshot = ROOT / cfg["snapshot"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    sets = answer_token_sets(tokenizer)
    W = load_unembedding(snapshot)
    head = np.load(ROOT / "outputs/readback" / model / "head.npz")
    layers = np.load(ROOT / "outputs/readback" / model / "features/test/layers.npy", mmap_mode="r")  # [L+1, n, D]
    n_decoder = layers.shape[0] - 1
    lo, hi = cfg["paper_window"]
    if n_decoder != cfg["paper_layers"]:
        lo, hi = round(lo * n_decoder / cfg["paper_layers"]), round(hi * n_decoder / cfg["paper_layers"])
    window = list(range(lo, hi + 1))

    rows = read_jsonl(ROOT / "data/fcct/pope.jsonl")
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    margins = np.load(ROOT / "outputs/readback" / model / "test_scores.npz")["output"]
    top = {r["sample_id"]: r["top_token"] for r in read_results(ROOT / "outputs/rethink" / model / "scores/regular.jsonl")}

    # Integrity: lens at the final layer reproduces the model's own top-1 token.
    final = lens_argmax(np.swapaxes(layers[-1:], 0, 1), head["norm_weight"], float(head["eps"]), W)[:, 0]
    agreement = float(np.mean([final[i] == top[r["sample_id"]] for i, r in enumerate(rows)]))
    if agreement < 0.99:
        raise ValueError(f"Final-layer lens argmax agrees with the model's top token on only {agreement:.4f}")

    adv = np.array([r["split"] == "adversarial" for r in rows])
    idx = np.flatnonzero(adv)
    H = np.swapaxes(layers[window][:, idx], 0, 1)  # [n_adv, k, D]
    argmax = lens_argmax(H, head["norm_weight"], float(head["eps"]), W)
    yes_hit = eas_hits(argmax, [sets["yes"]] * len(idx))
    no_hit = eas_hits(argmax, [sets["no"]] * len(idx))

    pope_yes = np.array([rows[i]["label"] == "yes" for i in idx])
    pred_yes = margins[idx] > 0
    error = pred_yes != pope_yes
    gold_hit = np.where(pope_yes, yes_hit, no_hit)
    wrong_hit = np.where(pope_yes, no_hit, yes_hit)  # EAS for the answer the model actually gave on errors
    status = np.array([("removed" if rows[i]["sample_id"] not in repope else
                        "true_error" if (repope[rows[i]["sample_id"]] == "yes") == pope_yes[j] else "label_error")
                       for j, i in enumerate(idx)])

    first200 = np.flatnonzero(error)[:200]
    result = {
        "model": model, "window": [lo, hi], "n_decoder_layers": n_decoder, "answer_token_sets": {k: sorted(v) for k, v in sets.items()},
        "final_layer_lens_agrees_with_model_top_token": agreement,
        "adversarial_items": int(len(idx)), "errors_pope_labels": int(error.sum()),
        "reproduction": {"paper_reported_eas_on_errors": cfg["paper_eas"],
                         "eas_gold_on_errors": rate(gold_hit[error]),
                         "eas_gold_on_first_200_errors": rate(gold_hit[first200])},
        "null_wrong_answer": {"eas_wrong_on_errors": rate(wrong_hit[error]),
                              "eas_both_answers_on_errors": rate((yes_hit & no_hit)[error]),
                              "eas_gold_on_correct": rate(gold_hit[~error]),
                              "eas_wrong_on_correct": rate(wrong_hit[~error])},
        "label_audit": {s: {"n": int((error & (status == s)).sum()), "eas_pope_gold": rate(gold_hit[error & (status == s)])}
                        for s in ("true_error", "label_error", "removed")},
    }
    pope_cats = classify(pred_yes[error], gold_hit[error], cfg["prior"])
    result["categories_pope_labels"] = {c: int((pope_cats == c).sum()) for c in ("PO", "EBD", "PF")}
    kept = status != "removed"
    re_yes = np.where(status == "label_error", ~pope_yes, pope_yes)
    re_error = kept & (pred_yes != re_yes)
    re_gold_hit = np.where(re_yes, yes_hit, no_hit)
    re_cats = classify(pred_yes[re_error], re_gold_hit[re_error], cfg["prior"])
    result["categories_repope_labels"] = {c: int((re_cats == c).sum()) for c in ("PO", "EBD", "PF")}
    result["eas_gold_on_errors_repope_labels"] = rate(re_gold_hit[re_error])

    # Window sensitivity.
    sens = {}
    for name, (a, b) in {"paper": (lo, hi), "shift-1": (lo - 1, hi - 1), "shift+1": (lo + 1, hi + 1),
                         "single_mid": ((lo + hi) // 2, (lo + hi) // 2)}.items():
        cols = [w - lo for w in range(a, b + 1) if lo <= w <= hi]
        if not cols:
            Hs = np.swapaxes(layers[list(range(a, b + 1))][:, idx], 0, 1)
            am = lens_argmax(Hs, head["norm_weight"], float(head["eps"]), W)
        elif len(cols) == b - a + 1:
            am = argmax[:, cols]
        else:
            Hs = np.swapaxes(layers[list(range(a, b + 1))][:, idx], 0, 1)
            am = lens_argmax(Hs, head["norm_weight"], float(head["eps"]), W)
        y_h, n_h = eas_hits(am, [sets["yes"]] * len(idx)), eas_hits(am, [sets["no"]] * len(idx))
        g, w_ = np.where(pope_yes, y_h, n_h), np.where(pope_yes, n_h, y_h)
        sens[name] = {"window": [a, b], "eas_gold_on_errors": rate(g[error]), "eas_wrong_on_errors": rate(w_[error])}
    result["window_sensitivity"] = sens

    # Image-clustered bootstrap CIs for the two decision quantities.
    from fcct import rb_metrics as M
    groups = np.array([rows[i]["image_id"] for i in idx])
    e = np.flatnonzero(error)

    def gap_a(sel):
        return 100 * (gold_hit[e][sel].mean() - wrong_hit[e][sel].mean())

    result["ci_gold_minus_wrong_on_errors"] = M.cluster_bootstrap(gap_a, groups[e], 2000, 17)
    te, le = error & (status == "true_error"), error & (status == "label_error")
    both = np.flatnonzero(te | le)

    def gap_b(sel):
        sub = both[sel]
        t, l = sub[te[sub]], sub[le[sub]]
        if len(t) == 0 or len(l) == 0:
            raise ValueError("empty group")
        return 100 * (gold_hit[l].mean() - gold_hit[t].mean())

    result["ci_label_minus_true_error_eas"] = M.cluster_bootstrap(gap_b, groups[both], 2000, 17)
    np.savez(ROOT / "outputs/readback" / model / "eas_items.npz", sample_ids=np.array([rows[i]["sample_id"] for i in idx]),
             argmax=argmax, window=np.array(window), yes_hit=yes_hit, no_hit=no_hit, pred_yes=pred_yes,
             pope_yes=pope_yes, status=status)

    # Pre-registered decision.
    a_gap = result["reproduction"]["eas_gold_on_errors"] - result["null_wrong_answer"]["eas_wrong_on_errors"]
    la = result["label_audit"]
    b_gap = (abs(la["true_error"]["eas_pope_gold"] - la["label_error"]["eas_pope_gold"])
             if la["true_error"]["n"] and la["label_error"]["n"] else None)
    nondiag = a_gap <= 10 or (b_gap is not None and b_gap <= 10)
    result["decision"] = {"rule": "non-diagnostic if EAS(gold)-EAS(wrong) <= 10 on errors, or |EAS(POPE gold) on true "
                                  "errors - on label errors| <= 10",
                          "gold_minus_wrong": a_gap, "true_vs_label_error_gap": b_gap,
                          "verdict": "NON-DIAGNOSTIC" if nondiag else "DIAGNOSTIC"}
    return result


def main():
    out = {m: run(m, cfg) for m, cfg in MODELS.items()}
    write_json(ROOT / "outputs/readback/eas_reproduction.json", out)
    for m, r in out.items():
        print(json.dumps({k: v for k, v in r.items() if k != "answer_token_sets"}, indent=1))


if __name__ == "__main__":
    main()
