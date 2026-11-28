"""Two open items of the read-back study, from saved feature stores (CPU is enough).

    CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -u scripts/om_followups.py

B3  LLaVA on DASH-B: where does ERB-P's +6.96 AUROC come from? The AUROC change is split exactly into
    the contributions of negatives the output answered "yes" / "no" and positives answered "yes" / "no"
    (each item's change in the share of opposite-class items it is ranked correctly against).
B4  InternVL3 C3: does the correctness probe still beat a *calibrated* confidence? Platt scaling with a
    bias (fitted on dev) changes the ranking of max(p, 1 - p) relative to |margin|; so does adding the
    object prior. Both are compared with the same correctness probe the claims run selected.
Writes outputs/omission/followups.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np


def rank_contributions(before, after, y, groups) -> dict:
    """Exact split of AUROC(after) - AUROC(before) by item group (in AUROC points)."""
    from fcct.rb_metrics import auroc
    y = np.asarray(y, bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)

    def per_item(s):
        s = np.asarray(s, float)
        sp, sn = s[pos], s[neg]
        order = np.sort(sp)
        # for each negative: share of positives scored above it (+0.5 ties); for each positive: share of negatives below
        above = (len(order) - np.searchsorted(order, sn, side="right")) + 0.5 * (
            np.searchsorted(order, sn, side="right") - np.searchsorted(order, sn, side="left"))
        order_n = np.sort(sn)
        below = np.searchsorted(order_n, sp, side="left") + 0.5 * (
            np.searchsorted(order_n, sp, side="right") - np.searchsorted(order_n, sp, side="left"))
        return above / len(pos), below / len(neg)
    a0, b0 = per_item(before)
    a1, b1 = per_item(after)
    total = 100 * (auroc(after, y) - auroc(before, y))
    # AUROC = mean over negatives of 'above' = mean over positives of 'below'; split the change half/half.
    said_yes = np.asarray(before) > 0
    parts = {
        "negatives_output_yes": 50 * float(((a1 - a0) * said_yes[neg]).sum() / len(neg)),
        "negatives_output_no": 50 * float(((a1 - a0) * ~said_yes[neg]).sum() / len(neg)),
        "positives_output_yes": 50 * float(((b1 - b0) * said_yes[pos]).sum() / len(pos)),
        "positives_output_no": 50 * float(((b1 - b0) * ~said_yes[pos]).sum() / len(pos)),
    }
    if abs(sum(parts.values()) - total) > 1e-6:
        raise ValueError(f"Contributions {sum(parts.values())} do not add up to {total}")
    counts = {"negatives_output_yes": int(said_yes[neg].sum()), "negatives_output_no": int((~said_yes[neg]).sum()),
              "positives_output_yes": int(said_yes[pos].sum()), "positives_output_no": int((~said_yes[pos]).sum())}
    return {"delta_auroc": total, "contributions": parts, "counts": counts}


def b3_llava_dashb(root, data, config):
    from fcct import rb_metrics as M
    from fcct.rb_analysis import load_split
    from fcct.rb_methods import ERBScorer
    head = dict(np.load(root / "head.npz"))
    head["eps"] = float(head["eps"])
    S = load_split(root, "dashb", data["dashb"], head)
    scorer = ERBScorer.load(root / "erb_params.npz")
    hidden = np.swapaxes(np.asarray(S["layers"]), 0, 1)
    margin, y = S["margin"], S["y"]
    erb = np.array([scorer.score(hidden[i], margin[i]) for i in range(len(y))])
    out = {"output_auroc": 100 * M.auroc(margin, y), "erb_auroc": 100 * M.auroc(erb, y),
           "output_yes_ratio": 100 * float((margin > 0).mean()),
           "output_yes_rate_on_negatives": 100 * float((margin[~y] > 0).mean()),
           "output_yes_rate_on_positives": 100 * float((margin[y] > 0).mean())}
    out.update(rank_contributions(margin, erb, y, S["groups"]))
    # Hallucination repair at the output's own yes-ratio: absent objects answered yes, before vs after.
    t = M.threshold_for_yes_ratio(erb, float((margin > 0).mean()))
    out["at_output_yes_ratio"] = {"false_yes_output": int(((margin > 0) & ~y).sum()), "false_yes_erb": int(((erb > t) & ~y).sum()),
                                  "missed_output": int(((margin <= 0) & y).sum()), "missed_erb": int(((erb <= t) & y).sum())}
    return out


def b4_internvl_c3(root, data, repope, config):
    from fcct import rb_metrics as M
    from fcct.rb_analysis import load_split
    from fcct.rb_claims import _delta, _object_prior, _probe_layers
    claims = json.loads((root / "claims.json").read_text(encoding="utf-8"))
    head = dict(np.load(root / "head.npz"))
    head["eps"] = float(head["eps"])
    S = {k: load_split(root, k, data[k], head) for k in ("probe_train", "dev", "test", "dashb")}
    S["_head"] = head
    tr, dv = S["probe_train"], S["dev"]
    corr_dev, corr = _probe_layers(S, (tr["margin"] > 0) == tr["y"], (dv["margin"] > 0) == dv["y"], config["l2_grid"],
                                   ("test", "dashb"), print)
    layer = int(np.argmax(corr_dev))
    if layer != claims["selection"]["correctness_probe_layer"]:
        raise ValueError(f"Correctness layer {layer} differs from the claims run")
    prior_stack = _object_prior(data, S)
    # Calibration maps fitted on dev (labels = COCO): p(yes) from the margin, and from margin + object prior.
    platt = M.platt_fit(dv["margin"], dv["y"])
    platt_prior = M.platt_fit(prior_stack("dev"), dv["y"])
    test = S["test"]
    adv = np.flatnonzero(test["splits"] == "adversarial")
    kept = np.array([data["test"][i]["sample_id"] in repope for i in adv])
    benches = {"pope": (adv[kept], np.array([repope[data["test"][i]["sample_id"]] == "yes" for i in adv[kept]]), "test"),
               "dashb": (np.arange(len(data["dashb"])), S["dashb"]["y"], "dashb")}
    out = {"layer": layer, "platt": list(platt), "platt_with_prior": list(platt_prior)}
    for bench, (rows, y, split) in benches.items():
        margin, groups = S[split]["margin"][rows], S[split]["groups"][rows]
        correct = (margin > 0) == y
        probe = corr[layer][split][rows]
        p = M.platt_apply(margin, platt)
        p_prior = M.platt_apply(prior_stack(split)[rows], platt_prior)
        comparators = {"abs_margin": np.abs(margin), "calibrated": np.maximum(p, 1 - p),
                       "calibrated_with_prior": np.maximum(p_prior, 1 - p_prior)}
        entry = {"probe_auroc": 100 * M.auroc(probe, correct)}
        for name, conf in comparators.items():
            entry[name] = {"auroc": 100 * M.auroc(conf, correct), "probe_minus": _delta(probe, conf, correct, groups, config)}
        reported = claims[bench]["C3"]["probe_auroc"]
        if abs(entry["probe_auroc"] - reported) > 1e-6:
            raise ValueError(f"{bench}: recomputed probe AUROC {entry['probe_auroc']} != claims {reported}")
        entry["survives_calibration"] = all(entry[k]["probe_minus"]["estimate"] >= 2.0 and entry[k]["probe_minus"]["lo"] > 0
                                            for k in comparators)
        out[bench] = entry
    return out


def main():
    from fcct.io import read_jsonl, write_json
    config = json.loads((ROOT / "configs/readback.json").read_text(encoding="utf-8"))
    files = {"probe_train": "probe_train.jsonl", "dev": "val.jsonl", "test": "pope.jsonl", "dashb": "dashb.jsonl"}
    data = {k: read_jsonl(ROOT / "data/fcct" / v) for k, v in files.items()}
    repope = json.loads((ROOT / "data/fcct/repope_labels.json").read_text(encoding="utf-8"))
    result = {"B3_llava_dashb": b3_llava_dashb(ROOT / "outputs/readback/llava", data, config)}
    print(json.dumps(result["B3_llava_dashb"], indent=1), flush=True)
    result["B4_internvl_c3"] = b4_internvl_c3(ROOT / "outputs/readback/internvl", data, repope, config)
    print(json.dumps({b: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "probe_minus"})
                          for k, v in result["B4_internvl_c3"][b].items()} for b in ("pope", "dashb")}, indent=1), flush=True)
    write_json(ROOT / "outputs/omission/followups.json", result)


if __name__ == "__main__":
    main()
