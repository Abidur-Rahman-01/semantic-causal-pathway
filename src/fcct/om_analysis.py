"""Statistics for the omission-flow study: logistic laws, matched-FPR recall, EBR, bootstrap helpers.

All bootstrap CIs resample images (clusters) with replacement via ``rb_metrics.cluster_bootstrap``.
"""
from __future__ import annotations

import math

import numpy as np

from .rb_metrics import auroc, cluster_bootstrap


# --- logistic regression (Newton) and likelihood-ratio tests ------------------------------------

def logistic_fit(X, y, l2: float = 0.0, iterations: int = 100) -> dict:
    """Maximum-likelihood logistic regression with design matrix X (include an intercept column).

    ``l2`` adds a tiny ridge on all coefficients (default none) for separable data.
    Returns coefficients, log-likelihood and the observed-information standard errors.
    """
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -40, 40)))
        grad = X.T @ (p - y) + l2 * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + (l2 + 1e-10) * np.eye(X.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    z = np.clip(X @ w, -40, 40)
    loglik = float(np.sum(y * z - np.logaddexp(0, z)))
    p = 1.0 / (1.0 + np.exp(-z))
    cov = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + 1e-10 * np.eye(X.shape[1]))
    return {"coef": w, "loglik": loglik, "se": np.sqrt(np.diag(cov))}


def logistic_predict(coef, X) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(X, dtype=np.float64) @ coef, -40, 40)))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (regularised upper incomplete gamma)."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:  # series for the lower gamma
        term = total = 1.0 / a
        n = 0
        while abs(term) > 1e-15 * abs(total):
            n += 1
            term *= z / (a + n)
            total += term
        lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, 1.0 - lower)
    # continued fraction for the upper gamma (Lentz)
    tiny = 1e-300
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return float(math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


def coverage_x(tokens) -> np.ndarray:
    return np.log2(1.0 + np.asarray(tokens, dtype=np.float64))


def law_fit(x, miss, groups, n_boot: int, seed: int = 17) -> dict:
    """miss ~ a + b x with an image-clustered bootstrap CI of the slope b."""
    x, miss = np.asarray(x, dtype=np.float64), np.asarray(miss, dtype=bool)
    X = np.stack([np.ones_like(x), x], 1)
    fit = logistic_fit(X, miss)

    def slope(idx):
        if miss[idx].all() or (~miss[idx]).all():
            raise ValueError("single class")
        return logistic_fit(X[idx], miss[idx])["coef"][1]
    ci = cluster_bootstrap(slope, groups, n=n_boot, seed=seed)
    return {"intercept": float(fit["coef"][0]), "slope": float(fit["coef"][1]), "slope_lo": ci["lo"],
            "slope_hi": ci["hi"], "loglik": fit["loglik"], "n": int(len(x)), "miss_rate": 100 * float(miss.mean()),
            "holds": bool(ci["hi"] < 0)}


def universality(per_model: dict) -> dict:
    """LRT of model-specific (intercept, slope) vs one shared curve. per_model: name -> (x, miss)."""
    names = sorted(per_model)
    x = np.concatenate([per_model[n][0] for n in names])
    y = np.concatenate([per_model[n][1] for n in names]).astype(float)
    shared = logistic_fit(np.stack([np.ones_like(x), x], 1), y)
    columns = []
    for n in names:
        indicator = np.concatenate([np.full(len(per_model[m][0]), m == n, dtype=float) for m in names])
        columns += [indicator, indicator * x]
    separate = logistic_fit(np.stack(columns, 1), y)
    same_slope_cols = [np.concatenate([np.full(len(per_model[m][0]), m == n, dtype=float) for m in names]) for n in names]
    common_slope = logistic_fit(np.stack(same_slope_cols + [x], 1), y)
    stat = 2 * (separate["loglik"] - shared["loglik"])
    df = 2 * (len(names) - 1)
    stat_slope = 2 * (separate["loglik"] - common_slope["loglik"])
    return {"models": names, "shared": {"intercept": float(shared["coef"][0]), "slope": float(shared["coef"][1])},
            "lrt_vs_shared": {"chi2": float(stat), "df": df, "p": chi2_sf(stat, df)},
            "lrt_slope_only": {"chi2": float(stat_slope), "df": len(names) - 1, "p": chi2_sf(stat_slope, len(names) - 1)},
            "common_slope": float(common_slope["coef"][-1])}


# --- matched-FPR recall --------------------------------------------------------------------------

def threshold_at_fpr(scores, negatives_mask, fpr: float) -> float:
    """Threshold t with share(scores[neg] > t) as close as possible to ``fpr`` (ties broken upward)."""
    neg = np.sort(np.asarray(scores, dtype=np.float64)[negatives_mask])
    k = int(round(fpr * len(neg)))  # number of negatives allowed above t
    if k <= 0:
        return float(neg[-1])
    if k >= len(neg):
        return float(neg[0] - 1.0)
    return float((neg[len(neg) - k - 1] + neg[len(neg) - k]) / 2.0)


def recall_at_output_fpr(score, output, labels, target_mask) -> float:
    """Recall on ``target_mask`` positives of ``score`` thresholded at the output's FPR (output > 0)."""
    labels = np.asarray(labels, bool)
    negatives = ~labels
    fpr = float((np.asarray(output)[negatives] > 0).mean())
    t = threshold_at_fpr(score, negatives, fpr)
    return 100 * float((np.asarray(score)[target_mask] > t).mean())


# --- Evidence-Budgeted Resolution ----------------------------------------------------------------

def _platt(X, y):
    fit = logistic_fit(np.column_stack([np.ones(len(X)), X]), y, l2=1e-6)
    return fit["coef"]


def ebr_fit(m0, rich, y, cost0, cost1, budget: float, rates=None) -> dict:
    """Select the escalation band on dev.

    m0: cheap margins; rich: [n, k] rich-config features; cost0/cost1: visual tokens per question of
    the cheap / rich pass. Cheap score = Platt(m0); escalated score = logistic stack of [m0, rich].
    Escalate the items closest to the cheap dev threshold, at the largest dev AUROC among escalation
    rates whose mean cost (cost0 + rate-share of cost1) stays within ``budget`` x mean cost0.
    """
    from .rb_metrics import best_threshold
    m0, y = np.asarray(m0, float), np.asarray(y, bool)
    rich = np.asarray(rich, float).reshape(len(m0), -1)
    cheap = _platt(m0[:, None], y)
    stack = _platt(np.column_stack([m0, rich]), y)
    tau = best_threshold(m0, y)
    distance = np.abs(m0 - tau)
    rates = rates if rates is not None else [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
    grid = []
    for rate in rates:
        band = float(np.quantile(distance, rate)) if rate > 0 else -1.0
        escalate = distance <= band if rate > 0 else np.zeros(len(m0), bool)
        cost = float((np.asarray(cost0) + escalate * np.asarray(cost1)).mean() / np.mean(cost0))
        score = ebr_score(m0, rich, escalate, cheap, stack)
        grid.append({"rate": rate, "band": band, "relative_cost": cost, "dev_auroc": 100 * auroc(score, y),
                     "within_budget": cost <= budget + 1e-9})
    feasible = [g for g in grid if g["within_budget"]]
    best = max(feasible, key=lambda g: (g["dev_auroc"], -g["rate"]))
    return {"tau": float(tau), "band": best["band"], "rate_dev": best["rate"], "cheap": cheap.tolist(),
            "stack": stack.tolist(), "budget": budget, "grid": grid}


def ebr_score(m0, rich, escalate, cheap, stack) -> np.ndarray:
    m0 = np.asarray(m0, float)
    rich = np.asarray(rich, float).reshape(len(m0), -1)
    low = cheap[0] + cheap[1] * m0
    high = stack[0] + np.column_stack([m0, rich]) @ np.asarray(stack[1:])
    return np.where(escalate, high, low)


def ebr_apply(params: dict, m0, rich) -> tuple[np.ndarray, np.ndarray]:
    """(scores, escalated mask) on new data with the dev band."""
    distance = np.abs(np.asarray(m0, float) - params["tau"])
    escalate = distance <= params["band"] if params["band"] >= 0 else np.zeros(len(distance), bool)
    return ebr_score(m0, rich, escalate, np.asarray(params["cheap"]), np.asarray(params["stack"])), escalate


def random_escalation_auroc(params: dict, m0, rich, labels, rate: float, draws: int, seed: int) -> np.ndarray:
    """AUROC of the same scorer when the escalated items are chosen uniformly at random (per draw)."""
    rng = np.random.default_rng(seed)
    n, k = len(m0), int(round(rate * len(m0)))
    out = []
    for _ in range(draws):
        escalate = np.zeros(n, bool)
        escalate[rng.choice(n, k, replace=False)] = True
        out.append(auroc(ebr_score(m0, rich, escalate, np.asarray(params["cheap"]), np.asarray(params["stack"])), labels))
    return np.asarray(out)


# --- paired deltas ---------------------------------------------------------------------------------

def paired_auroc_delta(a, b, labels, groups, n_boot: int, seed: int = 17) -> dict:
    a, b, labels = np.asarray(a, float), np.asarray(b, float), np.asarray(labels, bool)
    return scale(cluster_bootstrap(lambda i: auroc(a[i], labels[i]) - auroc(b[i], labels[i]), groups, n=n_boot, seed=seed))


def scale(stats: dict, factor: float = 100.0) -> dict:
    return {k: (v * factor if k in ("estimate", "mean", "lo", "hi") else v) for k, v in stats.items()}


def unique_first(keys) -> np.ndarray:
    """Mask of the first occurrence of every key (POPE repeats each positive in all three splits)."""
    seen, mask = set(), np.zeros(len(keys), bool)
    for i, key in enumerate(keys):
        if key not in seen:
            seen.add(key)
            mask[i] = True
    return mask
