"""Linear probes and Evidence Read-Back (ERB) scorers."""
from __future__ import annotations

import numpy as np
import torch


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Logistic:
    """L2-regularised logistic regression on standardised features (torch LBFGS).

    Loss = mean binary cross-entropy + l2 * ||w||^2 (bias unpenalised).
    """

    def fit(self, X, y, l2: float, max_iter: int = 300) -> "Logistic":
        device = _device()
        X = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
        y = torch.as_tensor(np.asarray(y, dtype=np.float32), device=device)
        self.mean = X.mean(0)
        self.std = X.std(0).clamp_min(1e-6)
        Z = (X - self.mean) / self.std
        w = torch.zeros(Z.shape[1], device=device, requires_grad=True)
        b = torch.zeros((), device=device, requires_grad=True)
        optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-7,
                                      tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + l2 * (w * w).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    @torch.no_grad()
    def decision(self, X) -> np.ndarray:
        out = []
        for start in range(0, len(X), 4096):
            chunk = torch.as_tensor(np.asarray(X[start:start + 4096], dtype=np.float32), device=self.w.device)
            out.append((((chunk - self.mean) / self.std) @ self.w + self.b).cpu().numpy())
        return np.concatenate(out).astype(np.float64)


def group_folds(groups, folds: int, seed: int) -> list[np.ndarray]:
    """Row-index folds such that every group (image) lies in exactly one fold."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique))
    assignment = {g: i % folds for i, g in enumerate(unique[order])}
    fold_of = np.array([assignment[g] for g in groups])
    return [np.flatnonzero(fold_of == k) for k in range(folds)]


def oof_decisions(X, y, groups, l2: float, folds: int = 5, seed: int = 17, return_folds: bool = False):
    """Out-of-fold probe logits: each row is scored by a probe that never saw its group."""
    X, y = np.asarray(X), np.asarray(y, dtype=bool)
    out = np.zeros(len(y))
    fold_rows = group_folds(groups, folds, seed)
    for held in fold_rows:
        train = np.setdiff1d(np.arange(len(y)), held)
        out[held] = Logistic().fit(X[train], y[train], l2).decision(X[held])
    return (out, fold_rows) if return_folds else out


def erb_ll(margins, window, beta: float) -> np.ndarray:
    """Training-free read-back: output margin plus beta x mean logit-lens margin over ``window``."""
    margins = np.asarray(margins, dtype=np.float64)
    return margins[:, -1] + beta * margins[:, list(window)].mean(1)


class ERBScorer:
    """ERB-P applied to one question: probe logits from the window layers, then the stacker."""

    def __init__(self, params: dict):
        self.window = [int(l) for l in params["window"]]
        self.probes = {l: {k: np.asarray(params[f"probe{l}_{k}"], dtype=np.float64) for k in ("w", "b", "mean", "std")}
                       for l in self.window}
        self.stacker = {k: np.asarray(params[f"stacker_{k}"], dtype=np.float64) for k in ("w", "b", "mean", "std")}
        self.tau = float(params["tau"])

    @classmethod
    def load(cls, path) -> "ERBScorer":
        with np.load(path) as params:
            return cls({k: params[k] for k in params.files})

    def score(self, hidden, margin: float) -> float:
        """``hidden``: [L+1, D] last-token residual stream; ``margin``: output yes/no margin."""
        hidden = np.asarray(hidden, dtype=np.float32).astype(np.float64)
        features = [float(margin)]
        for l in self.window:
            p = self.probes[l]
            features.append(float(((hidden[l] - p["mean"]) / p["std"]) @ p["w"] + p["b"]))
        s = self.stacker
        return float(((np.asarray(features) - s["mean"]) / s["std"]) @ s["w"] + s["b"])


class FirstTokenOffset:
    """Logits processor adding ``delta`` to the yes ids at the first generated position only."""

    def __init__(self, prompt_length: int, yes_ids, delta: float):
        self.prompt_length, self.yes_ids, self.delta = prompt_length, list(yes_ids), float(delta)

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_length:
            scores = scores.clone()
            scores[:, self.yes_ids] += self.delta
        return scores


def stack_features(margin_out, probe_logits: dict, window) -> np.ndarray:
    return np.column_stack([np.asarray(margin_out, dtype=np.float64)] + [probe_logits[l] for l in window])
