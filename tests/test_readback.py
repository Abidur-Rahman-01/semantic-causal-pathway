"""Unit tests for Evidence Read-Back (metrics, probes, data, features, analysis)."""
from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fcct import rb_metrics as M


def brute_auroc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg))
    return wins / (len(pos) * len(neg))


class MetricTests(unittest.TestCase):
    def test_auroc_matches_bruteforce(self):
        rng = np.random.default_rng(0)
        scores = np.round(rng.normal(size=200), 1)  # rounding forces ties
        labels = rng.random(200) < 0.4
        self.assertAlmostEqual(M.auroc(scores, labels), brute_auroc(scores, labels), places=12)

    def test_auroc_ties_half(self):
        self.assertEqual(M.auroc(np.zeros(10), np.arange(10) % 2 == 0), 0.5)

    def test_auroc_single_class_raises(self):
        with self.assertRaises(ValueError):
            M.auroc(np.arange(5.0), np.ones(5, bool))

    def test_best_threshold_separable(self):
        scores = np.array([-3.0, -1.0, 0.5, 2.0])
        labels = np.array([False, False, True, True])
        tau = M.best_threshold(scores, labels)
        self.assertEqual(M.binary_summary(scores, labels, tau)["accuracy"], 100.0)
        self.assertTrue(-1.0 < tau < 0.5)

    def test_threshold_for_yes_ratio(self):
        scores = np.arange(10.0)
        tau = M.threshold_for_yes_ratio(scores, 0.3)
        self.assertAlmostEqual(np.mean(scores > tau), 0.3)

    def test_binary_summary_counts(self):
        s = M.binary_summary(np.array([1.0, -1.0, 1.0, -1.0]), np.array([True, True, False, False]), 0.0)
        self.assertEqual((s["tp"], s["fn"], s["fp"], s["tn"]), (1, 1, 1, 1))
        self.assertEqual(s["yes_ratio"], 50.0)

    def test_ece_perfect_zero(self):
        probs = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertEqual(M.ece(probs, np.array([False, False, True, True])), 0.0)
        self.assertEqual(M.brier(probs, np.array([False, False, True, True])), 0.0)

    def test_platt_is_monotone_and_calibrates(self):
        rng = np.random.default_rng(1)
        scores = rng.normal(size=4000)
        labels = rng.random(4000) < 1 / (1 + np.exp(-(2 * scores + 0.5)))
        a, b = M.platt_fit(scores, labels)
        self.assertAlmostEqual(a, 2.0, delta=0.25)
        self.assertAlmostEqual(b, 0.5, delta=0.2)
        probs = M.platt_apply(scores, (a, b))
        self.assertTrue(np.all(np.diff(probs[np.argsort(scores)]) >= 0))

    def test_mcnemar_matches_reproduction_report(self):
        a = np.array([True] * 7 + [False] * 16 + [True] * 50)
        b = np.array([False] * 7 + [True] * 16 + [True] * 50)
        result = M.mcnemar(a, b)
        self.assertEqual((result["a_only"], result["b_only"]), (7, 16))
        self.assertAlmostEqual(result["p_value"], 0.0931396484375, places=10)

    def test_bootstrap_deterministic_and_redraws(self):
        labels = np.array([True, False, True, False, True, True])
        scores = np.array([2.0, 0.0, 1.0, 1.5, 0.5, 3.0])
        groups = np.array([0, 0, 1, 1, 2, 3])  # groups 2 and 3 are single-class

        def stat(idx):
            return M.auroc(scores[idx], labels[idx])

        first = M.cluster_bootstrap(stat, groups, n=200, seed=17)
        second = M.cluster_bootstrap(stat, groups, n=200, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(first["n"], 200)
        self.assertLessEqual(first["lo"], first["mean"])
        self.assertLessEqual(first["mean"], first["hi"])


if __name__ == "__main__":
    unittest.main()
