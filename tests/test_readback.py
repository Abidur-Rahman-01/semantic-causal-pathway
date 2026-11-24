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


class MethodTests(unittest.TestCase):
    def test_logistic_recovers_planted_direction(self):
        from fcct.rb_methods import Logistic
        rng = np.random.default_rng(2)
        X = rng.normal(size=(1200, 50)).astype(np.float32)
        direction = np.zeros(50)
        direction[3], direction[7] = 2.0, -1.5
        y = rng.random(1200) < 1 / (1 + np.exp(-(X @ direction)))
        model = Logistic().fit(X[:800], y[:800], l2=1e-3)
        bayes = M.auroc(X[800:] @ direction, y[800:])  # ceiling: the true logit (0.900 here)
        self.assertGreater(M.auroc(model.decision(X[800:]), y[800:]), bayes - 0.04)
        cosine = model.w.cpu().numpy() @ direction / np.linalg.norm(model.w.cpu().numpy()) / np.linalg.norm(direction)
        self.assertGreater(cosine, 0.9)

    def test_logistic_l2_shrinks(self):
        from fcct.rb_methods import Logistic
        rng = np.random.default_rng(3)
        X = rng.normal(size=(400, 10)).astype(np.float32)
        y = X[:, 0] > 0
        weak = Logistic().fit(X, y, l2=1e-4).decision(X)
        strong = Logistic().fit(X, y, l2=10.0).decision(X)
        self.assertLess(np.abs(strong).max(), np.abs(weak).max())

    def test_oof_never_sees_own_group(self):
        from fcct import rb_methods
        rng = np.random.default_rng(4)
        X = rng.normal(size=(300, 5)).astype(np.float32)
        y = rng.random(300) < 0.5
        groups = np.repeat(np.arange(60), 5)
        seen = []
        original = rb_methods.Logistic.fit

        def spy(self, X_fit, y_fit, l2, max_iter=300):
            seen.append({tuple(row) for row in X_fit.round(6)})
            return original(self, X_fit, y_fit, l2, max_iter)

        rb_methods.Logistic.fit = spy
        try:
            out, folds = rb_methods.oof_decisions(X, y, groups, l2=1e-2, folds=5, seed=17, return_folds=True)
        finally:
            rb_methods.Logistic.fit = original
        self.assertEqual(out.shape, (300,))
        self.assertEqual(len(seen), 5)
        for train_rows, fold in zip(seen, folds):
            held = {tuple(row) for row in X[fold].round(6)}
            self.assertFalse(train_rows & held)
            self.assertEqual(len(set(groups[fold]) & set(np.delete(groups, fold))), 0)

    def test_erb_ll_beta_zero_is_output(self):
        from fcct.rb_methods import erb_ll
        margins = np.arange(12.0).reshape(3, 4)
        np.testing.assert_array_equal(erb_ll(margins, [1, 2], 0.0), margins[:, -1])
        np.testing.assert_allclose(erb_ll(margins, [1, 2], 2.0), margins[:, -1] + 2 * margins[:, [1, 2]].mean(1))

    def test_stack_features_columns(self):
        from fcct.rb_methods import stack_features
        out = np.array([1.0, 2.0])
        probes = {3: np.array([5.0, 6.0]), 4: np.array([7.0, 8.0])}
        np.testing.assert_array_equal(stack_features(out, probes, [3, 4]), [[1, 5, 7], [2, 6, 8]])


def toy_instances():
    cats = [{"id": i, "name": n} for i, n in enumerate(["apple", "bus", "cat", "dog", "egg", "fork", "goat"], 1)]
    images = [{"id": i, "width": 100, "height": 50} for i in range(1, 9)]
    present = {1: [1, 2, 3], 2: [1, 2, 4], 3: [2, 3, 5], 4: [1, 3, 4], 5: [1, 2], 6: [2, 3, 4], 7: [1, 5], 8: [3, 6]}
    annotations, k = [], 0
    for image_id, cs in present.items():
        for c in cs:
            k += 1
            annotations.append({"id": k, "image_id": image_id, "category_id": c, "bbox": [0, 0, 10, 10], "iscrowd": 0})
    annotations.append({"id": 999, "image_id": 1, "category_id": 7, "bbox": [0, 0, 5, 5], "iscrowd": 1})  # crowd ignored
    annotations.append({"id": 998, "image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 15], "iscrowd": 0})
    return {"categories": cats, "images": images, "annotations": annotations}


class DataTests(unittest.TestCase):
    def test_coco_index_ignores_crowd_and_sums_area(self):
        from fcct.rb_data import coco_index
        index = coco_index(toy_instances())
        self.assertEqual(index["present"][1], {1, 2, 3})
        self.assertAlmostEqual(index["areas"][(1, 1)], (100 + 150) / 5000)

    def test_questions_balanced_and_disjoint(self):
        from fcct.rb_data import coco_index, pope_style_questions
        index = coco_index(toy_instances())
        meta = {i: (f"images/{i}.jpg", "sha") for i in (1, 2, 3, 4)}
        rows = pope_style_questions([1, 2, 3, 4], index, pool_exclude={5, 6}, positives=3, seed=23,
                                    image_meta=meta, prefix="pt")
        self.assertEqual(sum(r["label"] == "yes" for r in rows), sum(r["label"] == "no" for r in rows))
        names = {v: k for k, v in index["names"].items()}
        for r in rows:
            cat = names[r["object"]]
            self.assertEqual(cat in index["present"][r["image_id"]], r["label"] == "yes")
            self.assertTrue(r["sample_id"].startswith(f"pt-{r['image_id']}-"))
            self.assertEqual(r["question"], f"Is there {'an' if r['object'][0] in 'aeiou' else 'a'} {r['object']} in the image?")
        negatives = [r["split"] for r in rows if r["label"] == "no"]
        self.assertEqual(set(negatives), {"random", "popular", "adversarial"})
        again = pope_style_questions([1, 2, 3, 4], index, {5, 6}, 3, 23, meta, "pt")
        self.assertEqual(rows, again)

    def test_join_repope_drops_and_relabels(self):
        import json
        import tempfile
        from fcct.rb_data import join_repope
        # Test rows come from VCD's POPE copy, which has typos ("imange"); identity is
        # (split, question_id) + image, and RePOPE text must equal the original POPE text.
        pope = [{"sample_id": "pope-adversarial-1", "split": "adversarial", "question_id": 1,
                 "image": "images/x1.jpg", "question": "Is there a dog in the imange?", "label": "yes"},
                {"sample_id": "pope-adversarial-2", "split": "adversarial", "question_id": 2,
                 "image": "images/x1.jpg", "question": "Is there a cat in the image?", "label": "no"},
                {"sample_id": "pope-adversarial-3", "split": "adversarial", "question_id": 3,
                 "image": "images/x2.jpg", "question": "Is there a cow in the image?", "label": "yes"}]

        def line(qid, image, text, label):
            return json.dumps({"question_id": qid, "image": image, "text": text, "label": label}) + "\n"

        original = (line(1, "x1.jpg", "Is there a dog in the image?", "yes") + line(2, "x1.jpg", "Is there a cat in the image?", "no")
                    + line(3, "x2.jpg", "Is there a cow in the image?", "yes"))
        with tempfile.TemporaryDirectory() as tmp:
            path, orig = Path(tmp) / "a.json", Path(tmp) / "o.json"
            orig.write_text(original)
            path.write_text(line(1, "x1.jpg", "Is there a dog in the image?", "no") + line(3, "x2.jpg", "Is there a cow in the image?", "yes"))
            labels = join_repope(pope, {"adversarial": path}, {"adversarial": orig})
            self.assertEqual(labels, {"pope-adversarial-1": "no", "pope-adversarial-3": "yes"})
            path.write_text(line(1, "x1.jpg", "Is there a pig in the image?", "no"))
            with self.assertRaises(ValueError):  # text differs from the original question
                join_repope(pope, {"adversarial": path}, {"adversarial": orig})
            path.write_text(line(3, "x1.jpg", "Is there a cow in the image?", "no"))
            with self.assertRaises(ValueError):  # image differs from the test row
                join_repope(pope, {"adversarial": path}, {"adversarial": orig})

    @unittest.skipUnless((ROOT / "data/fcct/sources/instances_val2014.json").exists(), "COCO annotations missing")
    def test_reproduces_existing_dev_set(self):
        import json
        from fcct.io import read_jsonl
        from fcct.rb_data import coco_index, pope_style_questions
        index = coco_index(json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8")))
        dev = read_jsonl(ROOT / "data/fcct/val.jsonl")
        trace = read_jsonl(ROOT / "data/fcct/trace.jsonl")
        meta = {r["image_id"]: (r["image"], r["image_sha256"]) for r in trace}
        pope_images = {r["image_id"] for r in read_jsonl(ROOT / "data/fcct/pope.jsonl")}
        rows = pope_style_questions(sorted(meta), index, pope_images, 3, 17, meta, "val")
        self.assertEqual(rows, dev)

    def test_object_area_fraction(self):
        from fcct.rb_data import coco_index, object_area
        index = coco_index(toy_instances())
        rows = [{"sample_id": "a", "image_id": 1, "object": "apple", "label": "yes"},
                {"sample_id": "b", "image_id": 1, "object": "goat", "label": "no"}]
        self.assertEqual(object_area(rows, index), {"a": (100 + 150) / 5000})
        pope_rows = [{"sample_id": "p", "image_id": 1, "question": "Is there an apple in the imange?", "label": "yes"}]
        self.assertEqual(object_area(pope_rows, index), {"p": (100 + 150) / 5000})


if __name__ == "__main__":
    unittest.main()
