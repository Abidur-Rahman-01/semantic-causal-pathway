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

    def test_first_token_offset_only_at_first_step(self):
        import torch
        from fcct.rb_methods import FirstTokenOffset
        processor = FirstTokenOffset(prompt_length=4, yes_ids=[1, 3], delta=2.5)
        scores = torch.zeros(1, 5)
        first = processor(torch.zeros(1, 4, dtype=torch.long), scores)
        self.assertEqual(first[0].tolist(), [0.0, 2.5, 0.0, 2.5, 0.0])
        self.assertEqual(scores[0].tolist(), [0.0] * 5)  # input not modified in place
        later = processor(torch.zeros(1, 5, dtype=torch.long), torch.zeros(1, 5))
        self.assertEqual(later[0].tolist(), [0.0] * 5)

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


def rmsnorm(x, weight, eps):
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight


def lse(x):
    m = x.max(-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[..., 0]


class ToyLanguageModel:
    """Fake backend: ``backend.model(**batch)`` runs residual MLP layers, final RMSNorm, lm_head."""

    def __init__(self, layers=4, dim=8, vocab=6, seed=0):
        import torch
        from torch import nn
        from types import SimpleNamespace
        torch.manual_seed(seed)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(dim, dim)

            def forward(self, x):
                return (x + torch.tanh(self.fc(x)),)  # tuple output, like HF decoder layers

        class Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(dim) + 0.5)
                self.variance_epsilon = 1e-6

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon) * self.weight

        layers_list = nn.ModuleList(Layer() for _ in range(layers))
        norm, head = Norm(), nn.Linear(dim, vocab, bias=False)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = SimpleNamespace(language_model=SimpleNamespace(norm=norm, layers=layers_list))
                self.lm_head = head
                self.mods = nn.ModuleList([layers_list, norm, head])

            def forward(self, inputs_embeds, use_cache=False, logits_to_keep=1):
                h = inputs_embeds
                for layer in layers_list:
                    h = layer(h)[0]
                return SimpleNamespace(logits=head(norm(h))[:, -logits_to_keep:])

        self.model, self.layers = Model(), layers_list
        self.yes_ids, self.no_ids = [1, 2], [4]


class FeatureTests(unittest.TestCase):
    def test_lens_reproduces_final_margin_toy(self):
        from fcct.rb_features import lens_margins
        rng = np.random.default_rng(5)
        H = rng.normal(size=(7, 3, 16)).astype(np.float16)
        head = {"norm_weight": rng.random(16) + 0.5, "eps": 1e-5,
                "w_yes": rng.normal(size=(2, 16)), "w_no": rng.normal(size=(1, 16))}
        normed = rmsnorm(H.astype(np.float64), head["norm_weight"], head["eps"])
        expected = lse(normed @ head["w_yes"].T) - lse(normed @ head["w_no"].T)
        np.testing.assert_allclose(lens_margins(H, head), expected, rtol=1e-5, atol=1e-5)

    def test_capture_hooks_toy(self):
        import torch
        from fcct.rb_features import capture_last_token, export_head, lens_margins
        backend = ToyLanguageModel()
        x = torch.randn(1, 5, 8)
        hidden, margin = capture_last_token(backend, {"inputs_embeds": x})
        self.assertEqual(hidden.shape, (5, 8))
        self.assertEqual(hidden.dtype, np.float16)
        np.testing.assert_allclose(hidden[0], x[0, -1].numpy(), atol=1e-3)
        h = x
        for i, layer in enumerate(backend.layers):
            h = layer(h)[0]
            np.testing.assert_allclose(hidden[i + 1], h[0, -1].detach().numpy(), atol=2e-3)
        logits = backend.model(inputs_embeds=x).logits[0, -1].detach().double()
        expected = float(torch.logsumexp(logits[[1, 2]], 0) - torch.logsumexp(logits[[4]], 0))
        self.assertAlmostEqual(margin, expected, places=4)
        lens = lens_margins(hidden[None], export_head(backend))
        self.assertAlmostEqual(lens[0, -1], margin, delta=0.02)  # fp16 storage of the last layer

    def test_extract_tolerance_follows_model_dtype(self):
        import importlib.util
        import torch
        spec = importlib.util.spec_from_file_location("readback_extract", ROOT / "scripts/readback_extract.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.lens_tolerance(torch.float16), 0.05)
        self.assertEqual(module.lens_tolerance(torch.bfloat16), 0.30)  # Qwen bf16 logits round by up to ~0.12
        self.assertEqual(module.lens_tolerance(torch.float32), 0.05)

    def test_extract_prompt_policy(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("readback_extract", ROOT / "scripts/readback_extract.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        row = {"question": "Can you see a dog in this image? Please answer only with yes or no."}
        self.assertEqual(module.prompt_for(row, "dashb", " SUFFIX"), row["question"])
        self.assertEqual(module.prompt_for({"question": "Is there a dog in the image?"}, "test", " SUFFIX"),
                         "Is there a dog in the image? SUFFIX")
        self.assertEqual(module.prompt_for(row, "dashb_swap", " SUFFIX"), row["question"])
        self.assertEqual(module.prompt_for({"question": "Is there a dog in the image?"}, "test_swap", " S"),
                         "Is there a dog in the image? S")
        for split in ("dashb", "dashb_swap", "test_swap"):
            self.assertIn(split, module.SPLIT_FILES)

    def test_shardstore_resume(self):
        import tempfile
        from fcct.rb_features import ShardStore
        rows = [{"sample_id": f"s{i}"} for i in range(1200)]
        with tempfile.TemporaryDirectory() as tmp:
            store = ShardStore(Path(tmp), rows, model="toy", shard=500)
            self.assertEqual(store.pending_shards(), [0, 1, 2])
            store.write(0, np.ones((500, 3, 4), np.float16), np.zeros(500, np.float32))
            (Path(tmp) / "hidden_00001.npy.tmp.npy").write_bytes(b"partial")  # interrupted write
            again = ShardStore(Path(tmp), rows, model="toy", shard=500)
            self.assertEqual(again.pending_shards(), [1, 2])
            with self.assertRaises(ValueError):
                again.write(1, np.ones((499, 3, 4), np.float16), np.zeros(499, np.float32))
            again.write(1, np.full((500, 3, 4), 2, np.float16), np.ones(500, np.float32))
            again.write(2, np.full((200, 3, 4), 3, np.float16), np.ones(200, np.float32))
            self.assertEqual(again.pending_shards(), [])
            layer = again.load_layer(1)
            self.assertEqual(layer.shape, (1200, 4))
            self.assertEqual(float(layer[600, 0]), 2.0)
            self.assertEqual(again.load_margins().shape, (1200,))
            with self.assertRaises(ValueError):
                ShardStore(Path(tmp), rows[:-1], model="toy", shard=500)
            with self.assertRaises(ValueError):
                ShardStore(Path(tmp), rows, model="other", shard=500)


def synthetic_study(tmp: Path, n_layers=6, dim=12, seed=0):
    """Feature stores where mid layers carry more signal than the output margin."""
    from fcct.rb_features import ShardStore
    rng = np.random.default_rng(seed)
    data, signal = {}, None
    for split, images in (("probe_train", 300), ("dev", 120), ("test", 150)):
        rows, hidden, margins = [], [], []
        for image in range(images):
            for k in range(4):
                label = k % 2 == 0
                kind = ("random", "popular", "adversarial")[(image + k) % 3]
                rows.append({"sample_id": f"{split}-{image}-{k}", "image_id": image + 10_000 * len(split),
                             "label": "yes" if label else "no", "split": kind if (split == "test" or not label) else "present",
                             "question_id": len(rows) + 1,
                             "question": f"Is there a {('dog', 'cat', 'cow')[(image + k) % 3]} in the image?",
                             "image": f"images/{image}.jpg"})
                y = 1.0 if label else -1.0
                h = rng.normal(size=(n_layers + 1, dim))
                strength = np.array([0.0, 0.5, 2.0, 2.0, 1.0, 0.5, 0.3][:n_layers + 1])
                h[:, 0] += strength * y
                hidden.append(h)
                margins.append(0.3 * y + rng.normal())
        store = ShardStore(tmp / "features" / split, rows, model="toy", shard=128)
        hidden, margins = np.stack(hidden).astype(np.float16), np.asarray(margins, np.float32)
        for i in range(store.count):
            store.write(i, hidden[store.rows_of(i)], margins[store.rows_of(i)])
        data[split] = rows
    head = {"norm_weight": np.ones(dim), "eps": 1e-6, "w_yes": rng.normal(size=(1, dim)), "w_no": rng.normal(size=(1, dim))}
    np.savez(tmp / "head.npz", **head)
    repope = {r["sample_id"]: r["label"] for r in data["test"] if r["image_id"] % 3 != 0}  # drop some images
    return data, repope


class LabelAuditTests(unittest.TestCase):
    def test_label_audit_dedupes_positives_and_splits_errors(self):
        from fcct.rb_analysis import label_audit
        def row(sid, split, image, q, label):
            return {"sample_id": sid, "split": split, "image_id": image, "question": q, "label": label}
        rows = [row("r1", "random", 1, "Is there a dog in the image?", "yes"),      # miss, truly present
                row("p1", "popular", 1, "Is there a dog in the image?", "yes"),     # duplicate of r1
                row("r2", "random", 1, "Is there a cat in the image?", "yes"),      # miss, RePOPE says absent
                row("r3", "random", 2, "Is there a cup in the image?", "yes"),      # miss, removed (ambiguous)
                row("r4", "random", 2, "Is there a car in the image?", "yes"),      # hit
                row("r5", "random", 2, "Is there a bus in the image?", "no"),       # false yes, RePOPE says present
                row("a5", "adversarial", 2, "Is there a van in the image?", "no")]  # false yes, truly absent
        margins = {"r1": -2.0, "p1": -2.0, "r2": -1.0, "r3": -0.5, "r4": 3.0, "r5": 1.0, "a5": 2.0}
        repope = {"r1": "yes", "p1": "yes", "r2": "no", "r4": "yes", "r5": "yes", "a5": "no"}
        audit = label_audit(rows, margins, tau=0.0, repope=repope)
        self.assertEqual(audit["unique_positives"], 4)
        self.assertEqual(audit["misses"], {"total": 3, "true_miss": 1, "label_error": 1, "removed_ambiguous": 1})
        self.assertEqual(audit["false_yes"], {"total": 2, "true_false_yes": 1, "label_error": 1, "removed_ambiguous": 0})


class YesShiftTests(unittest.TestCase):
    def test_yes_shift_curve_rewards_shift_only_under_noisy_labels(self):
        from fcct.rb_analysis import yes_shift_curve
        scores = np.array([3.0, 2.0, 1.0, -1.0, -2.0, -3.0])
        clean = np.array([True, True, True, False, False, False])
        noisy = np.array([True, True, True, True, False, False])  # one absent object labelled "yes"
        curve = yes_shift_curve(scores, {"noisy": noisy, "clean": clean}, shifts=[0.0, 1 / 6])
        self.assertAlmostEqual(curve[0]["yes_ratio"], 50.0)
        self.assertAlmostEqual(curve[1]["yes_ratio"], 100 * 4 / 6)
        self.assertGreater(curve[1]["accuracy"]["noisy"], curve[0]["accuracy"]["noisy"])
        self.assertLess(curve[1]["accuracy"]["clean"], curve[0]["accuracy"]["clean"])


class ReviewFixTests(unittest.TestCase):
    def test_method_without_dev_scores_is_compared_at_native_thresholds(self):
        from fcct.rb_analysis import evaluate
        y = np.array([True, True, False, False] * 25)
        groups = np.repeat(np.arange(50), 2)
        output = np.where(y, 1.0, -1.0) + np.tile([0.0, -1.5, 0.0, 0.0], 25)  # one miss per 4 at tau=0
        other = np.where(y, 1.0, -1.0)
        calibration = {"output": {"tau": -2.0, "platt": None}, "other": {"tau": None, "platt": None}}
        config = {"bootstrap": 20, "seed": 17}
        out = evaluate({"output": output, "other": other}, y, groups, {"all": np.ones(100, bool)}, calibration, config)
        native_gap = 100 * (np.mean((other > 0) == y) - np.mean((output > 0) == y))
        self.assertAlmostEqual(out["all"]["other"]["delta_accuracy_vs_output"]["estimate"], native_gap)

    def test_area_bins_use_unique_positives_and_half_open_edges(self):
        from fcct.rb_analysis import area_bins
        area = np.array([0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        missed = np.array([True] * 11)
        keys = [("i", k) for k in range(11)]
        keys[1] = keys[0]  # a duplicate positive (POPE repeats positives per split)
        bins = area_bins(area, missed, missed, keys, minimum=5)
        self.assertEqual(sum(b["n"] for b in bins), 10)

    def test_layerwise_present_share_uses_dev_thresholds(self):
        from fcct.rb_analysis import layerwise_present_share
        dev_y = np.array([True, False, True, False])
        probes = {0: {"dev": np.array([1.0, -1.0, 2.0, -2.0]), "test": np.array([0.5, -0.5, 3.0])},
                  1: {"dev": np.array([-1.0, 1.0, -2.0, 2.0]), "test": np.array([0.5, -0.5, 3.0])}}
        share = layerwise_present_share(probes, dev_y, {"g": np.array([True, True, False])})
        self.assertEqual(share["g"][0], 50.0)   # layer 0: tau between -1 and 1 -> 0.5 present, -0.5 absent
        self.assertEqual(len(share["g"]), 2)

    def test_optimal_yes_ratio(self):
        from fcct.rb_analysis import optimal_yes_ratio
        scores = np.array([3.0, 2.0, 1.0, -1.0])
        self.assertAlmostEqual(optimal_yes_ratio(scores, np.array([True, True, True, False])), 75.0)


class EncodedAnswerTests(unittest.TestCase):
    """Reproduction of the 'encoded answer' (EAS) measurement of arXiv 2610.00024 and its nulls."""

    def test_answer_token_sets_collect_case_and_space_variants(self):
        from fcct.rb_eas import answer_token_sets

        class Stub:
            vocab = {0: "Yes", 1: " yes", 2: "YES", 3: "No", 4: " no", 5: "Nope", 6: "yesterday", 7: "no "}
            def __len__(self):
                return len(self.vocab)
            def decode(self, ids):
                return self.vocab[ids[0]]

        sets = answer_token_sets(Stub())
        self.assertEqual(sets["yes"], {0, 1, 2})
        self.assertEqual(sets["no"], {3, 4, 7})

    def test_lens_argmax_matches_manual(self):
        import torch
        from fcct.rb_eas import lens_argmax
        rng = np.random.default_rng(7)
        H = rng.normal(size=(5, 3, 8)).astype(np.float16)
        w, W = rng.random(8) + 0.5, rng.normal(size=(11, 8)).astype(np.float32)
        out = lens_argmax(H, w, 1e-6, torch.tensor(W), device="cpu")
        x = H.astype(np.float64)
        normed = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w
        np.testing.assert_array_equal(out, (normed @ W.T.astype(np.float64)).argmax(-1))

    def test_eas_hits_any_layer_in_target_set(self):
        from fcct.rb_eas import eas_hits
        argmax = np.array([[5, 1, 9], [9, 9, 9], [2, 2, 3]])
        targets = [{1, 2}, {1, 2}, {7}]
        np.testing.assert_array_equal(eas_hits(argmax, targets), [True, False, False])

    def test_classify_follows_algorithm_1(self):
        from fcct.rb_eas import classify
        pred_yes = np.array([True, False, False, True])
        hit = np.array([False, True, False, True])
        # Prior 'yes' (LLaVA in the paper): predicting the prior answer is Prior-Override.
        self.assertEqual(classify(pred_yes, hit, prior="yes").tolist(), ["PO", "EBD", "PF", "PO"])
        self.assertEqual(classify(pred_yes, hit, prior="no").tolist(), ["PF", "PO", "PO", "EBD"])


class AuditBackendTests(unittest.TestCase):
    def test_registry_keys_and_windows(self):
        from fcct.vlm import MODELS
        self.assertEqual(set(MODELS), {"llava", "qwen", "qwen7b", "internvl"})
        self.assertEqual(MODELS["llava"]["paper_window"], (12, 24))
        self.assertEqual(MODELS["qwen7b"]["paper_window"], (10, 21))
        self.assertEqual(MODELS["internvl"]["paper_window"], (6, 26))
        for key in ("qwen7b", "internvl"):
            self.assertEqual(len(MODELS[key]["revision"]), 40)
            self.assertEqual(MODELS[key]["precision"], "int8")

    def test_answer_id_lists_are_sorted_token_sets(self):
        from fcct.vlm import answer_id_lists

        class Stub:
            vocab = {0: "No", 1: " yes", 2: "Yes", 3: "nope", 4: " NO"}
            def __len__(self):
                return 5
            def decode(self, ids):
                return self.vocab[ids[0]]

        self.assertEqual(answer_id_lists(Stub()), ([1, 2], [0, 4]))


class DashBTests(unittest.TestCase):
    def test_dashb_rows_from_tiny_parquet(self):
        import io
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image
        from fcct.rb_data import dashb_rows

        def png(color):
            buffer = io.BytesIO()
            Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
            return buffer.getvalue()

        table = pa.table({"dataset": ["coco", "coco"], "object": ["dog", "cat"],
                          "question": ["Can you see a dog in this image? Please answer only with yes or no.",
                                       "Can you see a cat in this image? Please answer only with yes or no."],
                          "answer": ["yes", "no"], "img_id": ["11", "12"], "question_id": [0, 1],
                          "image": [{"bytes": png("red"), "path": "a.png"}, {"bytes": png("blue"), "path": "b.png"}]})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pq.write_table(table, tmp / "t.parquet")
            rows = dashb_rows([tmp / "t.parquet"], tmp / "images", relative_to=tmp)
            self.assertEqual([r["sample_id"] for r in rows], ["dashb-0", "dashb-1"])
            self.assertEqual(rows[1]["label"], "no")
            self.assertEqual(rows[0]["split"], "dashb")
            self.assertTrue(rows[0]["question"].startswith("Can you see a dog"))
            with Image.open(tmp / rows[0]["image"]) as image:
                self.assertEqual(image.mode, "RGB")
            self.assertEqual(len(rows[0]["image_sha256"]), 64)
            bad = pa.table({**{k: table[k] for k in table.column_names if k != "image"},
                            "image": [{"bytes": b"not an image", "path": "x"}, {"bytes": png("red"), "path": "y"}]})
            pq.write_table(bad, tmp / "bad.parquet")
            with self.assertRaises(Exception):
                dashb_rows([tmp / "bad.parquet"], tmp / "images2", relative_to=tmp)


class ClaimsTests(unittest.TestCase):
    def test_swap_rows_never_keep_own_image_and_are_deterministic(self):
        from fcct.rb_claims import swap_rows
        rows = [{"sample_id": f"s{i}", "image_id": i // 2, "image": f"img{i // 2}.jpg", "image_sha256": str(i // 2),
                 "label": "yes" if i % 2 else "no", "question": "q", "split": "adversarial"} for i in range(40)]
        swapped = swap_rows(rows, seed=17)
        self.assertEqual(swapped, swap_rows(rows, seed=17))
        for original, new in zip(rows, swapped):
            self.assertNotEqual(original["image_id"], new["image_id"])
            self.assertEqual((original["label"], original["question"]), (new["label"], new["question"]))
            self.assertEqual(new["sample_id"], original["sample_id"] + "-swap")
            self.assertEqual(new["image"], f"img{new['image_id']}.jpg")

    def test_correctness_targets_exclude_removed(self):
        from fcct.rb_claims import correctness_targets
        margin = np.array([1.0, -1.0, 2.0, -3.0])
        labels = np.array(["yes", "yes", None, "no"], dtype=object)
        keep, correct = correctness_targets(margin, labels)
        np.testing.assert_array_equal(keep, [True, True, False, True])
        np.testing.assert_array_equal(correct[keep], [True, False, True])

    def test_decisions_follow_spec(self):
        from fcct.rb_claims import decide_c1, decide_c2, decide_c3
        self.assertEqual(decide_c1(10.0, None)["verdict"], "NON-DIAGNOSTIC")
        self.assertEqual(decide_c1(10.1, None)["verdict"], "DIAGNOSTIC")
        self.assertEqual(decide_c1(30.0, -10.0)["verdict"], "NON-DIAGNOSTIC")
        self.assertEqual(decide_c1(30.0, -10.5)["verdict"], "DIAGNOSTIC")
        ok = {"estimate": 2.0, "lo": 0.1, "hi": 3.0}
        self.assertEqual(decide_c2(ok, 10.0, ok)["verdict"], "SUPPORTED")
        self.assertEqual(decide_c2({"estimate": 1.99, "lo": 0.1, "hi": 3}, 10.0, ok)["verdict"], "NOT SUPPORTED")
        self.assertEqual(decide_c2(ok, 10.0, {"estimate": 2.0, "lo": 0.0, "hi": 3})["verdict"], "SUPPORTED")
        self.assertEqual(decide_c2(ok, 9.9, ok)["verdict"], "NOT SUPPORTED")
        self.assertEqual(decide_c2({"estimate": 5.0, "lo": -0.1, "hi": 9}, 20.0, ok)["verdict"], "NOT SUPPORTED")
        self.assertEqual(decide_c2(ok, 12.0, {"estimate": 1.5, "lo": 0.2, "hi": 3})["verdict"], "NOT SUPPORTED")
        self.assertEqual(decide_c3(ok, 10.0)["verdict"], "SUPPORTED")
        from fcct.rb_claims import decide_readback
        self.assertEqual(decide_readback({"estimate": 2.0, "lo": 0.01, "hi": 3})["verdict"], "WORKS")
        self.assertEqual(decide_readback({"estimate": 6.0, "lo": 0.0, "hi": 9})["verdict"], "DOES NOT WORK")
        self.assertEqual(decide_readback({"estimate": 1.99, "lo": 0.5, "hi": 3})["verdict"], "DOES NOT WORK")
        self.assertEqual(decide_c3({"estimate": 3.0, "lo": 0.0, "hi": 5}, 50.0)["verdict"], "NOT SUPPORTED")


class ClaimsSmokeTests(unittest.TestCase):
    def test_claims_smoke(self):
        import json
        import tempfile
        import torch
        from fcct.rb_claims import run_claims, swap_rows
        from fcct.rb_features import ShardStore

        config = {"l2_grid": [1e-2], "bootstrap": 30, "seed": 17, "folds": 3}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            data, repope = synthetic_study(tmp)
            rng = np.random.default_rng(3)

            def store(split, rows, signal):
                hidden = rng.normal(size=(len(rows), 7, 12))
                y = np.array([1.0 if r["label"] == "yes" else -1.0 for r in rows])
                hidden[:, 2:4, 0] += signal * y[:, None]
                margins = (0.3 * y + rng.normal(size=len(rows))).astype(np.float32)
                st = ShardStore(tmp / "features" / split, rows, model="toy", shard=128)
                for i in range(st.count):
                    st.write(i, hidden[st.rows_of(i)].astype(np.float16), margins[st.rows_of(i)])

            dashb = [{"sample_id": f"dashb-{i}", "image_id": f"d{i // 2}", "image": f"x{i // 2}.png",
                      "image_sha256": "s", "object": ("dog", "cat", "cow")[i % 3], "label": "yes" if i % 2 else "no",
                      "split": "dashb", "question": "Can you see a dog in this image?"} for i in range(240)]
            adversarial = [r for r in data["test"] if r["split"] == "adversarial"]
            for r in adversarial:
                r.setdefault("image_sha256", "s")
            data.update({"dashb": dashb, "test_swap": swap_rows(adversarial, 17), "dashb_swap": swap_rows(dashb, 17)})
            store("dashb", dashb, 2.0)
            store("test_swap", data["test_swap"], 0.0)
            store("dashb_swap", data["dashb_swap"], 0.0)
            from fcct.rb_analysis import run_analysis
            run_analysis(tmp, {k: data[k] for k in ("probe_train", "dev", "test")}, repope, areas={},
                         config={"l2_grid": [1e-2], "window_widths": [1, 3], "betas": [1.0], "bootstrap": 20,
                                 "folds": 3, "seed": 17, "go_min_delta_auroc": 2.0}, external={}, log=lambda m: None)
            unembed = torch.tensor(rng.normal(size=(6, 12)), dtype=torch.float32)
            results = run_claims(tmp, data, repope, config, unembed, {"yes": {1, 2}, "no": {4}}, (1, 4), "yes",
                                 log=lambda m: None)
            for bench in ("pope", "dashb"):
                for claim in ("C1", "C2", "C3"):
                    self.assertIn(results[bench][claim]["decision"]["verdict"],
                                  ("DIAGNOSTIC", "NON-DIAGNOSTIC", "SUPPORTED", "NOT SUPPORTED"))
            c2 = results["dashb"]["C2"]
            self.assertGreater(c2["probe_auroc"], c2["output_auroc"])
            self.assertGreater(c2["swap_selectivity"], 5.0)
            for bench in ("pope", "dashb"):
                rb = results[bench]["readback"]
                self.assertIn(rb["decision"]["verdict"], ("WORKS", "DOES NOT WORK"))
                self.assertEqual(rb["n"], results[bench]["C2"]["n"])
            json.dumps(results, allow_nan=False)


class AnalysisTests(unittest.TestCase):
    def test_analysis_smoke(self):
        import json
        import tempfile
        from fcct.rb_analysis import run_analysis
        config = {"l2_grid": [1e-3, 1e-1], "window_widths": [1, 3], "betas": [0.5, 2.0], "bootstrap": 50,
                  "folds": 3, "seed": 17, "go_min_delta_auroc": 2.0}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Windows keeps memmaps locked
            tmp = Path(tmp)
            data, repope = synthetic_study(tmp)
            results = run_analysis(tmp, data, repope, areas={}, config=config, external={})
            test = results["test"]["pope"]["all"]
            self.assertGreater(test["erb_p"]["auroc"], test["output"]["auroc"] + 5)
            self.assertIn(results["go"]["decision"], ("GO", "NO-GO"))
            self.assertEqual(results["selection"]["probe_best_layer"] in (2, 3), True)
            self.assertEqual(len(results["layers"]["probe_test_auroc"]), 7)
            self.assertIn("delta_auroc_vs_output", test["erb_p"])
            # Language-prior controls trained on the same probe-train labels.
            self.assertAlmostEqual(test["object_prior"]["auroc"], 50.0, delta=8)  # object identity is uninformative here
            self.assertIn("output_plus_prior", test)
            self.assertLessEqual(test["erb_p"]["delta_auroc_vs_output"]["lo"], test["erb_p"]["delta_auroc_vs_output"]["hi"])
            self.assertEqual(results["test"]["repope"]["all"]["output"]["n"], len(repope))
            json.dumps(results, allow_nan=False)  # serialisable, no NaN
            self.assertTrue((tmp / "erb_params.npz").exists())

            # The live scorer (used during generation) reproduces the batch ERB-P scores.
            from fcct.rb_features import ShardStore
            from fcct.rb_methods import ERBScorer
            scorer = ERBScorer.load(tmp / "erb_params.npz")
            store = ShardStore(tmp / "features" / "test", data["test"], model="toy", shard=128)
            hidden = np.load(tmp / "features" / "test" / "hidden_00000.npy")
            margins = store.load_margins()
            batch_scores = np.load(tmp / "test_scores.npz")["erb_p"]
            for row in (0, 5, 77):
                self.assertAlmostEqual(scorer.score(hidden[row], margins[row]), batch_scores[row], places=3)


if __name__ == "__main__":
    unittest.main()
