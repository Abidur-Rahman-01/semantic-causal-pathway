"""Tests for the omission-flow study (geometry, prefix capture bookkeeping, MIL probe, analysis).

    .venv/Scripts/python.exe -m unittest tests.test_omission -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".venv/hf_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from PIL import Image, ImageDraw

from fcct import om_views as V


@lru_cache(maxsize=None)
def processor(model):
    from transformers import AutoProcessor
    from fcct.vlm import MODELS
    cfg = MODELS[model]
    return AutoProcessor.from_pretrained(cfg["repo"], revision=cfg["revision"], local_files_only=True)


def rendered(size, box):
    image = Image.new("RGB", size, (0, 0, 0))
    x, y, w, h = box
    ImageDraw.Draw(image).rectangle((x, y, x + w - 1, y + h - 1), fill=(255, 255, 255))
    return image


def white_cells(pixel_values, image_processor, cell):
    """Boolean token grids of a rendered white box, recovered from normalised pixel values."""
    mean = np.asarray(image_processor.image_mean)[:, None, None]
    std = np.asarray(image_processor.image_std)[:, None, None]
    out = []
    for tile in np.asarray(pixel_values, dtype=np.float64):
        rgb = tile * std + mean
        white = rgb.mean(0) > 0.5
        out.append(V._cells(white, cell))
    return out


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return (a & b).sum() / max(1, (a | b).sum())


class GeometryTest(unittest.TestCase):
    def test_llava_centre_crop_hides_edge_objects(self):
        p = processor("llava").image_processor
        edge = [[0, 100, 40, 80]]  # left 40 px of a 640-px-wide image: outside the 336 centre crop
        base = V.coverage("llava", "base", (640, 480), edge, p)
        pad = V.coverage("llava", "pad", (640, 480), edge, p)
        self.assertEqual(base["visible"], 0.0)
        self.assertEqual(base["tokens"], 0)
        self.assertEqual(pad["visible"], 1.0)
        self.assertGreater(pad["tokens"], 0)
        centre = V.coverage("llava", "base", (640, 480), [[300, 200, 40, 40]], p)
        self.assertEqual(centre["visible"], 1.0)

    def test_llava_occupancy_matches_processor(self):
        p = processor("llava").image_processor
        for config in ("base", "pad"):
            for size, box in (((640, 480), (200, 100, 150, 120)), ((480, 640), (30, 400, 300, 90))):
                view, kwargs = V.passes("llava", config, rendered(size, box))[0]
                pixels = np.asarray(p(images=view, return_tensors="pt")["pixel_values"].float())
                theirs = white_cells(pixels, p, 14)[0]
                mask_view, _ = V.passes("llava", config, V.box_mask(size, [list(box)]))[0]
                ours = V.pass_geometry("llava", mask_view, kwargs, p)["grids"][0]
                self.assertEqual(theirs.shape, (24, 24))
                self.assertGreater(iou(ours, theirs), 0.85, (config, size, box))

    def test_llava_tiles_are_five_square_passes(self):
        image = Image.new("RGB", (640, 480))
        views = V.passes("llava", "tiles", image)
        self.assertEqual(len(views), 5)
        self.assertEqual(views[0][0].size, (640, 640))
        self.assertTrue(all(v.size == (320, 320) for v, _ in views[1:]))
        self.assertEqual(V.image_tokens("llava", "tiles", (640, 480), processor("llava").image_processor), 5 * 576)

    def test_qwen_grid_matches_processor(self):
        proc = processor("qwen")
        for config in ("half", "base", "high"):
            for size in ((640, 480), (500, 375), (1024, 986)):
                view, kwargs = V.passes("qwen", config, Image.new("RGB", size, (90, 90, 90)))[0]
                out = proc.image_processor(images=[view], return_tensors="pt", **kwargs)
                t, h, w = out["image_grid_thw"][0].tolist()
                height, width = V.qwen_resized(view.size, proc.image_processor, kwargs)
                self.assertEqual((t, h, w), (1, height // 14, width // 14), (config, size))
                self.assertEqual(V.image_tokens("qwen", config, size, proc.image_processor), h * w // 4)
                self.assertLessEqual(h * w // 4, V.QWEN_TOKEN_CAP)

    def test_qwen_base_is_unchanged_native_resolution(self):
        self.assertEqual(V.passes("qwen", "base", Image.new("RGB", (640, 480)))[0][1], {})

    def test_qwen_coverage_grows_with_scale(self):
        p = processor("qwen").image_processor
        box = [[100, 100, 100, 80]]
        tokens = [V.coverage("qwen", c, (640, 480), box, p)["tokens"] for c in ("half", "base", "high")]
        self.assertLess(tokens[0], tokens[1])
        self.assertLess(tokens[1], tokens[2])

    def test_internvl_tiles_match_processor(self):
        proc = processor("internvl")
        for config in ("low", "base"):
            for size, box in (((640, 427), (120, 90, 200, 150)), ((450, 300), (10, 10, 300, 200)),
                              ((1024, 986), (500, 400, 300, 300))):
                image = rendered(size, box)
                view, kwargs = V.passes("internvl", config, image)[0]
                pixels = proc.image_processor(images=[view], return_tensors="pt", **kwargs)["pixel_values"].float().numpy()
                theirs = white_cells(pixels, proc.image_processor, V.INTERNVL_CELL)
                mask_view, _ = V.passes("internvl", config, V.box_mask(size, [list(box)]))[0]
                ours = V.pass_geometry("internvl", mask_view, kwargs, proc.image_processor)["grids"]
                self.assertEqual(len(ours), len(theirs), (config, size))
                self.assertEqual(V.image_tokens("internvl", config, size, proc.image_processor), 256 * len(theirs))
                both = np.concatenate([g.ravel() for g in ours]), np.concatenate([g.ravel() for g in theirs])
                self.assertGreater(iou(*both), 0.85, (config, size))

    def test_internvl_default_processor_tiles(self):
        """The processor default enables tiling: earlier InternVL results are the 'base' (tiled) config."""
        proc = processor("internvl")
        prompt = "<|im_start|>user\n<IMG_CONTEXT>\nIs there a cat?<|im_end|>\n<|im_start|>assistant\n"
        default = proc(text=[prompt], images=[Image.new("RGB", (640, 427))], return_tensors="pt")
        self.assertEqual(default["pixel_values"].shape[0], 7)
        self.assertEqual(V.image_tokens("internvl", "base", (640, 427), proc.image_processor), 7 * 256)

    def test_invalid_boxes_rejected(self):
        with self.assertRaises(ValueError):
            V.box_mask((10, 10), [[0, 0, 0, 5]])


class ProbeTest(unittest.TestCase):
    def test_pool_matches_naive(self):
        import torch
        from fcct.om_probe import pool
        rng = np.random.default_rng(0)
        scores = torch.as_tensor(rng.normal(size=(9, 2)) * 3, dtype=torch.float32)
        segment = torch.as_tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
        for tau in (None, 0.25, 1.0, 4.0):
            out = pool(scores, segment, 3, tau).numpy()
            for g in range(3):
                block = scores.numpy()[segment.numpy() == g]
                expect = block.mean(0) if tau is None else tau * np.log(np.exp(block / tau).mean(0))
                np.testing.assert_allclose(out[g], expect, rtol=1e-5, atol=1e-5)

    def test_mil_recovers_sparse_planted_signal(self):
        from fcct.om_probe import MILProbe, TokenSet
        from fcct.rb_metrics import auroc
        rng = np.random.default_rng(1)
        n_img, n_tok, dim, n_cat = 300, 40, 12, 3
        directions = rng.normal(size=(n_cat, dim))
        present = rng.random((n_img, n_cat)) < 0.5
        tokens = rng.normal(size=(n_img, n_tok, dim))
        for i in range(n_img):
            for c in range(n_cat):
                if present[i, c]:
                    tokens[i, rng.integers(n_tok), :] += 2.5 * directions[c]  # one token carries the object
        offsets = np.arange(n_img + 1) * n_tok
        image, category = np.repeat(np.arange(n_img), n_cat), np.tile(np.arange(n_cat), n_img)
        y = present.ravel()
        train, test = np.arange(n_img) < 200, np.arange(n_img) >= 200
        data = TokenSet(tokens.reshape(-1, dim), offsets, chunk_tokens=1000)
        rows_train, rows_test = train[image], test[image]
        results = {}
        for tau in (None, 0.25):
            probe = MILProbe(n_cat, tau, 1e-3).fit(data, image[rows_train], category[rows_train], y[rows_train])
            results[tau] = auroc(probe.decision(data, image[rows_test], category[rows_test]), y[rows_test])
        self.assertGreater(results[0.25], 0.9)
        self.assertGreater(results[0.25], results[None])

    def test_explicit_gradient_matches_autograd(self):
        """The memory-light fit equals plain autograd through the standardised tokens (blocks exercised)."""
        import torch
        from fcct import om_probe
        from fcct.om_probe import MILProbe, TokenSet, pool
        rng = np.random.default_rng(2)
        n_img, dim, n_cat = 40, 6, 3
        counts = rng.integers(3, 9, size=n_img)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        tokens = (rng.normal(size=(offsets[-1], dim)) * 2 + 0.5).astype(np.float16)
        image, category = np.repeat(np.arange(n_img), n_cat), np.tile(np.arange(n_cat), n_img)
        y = rng.random(len(image)) < 0.4
        old_block, old_device = om_probe.BLOCK, om_probe._device
        om_probe.BLOCK = 7
        om_probe._device = lambda: torch.device("cpu")  # same device as the reference: compare the maths only
        try:
            for tau in (None, 0.25):
                data = TokenSet(tokens, offsets, chunk_tokens=50)
                mean, std = data.moments(torch.device("cpu"))
                ref_x = torch.as_tensor(tokens.astype(np.float64)).float()
                np.testing.assert_allclose(mean.numpy(), ref_x.mean(0).numpy(), rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(std.numpy(), ref_x.std(0, unbiased=False).numpy(), rtol=1e-4, atol=1e-5)
                probe = MILProbe(n_cat, tau, 1e-2).fit(data, image, category, y, max_iter=8)
                # reference: same objective, autograd through the whole standardised matrix, one chunk
                W = torch.zeros(n_cat, dim, requires_grad=True)
                b = torch.zeros(n_cat, requires_grad=True)
                z = (ref_x - mean.cpu()) / std.cpu()
                segment = torch.as_tensor(np.repeat(np.arange(n_img), counts))
                target = torch.as_tensor(y, dtype=torch.float32)
                opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=8, tolerance_grad=1e-6, tolerance_change=1e-9,
                                        history_size=20, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    logits = pool(z @ W.T, segment, n_img, tau)[torch.as_tensor(image), torch.as_tensor(category)]
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits + b[torch.as_tensor(category)], target, reduction="mean") + 1e-2 * (W * W).sum()
                    loss.backward()
                    return loss
                opt.step(closure)
                np.testing.assert_allclose(probe.W.cpu().numpy(), W.detach().numpy(), rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(probe.b.cpu().numpy(), b.detach().numpy(), rtol=1e-4, atol=1e-5)
        finally:
            om_probe.BLOCK, om_probe._device = old_block, old_device

    def test_tokenset_saturates_fp16_inf_and_rejects_nan(self):
        from fcct.om_probe import FP16_MAX, TokenSet
        tokens = np.ones((5, 3), dtype=np.float16)
        tokens[1, 2], tokens[4, 0] = np.inf, -np.inf
        data = TokenSet(tokens, np.array([0, 2, 5]))
        self.assertEqual(data.n_saturated, 2)
        self.assertEqual(float(data.tokens[1, 2]), FP16_MAX)
        self.assertEqual(float(data.tokens[4, 0]), -FP16_MAX)
        tokens[0, 0] = np.nan
        with self.assertRaises(ValueError):
            TokenSet(tokens, np.array([0, 2, 5]))

    def test_tokenset_rejects_empty_images(self):
        from fcct.om_probe import TokenSet
        with self.assertRaises(ValueError):
            TokenSet(np.zeros((4, 2)), np.array([0, 2, 2, 4]))


class StoreTest(unittest.TestCase):
    def test_ragged_store_roundtrip_and_meta_guard(self):
        from fcct.om_capture import RaggedStore
        rows = [{"sample_id": f"q{i}", "image": f"img{i // 2}", "image_id": i // 2} for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            store = RaggedStore(Path(tmp), rows, model="m", config="c", stages=["E"], n_pass=2, chunk=2)
            self.assertEqual(store.count, 2)
            for i in store.pending():
                images = store.images_of(i)
                q = np.array([j for p in images for j in p["questions"]])
                parts = [np.full((3 + k, 4), float(p["image_id"])) for k, p in enumerate(images)]
                store.write(i, np.stack([q, -q], 1).astype(float), q, np.array([len(x) for x in parts]), {"E": parts})
            self.assertEqual(store.pending(), [])
            margins = store.load_margins()
            np.testing.assert_array_equal(margins[:, 0], np.arange(6))
            tokens, offsets = store.load_stage("E")
            self.assertEqual(len(offsets), 4)
            np.testing.assert_array_equal(tokens[offsets[2]:offsets[3], 0], 2.0)
            with self.assertRaises(ValueError):
                RaggedStore(Path(tmp), rows[:4], model="m", config="c", stages=["E"], n_pass=2, chunk=2)
            # Read-only access ignores the code hash but still checks every data field.
            import json as _json
            meta = _json.loads((Path(tmp) / "meta.json").read_text())
            meta["code_sha256"] = {"om_capture.py": "older"}
            (Path(tmp) / "meta.json").write_text(_json.dumps(meta))
            with self.assertRaises(ValueError):
                RaggedStore(Path(tmp), rows, model="m", config="c", stages=["E"], n_pass=2, chunk=2)
            reader = RaggedStore(Path(tmp), rows, model="m", config="c", stages=["E"], n_pass=2, chunk=2, readonly=True)
            self.assertEqual(reader.load_margins().shape, (6, 2))
            with self.assertRaises(ValueError):
                RaggedStore(Path(tmp), rows, model="m", config="other", stages=["E"], n_pass=2, chunk=2, readonly=True)


class AnalysisTest(unittest.TestCase):
    def test_chi2_sf_closed_forms(self):
        from math import erfc, exp, sqrt
        from fcct.om_analysis import chi2_sf
        for x in (0.1, 1.0, 3.0, 10.0, 40.0):
            self.assertAlmostEqual(chi2_sf(x, 2), exp(-x / 2), places=10)
            self.assertAlmostEqual(chi2_sf(x, 1), erfc(sqrt(x / 2)), places=8)
        self.assertAlmostEqual(chi2_sf(5.991464547, 2), 0.05, places=6)

    def test_logistic_recovers_coefficients(self):
        from fcct.om_analysis import logistic_fit
        rng = np.random.default_rng(3)
        x = rng.normal(size=20000)
        y = rng.random(20000) < 1 / (1 + np.exp(-(0.5 - 1.5 * x)))
        coef = logistic_fit(np.stack([np.ones_like(x), x], 1), y)["coef"]
        np.testing.assert_allclose(coef, [0.5, -1.5], atol=0.06)

    def test_universality_detects_different_slopes(self):
        from fcct.om_analysis import universality
        rng = np.random.default_rng(4)
        def draw(slope):
            x = rng.uniform(0, 8, 4000)
            return x, rng.random(4000) < 1 / (1 + np.exp(-(2 + slope * x)))
        same = universality({"a": draw(-1.0), "b": draw(-1.0)})
        diff = universality({"a": draw(-1.0), "b": draw(-0.3)})
        self.assertGreater(same["lrt_vs_shared"]["p"], 0.001)
        self.assertLess(diff["lrt_vs_shared"]["p"], 1e-6)

    def test_threshold_at_fpr(self):
        from fcct.om_analysis import threshold_at_fpr
        scores = np.arange(100, dtype=float)
        negatives = np.ones(100, bool)
        t = threshold_at_fpr(scores, negatives, 0.1)
        self.assertEqual(int((scores > t).sum()), 10)

    def test_ebr_rate_zero_is_the_cheap_ranking(self):
        from fcct.om_analysis import ebr_apply, ebr_fit
        from fcct.rb_metrics import auroc
        rng = np.random.default_rng(5)
        y = rng.random(600) < 0.5
        m0 = y * 1.0 + rng.normal(size=600)
        rich = (y * 2.0 + rng.normal(size=600))[:, None]
        params = ebr_fit(m0, rich, y, np.full(600, 100), np.full(600, 400), budget=1.0)
        self.assertEqual(params["rate_dev"], 0.0)  # budget 1.0 allows no escalation
        scores, escalated = ebr_apply(params, m0, rich)
        self.assertFalse(escalated.any())
        self.assertAlmostEqual(auroc(scores, y), auroc(m0, y), places=12)
        generous = ebr_fit(m0, rich, y, np.full(600, 100), np.full(600, 400), budget=5.0)
        self.assertGreater(generous["rate_dev"], 0.0)
        self.assertGreater(max(g["dev_auroc"] for g in generous["grid"]), 100 * auroc(m0, y))

    def test_unique_first(self):
        from fcct.om_analysis import unique_first
        np.testing.assert_array_equal(unique_first(["a", "b", "a", "c", "b"]), [1, 1, 0, 1, 0])


class ChairTest(unittest.TestCase):
    def setUp(self):
        from fcct.om_chair import CHAIR
        self.chair = CHAIR(ROOT / "data/fcct/sources/chair_dl/synonyms.txt")

    def test_plurals_of_vocabulary_map_back(self):
        from fcct.om_chair import singularize
        cases = {"stoves": "stove", "tvs": "tv", "knives": "knife", "benches": "bench", "buses": "bus", "men": "man",
                 "women": "woman", "children": "child", "puppies": "puppy", "skis": "ski", "giraffes": "giraffe",
                 "sandwiches": "sandwich", "couches": "couch", "doughnuts": "doughnut", "scissors": "scissors",
                 "sheep": "sheep", "oranges": "orange", "glasses": "glass", "motorcycles": "motorcycle", "cattle": "cattle"}
        for plural, singular in cases.items():
            self.assertEqual(singularize(plural), singular, plural)

    def test_double_words_and_rules(self):
        words, nodes = self.chair.caption_to_words("A baby elephant next to two hot dogs and a toilet seat.")
        self.assertIn("elephant", nodes)
        self.assertIn("hot dog", nodes)
        self.assertNotIn("person", nodes)  # 'baby elephant' must not fire 'person'
        self.assertNotIn("chair", nodes)   # 'seat' beside 'toilet' must not fire 'chair'
        self.assertIn("toilet", nodes)

    def test_scoring(self):
        gt = {1: {"dog", "person"}}
        out = self.chair.score({1: "A man walks his dog past a red car."}, gt)
        self.assertEqual(out["per_image"][1]["hallucinated"], ["car"])
        self.assertAlmostEqual(out["CHAIR_i"], 100 / 3)
        self.assertEqual(out["CHAIR_s"], 100.0)


if __name__ == "__main__":
    unittest.main()
