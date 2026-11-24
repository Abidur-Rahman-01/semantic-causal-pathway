# Evidence Read-Back Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure where VLMs lose object-presence evidence between their mid layers and their yes/no answer, and test whether reading that evidence back raises the answer's own AUROC, on POPE and RePOPE.

**Architecture:** Four focused modules under `src/fcct/`:
- `rb_metrics` (threshold-free and calibration metrics, clustered bootstrap);
- `rb_methods` (logistic probes, out-of-fold logits, the two ERB scorers);
- `rb_data` (probe-train questions, RePOPE join, object areas);
- `rb_features` (last-token residual capture, logit lens).

Four scripts drive data, extraction, analysis and the generation check. Nothing in the existing `study.py`, `llava.py`, `qwen.py`, `core.py` or `io.py` changes.

**Tech Stack:** Python 3, torch 2.7 (CUDA), transformers 4.57.6, numpy, matplotlib. No new dependencies. Tests use `unittest`, as the repo already does.

**Spec:** `docs/superpowers/specs/2026-11-24-evidence-readback-design.md`

## Global Constraints

- Python: `.venv/Scripts/python.exe`. Run tests with `.venv/Scripts/python.exe -m unittest tests.test_readback -v`.
- Do not edit `src/fcct/{study,llava,qwen,core,io}.py`. The Qwen resume signature hashes them.
- Splits:
  - probe-train: 1,500 new COCO val2014 images, seed 23, 3 positives per image.
  - dev: `data/fcct/val.jsonl`.
  - test: `data/fcct/pope.jsonl`.
  - The image sets must be pairwise disjoint (assert this).
- Prompt suffix: `" Please answer this question with one word."`, identical to `configs/rethink.json`.
- RePOPE is pinned at commit `bcf22e5690d587cce34e1728af3efdcfaf747d29`. Record the sha256 of every downloaded file.
- Every selection (layer, window, β, L2, τ, Platt) uses dev only. Test is evaluated once.
- Bootstrap: 2,000 resamples, clustered by `image_id`, seed 17.
- ECE uses 15 equal-width bins after Platt scaling fitted on dev.
- Outputs go to `outputs/readback/<model>/`. Features are float16 `.npy` shards, readable with `mmap_mode="r"`.

## Review Focus

- Ties in scores (many identical margins at saturation): AUROC must use average ranks. Test with all-equal scores, which must give 0.5.
- A POPE question that RePOPE dropped (ambiguous) must be excluded from RePOPE metrics, not relabelled. Test with a fixture that drops one id.
- An extraction interrupted mid-shard must resume without duplicates. Test `pending_shards` on a partially written directory.
- The last-layer logit-lens margin must reproduce the model's margin. Extraction asserts |Δ| < 0.05 on every row, so fp16 drift is caught.
- A single-class bootstrap resample would make AUROC undefined. The bootstrap must redraw such resamples. Test with a tiny, unbalanced cluster set.

---

### Task 1: Metrics (`rb_metrics`)

**Files:** Create `src/fcct/rb_metrics.py`. Test in `tests/test_readback.py`.

**Interfaces (produces):**
- `auroc(scores: np.ndarray, labels: np.ndarray) -> float`. Labels are bool. Mann–Whitney with average ranks.
- `best_threshold(scores, labels) -> float`. Maximises accuracy over midpoints of the sorted unique scores. Ties go to the threshold closest to 0.
- `threshold_for_yes_ratio(scores, ratio: float) -> float`.
- `binary_summary(scores, labels, tau) -> dict`. Keys: accuracy, f1, precision, recall, yes_ratio, tp, fp, tn, fn, n. Values in percent where applicable.
- `platt_fit(scores, labels) -> tuple[float, float]` and `platt_apply(scores, ab) -> probs`.
- `ece(probs, labels, bins=15) -> float` and `brier(probs, labels) -> float`.
- `cluster_bootstrap(stat: Callable[[np.ndarray], float], groups: np.ndarray, n=2000, seed=17) -> dict(mean, lo, hi)`. `stat` receives a row-index array. Resamples where `stat` raises `ValueError` are redrawn.

- [ ] Tests:
  - `test_auroc_matches_bruteforce`: random data, compared against a pairwise brute-force count.
  - `test_auroc_ties_half`
  - `test_best_threshold_separable`: accuracy 100.
  - `test_threshold_for_yes_ratio`: exact ratio on distinct scores.
  - `test_ece_perfect_zero`
  - `test_bootstrap_deterministic_and_redraws`
- [ ] Implement, then run until the tests pass.

### Task 2: Probes and ERB scorers (`rb_methods`)

**Files:** Create `src/fcct/rb_methods.py`.

**Interfaces (produces):**
- `class Logistic`: `fit(X, y, l2: float, max_iter=300) -> self`, `decision(X) -> np.ndarray`. It standardises with the train mean and std (std floored at 1e-6), uses torch LBFGS in float32 on CUDA when available, and penalises L2 on the weights only.
- `oof_decisions(X, y, groups, l2, folds=5, seed=17) -> np.ndarray`. Folds are made by group (image), so no row is scored by a model that saw its own image.
- `erb_ll(margins: np.ndarray[n, L+1], window: list[int], beta: float) -> np.ndarray`: `margins[:, -1] + beta * margins[:, window].mean(1)`.
- `stack_features(margin_out, probe_logits: dict[int, np.ndarray], window) -> np.ndarray`: the columns are `[margin_out, probe_l for l in window]`.

- [ ] Tests:
  - `test_logistic_recovers_planted_direction`: AUROC > 0.95 on held-out data.
  - `test_oof_never_sees_own_group`: a monkeypatched fit records its train groups, and each fold's train groups must exclude that fold's groups.
  - `test_erb_ll_beta_zero_is_output`
- [ ] Implement, then run until the tests pass.

### Task 3: Data (`rb_data` and `scripts/readback_data.py`)

**Files:** Create `src/fcct/rb_data.py` and `scripts/readback_data.py`.

**Interfaces (produces):**
- `coco_index(instances: dict) -> dict`. Keys:
  - `names`: cat_id -> name;
  - `present`: image_id -> set of cat_ids (non-crowd, positive boxes);
  - `areas`: (image_id, cat_id) -> summed bbox area / image area;
  - `sizes`: image_id -> (w, h).
- `pope_style_questions(image_ids, index, pool_exclude: set, positives: int, seed: int) -> list[dict]`. The row schema equals `val.jsonl`. The same negative rules apply: random, popular (frequency), and adversarial (co-occurrence), cycling over the positives. Statistics come from COCO images not in `pool_exclude`.
- `join_repope(pope_rows, repope_files: dict[split, path]) -> dict[sample_id, "yes"|"no"]`. It matches on `(split, question_id)`, asserts the question text is equal, and leaves dropped ids out of the dict.
- `object_area(rows, index) -> dict[sample_id, float]`, for positives only.
- Script: choose 1,500 image ids with `random.Random(23)` from COCO val2014 images that have at least 3 categories and are not in the POPE or trace sets. Then:
  - download each image to `data/fcct/images/` (the URL pattern from `src/fcct/data.py`), verifying it opens with PIL;
  - write `data/fcct/probe_train.jsonl`;
  - download RePOPE to `data/fcct/sources/repope/`;
  - write `data/fcct/readback_card.json` with counts, disjointness, the sha256 of every file, and the RePOPE commit.

- [ ] Tests:
  - `test_questions_balanced_and_disjoint`, on a synthetic index.
  - `test_join_repope_drops_and_relabels`, on a fixture.
  - `test_object_area_fraction`
- [ ] Implement, run the tests, then run the script. Expected: about 9,000 probe-train rows, 3 splits joined, and RePOPE n per split equal to the file line counts.

### Task 4: Features (`rb_features` and `scripts/readback_extract.py`)

**Files:** Create `src/fcct/rb_features.py` and `scripts/readback_extract.py`.

**Interfaces (produces):**
- `capture_last_token(backend, batch) -> tuple[np.ndarray[L+1, D] float16, float margin]`. A pre-hook on `layers[0]` captures the input; forward hooks capture each layer's output, at position −1. One forward pass via `backend.model(**batch, use_cache=False, logits_to_keep=1)`. The margin is `LSE(z[yes_ids]) − LSE(z[no_ids])`.
- `export_head(backend) -> dict`: `norm_weight [D]`, `eps`, `w_yes [k, D]`, `w_no [k, D]`, all float32 numpy.
- `lens_margins(H: np.ndarray[n, L+1, D], head) -> np.ndarray[n, L+1]`: RMSNorm in float32, then LSE(yes) − LSE(no).
- `ShardStore(dir, rows, shard=500)` with `pending_shards() -> list[int]`, `write(i, hidden, margins)` (atomic: write to `.tmp`, then rename), and `load_layer(l) -> np.ndarray[n, D]` (mmap). `meta.json` holds a fingerprint of the row ids, the model key, and the sha256 of `rb_features.py`, and refuses a mismatch.
- Script: `--model llava|qwen --splits probe_train dev test`. It loads the backend via `scripts/rethink.py:load_backend`, writes `outputs/readback/<model>/features/<split>/`, and saves `head.npz`. For each shard it asserts that the last-layer lens margin matches the captured margin within 0.05. Afterwards it cross-checks that the test margins match `outputs/rethink/<model>/scores/regular.jsonl` within 0.05.

- [ ] Tests:
  - `test_lens_reproduces_final_margin_toy`: a toy RMSNorm plus head.
  - `test_shardstore_resume`
  - `test_capture_hooks_toy`: a stack of nn.Linear layers with a fake backend.
- [ ] Implement, then run the tests.
- [ ] Run LLaVA extraction for the 3 splits on the GPU. This runs in the background, so check the log.

### Task 5: Analysis (`scripts/readback_analysis.py`) and the go/no-go

**Files:** Create `scripts/readback_analysis.py` and `configs/readback.json`.

**Config:**
- L2 grid `[1e-4, 1e-3, 1e-2, 1e-1, 1]`, as λ on the mean loss.
- Window widths `[1, 3, 5]`.
- β grid `[0.25, 0.5, 1, 2, 4, 8]`.
- Bootstrap 2,000.

**Steps in the script (per model):**
- Per layer:
  - logit-lens AUROC on dev and test;
  - a probe per (layer, L2) fitted on probe-train;
  - dev AUROC selects L2 per layer;
  - test AUROC is computed for the layer curve.
- Methods:
  - output;
  - output + dev τ;
  - best lens layer (by dev);
  - best probe (by dev);
  - ERB-LL (window and β by dev);
  - ERB-P (window by dev, stacker fitted on probe-train out-of-fold probe logits plus the margin);
  - plus the existing rethink score files (IRI, C-IRI, VCD, uniform IRI) when present.
- Metrics per method, per split (random, popular, adversarial, all), per label set (POPE, RePOPE):
  - AUROC;
  - `binary_summary` at dev τ;
  - matched-yes-ratio accuracy;
  - oracle accuracy;
  - ECE and Brier;
  - paired ΔAUROC and Δaccuracy versus output, with bootstrap CIs;
  - McNemar.
- FN analysis:
  - FN items of output at dev τ;
  - the share that ERB flips to correct, and the FPs it introduces;
  - the area-quintile FN rate and recovery;
  - the lens sign-flip layer histogram for FN versus TP.
- Write `outputs/readback/<model>/results.json`, `outputs/readback/tables.md`, and `outputs/readback/figures/*.png`.
- Print `GO` or `NO-GO` using the spec's rule: adversarial ΔAUROC ≥ 2.0 with CI lower bound > 0, on both POPE and RePOPE.

- [ ] A test `test_analysis_smoke` runs the analysis functions on synthetic shards (no GPU).
- [ ] Run on LLaVA and record the decision.

### Task 6: Qwen

- [ ] Resume `scripts/rethink.py --models qwen` in the background until `STUDY_COMPLETE`. If it stops, inspect the log.
- [ ] Run `readback_extract.py --model qwen`, then the analysis.

### Task 7: Generation check (`scripts/readback_generate.py`)

- [ ] For the first 500 test questions, run greedy generation with a logits processor that adds `(s_ERB − m_L)` to the first-token yes logits. Assert that the parsed answers agree with the score decisions at least 99.5% of the time. Write `outputs/readback/<model>/generation_check.json`.

### Task 8: Report

- [ ] Update `outputs/readback/tables.md` and the figures, and add a short `docs/readback.md` (protocol, results, limitations). Commit.
