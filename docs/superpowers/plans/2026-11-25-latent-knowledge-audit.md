# Latent-Knowledge Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Re-implement the C1–C3 latent-knowledge measurements and apply controls K1–K6 across 4 VLMs, on POPE/RePOPE and DASH-B.

**Architecture:**
- A generic HF backend (`vlm.py`), DASH-B data, a claims module (`rb_claims.py`) and one driver
  (`readback_claims.py`).
- It reuses the phase-1 feature stores, probes and metrics.

**Tech Stack:** torch 2.7, transformers 4.57.6, bitsandbytes 0.50.2 (int8), pyarrow 26, unittest.

**Spec:** `docs/superpowers/specs/2026-11-25-latent-knowledge-audit-design.md`

## Global Constraints

- Do not edit `src/fcct/rb_features.py` (hashed into feature stores), `study.py`, `llava.py`, `qwen.py`, `core.py` or `io.py`.
- Thresholds, L2 and layers are selected on dev only. Test and DASH-B are evaluated once.
- Bootstrap: 2,000 resamples, clustered by image, seed 17. Control-task seeds: 17, 18, 19.
- DASH-B prompt is used verbatim. POPE-style prompts use the suffix `" Please answer this question with one word."`.
- Tests: `.venv/Scripts/python.exe -m unittest tests.test_readback -v`.

## Review Focus

- An int8 `lm_head` would make the logit lens invalid. Assert `lm_head.weight` is a float tensor, and that the
  final-layer lens argmax equals the model's top token (≥ 99%).
- Every case/space variant of yes/no must be in the answer sets, including tokens with a leading-space marker.
  Test with a stub tokenizer.
- DASH-B images decode to RGB and their sha256 is recorded. A corrupt image must fail loudly.
- Control-task labels must be a function of the object only, and identical across splits. Test this.
- Correctness targets must use the greedy decision (m > 0) and the stated label set, and must exclude
  RePOPE-removed items. Test this.

---

### Task 1: `GenericVLM` and registry (`src/fcct/vlm.py`)

- Interface: `GenericVLM(cfg)` exposes `.model`, `.processor`, `.layers`, `.yes_ids`, `.no_ids`, `.dtype`,
  `.prepare(image, text) -> batch`, `.logits(batch) -> [V] float32`, and `.name`.
- `load_backend(key, study) -> backend`.
- `MODELS` registry with keys llava, qwen, qwen7b, internvl. Each entry holds the snapshot repo/revision,
  precision and paper window.
- Tests:
  - `test_registry_keys_and_windows`
  - `test_generic_answer_ids_use_answer_token_sets` (stub tokenizer)

### Task 2: DASH-B data (`rb_data.dashb_rows`, `scripts/readback_dashb.py`)

- `dashb_rows(parquet_paths, image_dir) -> rows`. Each row: `sample_id` "dashb-{question_id}", `image`,
  `image_sha256`, `object`, `label`, `split` "dashb", `question` (verbatim), `image_id` (img_id).
- Test: `test_dashb_rows_from_tiny_parquet` (writes a 2-row parquet with PNG bytes).

### Task 3: Extraction for the new models and DASH-B (`scripts/readback_extract.py`)

- Use `vlm.load_backend`. Add the `dashb` split with the verbatim prompt.
- Skip the cross-check when no rethink reference exists.
- The lens tolerance follows the dtype; int8 uses the compute dtype of `lm_head`.
- Smoke `--limit 20` (new flag, separate output root) for qwen7b and internvl. Then run the full extraction.

### Task 4: Claims module (`src/fcct/rb_claims.py`) and driver (`scripts/readback_claims.py`)

- `control_task_labels(objects, seed) -> np.ndarray[bool]`.
- `correctness_targets(margin, labels) -> bool[]`.
- `selectivity(task_auroc, control_auroc)`.
- `decide_c1(stats)`, `decide_c2(stats)`, `decide_c3(stats)` implementing the spec rules exactly.
- The driver runs, per model:
  - C1 on POPE (paper window) and DASH-B errors;
  - C2 per-layer probes plus K3/K5/K6 on POPE (RePOPE) and DASH-B;
  - C3 correctness probes plus K3/K5/K6.
- Writes `claims.json` and `claims.md`.
- Tests:
  - `test_control_labels_depend_only_on_object`
  - `test_correctness_excludes_removed`
  - `test_decisions_follow_spec` (boundary values)
  - `test_claims_smoke` (synthetic stores)

### Task 5: Phase-1 analysis and diagnosis for the new models; docs; final review
