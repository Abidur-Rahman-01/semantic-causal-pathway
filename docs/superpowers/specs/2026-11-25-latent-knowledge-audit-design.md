# Do VLMs Know More Than They Say? A selectivity audit of latent-knowledge claims — design

Date: 2026-11-25. Target: EMNLP 2027, Interpretability & Analysis track. This supersedes the method framing of
`2026-11-24-evidence-readback-design.md` and reuses its pipeline. The literature basis is the Consensus
cross-check of 2026-11-25.

## Intent

A 2026 wave of papers claims that VLMs internally encode the right answer but fail to say it:

- Seeing but Not Believing (ICLR'26)
- Arbitration Failure
- Diagnosing Visual Ignorance
- Encoded but Disconnected
- The Count Is There
- Where Reliability Lives
- HALP

The claims rest on three kinds of measurement:

- **C1:** logit-lens "the answer is encoded somewhere in the middle layers".
- **C2:** a linear probe decodes object presence better than the output does.
- **C3:** a probe on hidden states predicts when the model is wrong (AUROC around 0.95).

Text-NLP showed long ago that decodability alone proves little without a control: Hewitt & Liang, EMNLP'19;
Ravichander et al., EACL'21. Nobody has applied such controls to these multimodal claims.

**Research question.** When each published measurement is held to selectivity, label-validity and prior controls,
does any "knows but doesn't say" gap remain on object existence? And what are the errors that remain?

Phase-1 evidence (`docs/readback.md`) already shows:

- C1 on LLaVA is non-diagnostic: it fires more for the wrong answer, −9.3 [−14.5, −3.9].
- C2's gap is under 0.6 AUROC (LLaVA) or absent (Qwen-3B) on corrected labels.
- Real misses are small objects.

## Goals

1. Re-implement C1, C2 and C3 faithfully, then apply the control battery K1–K6 to every model and benchmark.
2. Cover the model set of the claims under audit: LLaVA-1.5-7B, Qwen2.5-VL-7B and InternVL3-8B, plus our
   Qwen2.5-VL-3B.
3. Use two label sources: POPE with RePOPE corrections, and DASH-B (human-verified, and balanced within each object
   so it is prior-free by construction).
4. Fix the decision rules before running, report every result with image-clustered 95% CIs, and evaluate test
   once.

## Non-goals and anti-goals

- No new mitigation method is claimed. Phase-1 ERB is reported as a negative result.
- No claim beyond object existence. Counting ("The Count Is There") reports causal steering gains, so it is
  out of scope.
- No selection on test data.
- No silent changes to the phase-1 modules hashed into feature stores (`rb_features.py`) or rethink signatures.

## Control battery (K)

| | Control | Applies to | Operationalisation |
|---|---|---|---|
| K1 | **Selectivity / wrong-answer null** | C1 | the same test run for the model's own wrong answer, on the same errors |
| K2 | **Label validity** | C1–C3 | evaluate on RePOPE-corrected and DASH-B labels; split POPE errors into true / label-error / ambiguous |
| K3 | **Object-prior baseline** | C2, C3 | logistic regression on object identity, trained on the same labels (on DASH-B, AUROC = 50 by design) |
| K4 | **Threshold-free, calibrated readout** | C1–C3 | AUROC; thresholds chosen on dev only; matched yes-ratio |
| K5 | **Image-swap control** (multimodal analogue of Hewitt & Liang control tasks) | C2, C3 | the same question asked about a different, randomly assigned image (derangement, seed 17), with the original label kept; selectivity = AUROC(real image) − AUROC(swapped image) for the same trained probe |

*Amendment 2026-11-25, before any C2/C3 result:* a per-object random-label control task cannot discriminate here. The last-token state always encodes the queried object, so every linear probe solves that control, and selectivity would be about 0 by construction. The image swap isolates the signal that comes from the image.
| K6 | **Output-confidence baseline** | C2, C3 | the model's own margin m (C2) or \|m\| (C3) |

## Claims and pre-registered decision rules

- **C1, encoded answer** (arXiv 2610.00024, exact test: full-vocabulary logit-lens argmax in the answer token set
  at any layer of the window).
  - **Non-diagnostic** if, on errors, EAS(gold) − EAS(wrong) ≤ 10 points.
  - Or, on POPE, if |EAS(POPE gold) on label errors − on true errors| ≤ 10.
  - Windows: the paper's (LLaVA L12–24, Qwen-7B L10–21, InternVL3 L6–26); depth-mapped for Qwen-3B.
- **C2, decodable beyond output.** **Supported** only if, on clean labels (RePOPE and DASH-B):
  - dev-selected probe AUROC − output AUROC ≥ 2.0 with CI > 0,
  - and probe selectivity (K5) ≥ 10 AUROC points,
  - and the gain over output + prior (K3) is still ≥ 2.0.
- **C3, error predictability.** The probe target is "the model's greedy answer is correct". **Supported** only if,
  on clean labels, probe AUROC − \|m\|-confidence AUROC ≥ 2.0 with CI > 0, and image-swap selectivity ≥ 10.

## Data

- **POPE test** (9,000 questions; RePOPE labels).
- **probe-train** (9,000) and **dev** (2,252), as in phase 1.
- **DASH-B** (2,682 human-verified questions, 70 objects, 1,341 yes / 1,341 no, exactly balanced per object).
  - Prompt: the dataset's own ("Can you see a … in this image? Please answer only with yes or no.").
  - Images are extracted from the pinned HF parquet (rev b3232236), with sha256 recorded.
  - Used as a transfer test set: probes and thresholds come from COCO probe-train and dev, never from DASH-B.

## Models

| Key | Checkpoint (pinned) | Precision | Backend |
|---|---|---|---|
| llava | llava-hf/llava-1.5-7b-hf b234b80 | fp16 | phase-1 `Llava15` |
| qwen | Qwen2.5-VL-3B 6628554 | bf16 | phase-1 `QwenVL` |
| qwen7b | Qwen2.5-VL-7B cc59489 | int8 (bitsandbytes) | new `GenericVLM` |
| internvl | InternVL3-8B-hf 259a3b6 | int8 | new `GenericVLM` |

The 7B and 8B models do not fit 16 GB in bf16, so they run in int8 (LLM.int8 keeps outlier features in fp16).
This is a stated limitation. Their POPE accuracy is sanity-checked against published numbers.

## Architecture

- **`src/fcct/vlm.py`**
  - `GenericVLM`: AutoProcessor plus AutoModelForImageTextToText, optional int8.
  - Exposes the phase-1 backend interface: `prepare`, `logits`, `layers`, `model`, `yes_ids`/`no_ids` (all
    case/space variants), `dtype`, `processor`.
  - `load_backend(key)` registry covering all four models. llava and qwen delegate to the phase-1 classes.
- **`src/fcct/rb_data.py`**
  - `dashb_rows(parquets, image_dir)`: writes images and `data/dashb/dashb.jsonl`.
- **`src/fcct/rb_claims.py`**
  - `control_task_labels(objects, seed)`.
  - `correctness_targets(margin, labels)`.
  - `probe_audit(...)`: per-layer probes for a target, plus selectivity.
  - `eas_audit(...)`: generalised phase-1 EAS.
  - `decide_c1/c2/c3(...)`.
- **`scripts/readback_extract.py`** (modified)
  - Uses `vlm.load_backend`.
  - Adds a `dashb` split with the per-split prompt policy: DASH-B question verbatim; POPE-style splits keep the
    suffix.
  - The rethink cross-check runs only where reference scores exist.
- **`scripts/readback_claims.py`**: runs C1–C3 × K1–K6 per model and benchmark; writes
  `outputs/readback/claims.json` and `outputs/readback/claims.md`.
- **Unchanged:** `rb_features.py`, `rb_metrics.py`, `rb_methods.py`, and the phase-1 analysis and diagnosis
  scripts.

## Order of work

1. `vlm.py` and DASH-B data, with tests.
2. Smoke-test each new backend on 20 questions, checking its first-token answer and that the final-layer lens
   equals its top token.
3. Extraction: DASH-B for all four models; probe-train, dev and test for qwen7b and internvl.
4. `rb_claims` with tests, then the claims audit.
5. Phase-1 analysis and diagnosis for the new models; summary and docs.
6. Final review.

## Left to the builder

Batch sizes and the control-task seed count (3 seeds, mean reported).
