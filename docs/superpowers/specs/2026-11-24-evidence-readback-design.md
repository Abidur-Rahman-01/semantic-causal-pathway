# Evidence Read-Back: design

Date: 2026-11-24. Target: EMNLP 2027 (ARR, likely May 2027 cycle).
Novelty basis: `reports/LVLM hallucination novelty audit.md`.

## Intent

Research question: *VLMs encode object presence they fail to report. Where
between the middle layers and the answer is that evidence lost, and can reading
it back improve the answer itself?*

The reproduction study (`outputs/rethink`) showed that IRI, C-IRI and VCD leave
the AUROC of LLaVA-1.5's yes/no margin unchanged (adv. 91.43). Their accuracy
gains are therefore threshold moves, which a one-constant offset reproduces
(Bendre et al. 2607.25196; Say Less 2611.23179). Separately, hidden-state probes
detect hallucination with AUROC ~0.95 (VIB-Probe, Where Reliability Lives), but
no published work feeds that evidence back into the answer, and none measures
the output's own AUROC after doing so. Missed objects (false negatives) are the
dominant error (greedy LLaVA: 1,069 FN vs 236 FP).

The contribution must show a gain that **no threshold change can produce**: a
higher AUROC of the model's own answer score, plus FN repair at a matched
yes-ratio, on POPE and on the relabelled RePOPE.

## Goals

1. **RQ1, diagnosis.** Layer-wise AUROC of (a) training-free logit-lens margins
   and (b) linear probes, against the output margin. Locate where evidence peaks
   and where it is lost. Characterise FN items: recoverable rate, object size,
   and the layer where the margin's sign flips.
2. **RQ2, audit.** AUROC, ECE, yes-ratio and accuracy deltas (sampling and
   greedy) for IRI, C-IRI, VCD and uniform IRI, for both models.
3. **RQ3, method.** Evidence Read-Back (ERB), a score that fuses mid-layer
   evidence into the yes/no decision and is applied as a first-token logit
   offset, so the generated answer changes. Two variants:
   - **ERB-LL (training-free).** `s = m_L + β · mean_{l∈W} m_l`, where `m_l` is
     the logit-lens yes/no margin at layer `l`. β and window W are chosen on the
     dev split.
   - **ERB-P (lightweight).** A stacked logistic over `m_L` and out-of-fold
     probe logits from a window of layers. Probes are trained on a disjoint
     probe-train split.
4. **Rigor.** Three-way image-disjoint split; every hyperparameter is selected
   on dev; the test split is touched once; image-clustered paired bootstrap CIs;
   McNemar; results on both POPE and RePOPE labels; two model families.

## Non-goals and anti-goals

- No fine-tuning of the VLM.
- No hyperparameter chosen on POPE. Tuning on the evaluation set is what the
  IRI audit criticises.
- Not "a better detector". A probe AUROC that never changes the answer does not
  count as the method result.
- An accuracy gain without an AUROC gain counts as a failure, even if accuracy
  rises.

## Data (all COCO val2014; image sets pairwise disjoint, checked in code)

| Split | Images | Questions | Use |
|---|---|---|---|
| probe-train | 1,500 new images (not POPE, not trace), seed 23 | ≈9,000, POPE-style (3 positives per image, each with a random/popular/adversarial negative) | probe fitting, stacking (out-of-fold) |
| dev | the 500 existing trace images (`data/fcct/val.jsonl`) | 2,252 | all selection: layers, window, β, C, threshold τ, Platt calibration |
| test | 500 POPE images (`data/fcct/pope.jsonl`) | 9,000 | reported once |
| test-RePOPE | same as test, RePOPE labels (pinned commit `bcf22e5`) | 9,000 minus removed ambiguous items | robustness of all claims |

Questions use the POPE wording and the same prompt suffix (" Please answer this
question with one word.") as the existing scores. Co-occurrence and frequency
statistics for negatives exclude POPE images, as `build_valset` does.

## Features (one forward pass per question, batch size 1)

- The residual-stream output of every decoder layer at the last prompt token,
  captured with forward hooks on `backend.layers`, plus the embedding output.
  Stored as float16 shards `[n, L+1, D]` with sample ids.
- The output margin `m_L = LSE(z[yes_ids]) − LSE(z[no_ids])`.
- Logit-lens margin `m_l`, computed offline in float32 as
  `lm_head[yes/no rows] · RMSNorm_final(h_l)`. Integrity check during
  extraction: `m_l` at the last layer must reproduce `m_L` (|Δ| < 0.05). The
  extracted `m_L` must match the existing `outputs/rethink/*/scores/regular.jsonl`.
- Object relative area per question, from COCO instances (positives only).

## Evaluation

- **Primary metric:** AUROC (Mann–Whitney) of each score, per split and pooled.
- **Secondary metrics:**
  - accuracy, F1, yes-ratio, FP and FN at the dev-selected τ;
  - accuracy at the baseline's yes-ratio (matched-yes-ratio);
  - oracle-threshold accuracy (ceiling);
  - ECE (15 bins) and Brier after Platt scaling fitted on dev for every method;
  - FN-recovered and FP-introduced counts.
- **Confidence intervals:** paired bootstrap over images (2,000 resamples) for
  ΔAUROC and Δaccuracy; McNemar for accuracy.
- **Baselines:**
  - output margin;
  - output plus a dev-tuned constant (Bendre / Say Less);
  - best single logit-lens layer;
  - best single probe (detector only);
  - IRI, C-IRI, VCD, uniform IRI (existing score files).
- **Generation check:** greedy decoding with ERB applied as an additive
  first-token yes-logit offset. On 500 test questions the answers must equal the
  score-based decisions (≥ 99.5% agreement).

## Go / no-go (after LLaVA, before Qwen and write-up)

GO if ERB-P or ERB-LL improves test AUROC on adversarial by **≥ +2.0** with a
95% CI excluding 0, and the gain holds on RePOPE. Otherwise pivot to the audit
framing (RQ1 + RQ2 as the paper; the ERB result reported as a negative finding).

## Architecture

- `src/fcct/readback.py`
  - dataset builder for probe-train;
  - RePOPE join;
  - object areas;
  - generic last-token feature extractor (hooks; works for `Llava15` and `QwenVL`);
  - logit-lens head export;
  - metrics (AUROC, ECE, Brier, clustered bootstrap, matched-yes-ratio);
  - L2-logistic probe in torch (LBFGS, standardised inputs, out-of-fold by image);
  - ERB variants;
  - selection logic.
- `scripts/readback_data.py`: downloads the extra images (sha256 recorded),
  builds the probe-train set, fetches RePOPE, writes a data card.
- `scripts/readback_extract.py`: resumable sharded extraction per model and
  split, with an integrity check.
- `scripts/readback_analysis.py`: selection on dev, a single test evaluation,
  tables, figures, `results.json`.
- `scripts/readback_generate.py`: the ERB generation check.
- `configs/readback.json`.
- `tests/test_readback.py`: unit tests.
  - AUROC against brute force; ECE; bootstrap determinism.
  - The probe recovers a planted signal; out-of-fold logits never see their own fold.
  - Logit-lens reproduces the final margin on a toy RMSNorm head.
  - Split disjointness.

Existing `study.py`, `qwen.py`, `llava.py`, `core.py` and `io.py` are **not
modified**: the incomplete Qwen run's resume signature hashes them.

## Order of work

1. Data (extra images, probe-train, RePOPE), then tests.
2. LLaVA extraction (probe-train, dev, test), then analysis, then **go/no-go**.
3. Resume and finish the Qwen rethink run (RQ2 for Qwen), then Qwen extraction
   and analysis.
4. Generation check; figures; write-up tables.
5. Stretch, only after GO: cross-dataset transfer (GQA / A-OKVQA POPE), a third
   model that fits in 16 GB, and caption-level read-back (CHAIR recall).

## Left to the builder

- Shard size, LBFGS iterations, and the C grid (dev-selected).
- Figure styling.
