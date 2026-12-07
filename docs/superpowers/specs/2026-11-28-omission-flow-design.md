# Where omission is born: stage-wise evidence flow and resolution in LVLMs

Date: 2026-11-28. Branch `omission`. Builds on the read-back study (`docs/readback.md`) and the
latent-knowledge audit (`outputs/readback/claims.md`).

## Intent

The read-back study found that, once POPE labels are corrected (RePOPE), the language model's output already
matches the best last-token probe, and that the real misses are small objects. This study asks the upstream
question: **at which stage between pixels and answer is the evidence for a missed object lost, and is the loss set
by how many visual tokens the object occupies?** It then turns the answer into a method that spends extra
resolution only where it is needed.

Target: NeurIPS 2027 (main track, interpretability/analysis), arXiv preprint of the audit first.

## Prior work it must beat or contest

- *From Pixels to Tokens* (MM '25): claims hallucinations come from encoder→LLM misalignment, using detector
  agreement on MiniGPT-v2 with POPE labels. We test the same claim with stage-wise probes and corrected labels.
- *The Last Visible Pixel* (2606.07861): small-object limits from outputs only, synthetic images. We go inside
  the model, on natural images, with a causal resolution intervention.
- ViCrop / MLLMs Know Where to Look (ICLR 2025), ZoomEye, DyFo: crop/zoom methods. Our method is judged against
  always-high-resolution and against random escalation at the same token budget.

## Models and configurations

All four read-back models, same revisions and precisions. A *configuration* fixes how the image becomes tokens.

| Model | `base` (= all earlier results) | intervention configs |
|---|---|---|
| LLaVA-1.5-7B | HF default: resize short side 336, **center crop** (drops ~25% of a 4:3 image) | `pad`: pad to square with the CLIP mean colour, then 336 (original LLaVA-1.5 protocol, full field of view); `tiles`: `pad` view + 2×2 tiles of the padded square, five separate passes |
| Qwen2.5-VL-3B | native resolution | `half`: image scaled ×0.5 per side; `high`: ×2 per side; token cap 4,096 |
| Qwen2.5-VL-7B (int8) | native resolution | `half`: ×0.5 per side; `high`: ×2 per side; token cap 4,096 |
| InternVL3-8B (int8) | dynamic tiling, `max_patches=12`, plus thumbnail (`InternVLProcessor` default; 7 × 256 tokens for a 4:3 COCO image) | `low`: one 448 tile (`crop_to_patches=False`, 256 tokens) |

Each model has a **cheap** and a **rich** configuration for the method: LLaVA `base`→`tiles`, Qwen-3B and Qwen-7B
`base`→`high`, InternVL `low`→`base`. (The InternVL processor default enables tiling, so all earlier InternVL
results are already its rich setting.)

Prompts are unchanged from the read-back study (POPE suffix; DASH-B verbatim).

## Stages probed

For COCO images (probe-train, dev, POPE test), one pass per image and configuration captures (I(ℓ) only in each
model's earlier-results configuration, `base`):

- **V** (geometry, no model): fraction of the object's box area visible after preprocessing, and **token
  coverage** = number of LLM visual tokens whose cell overlaps the union of the object's boxes, summed over the
  views of one pass. Computed from the processor's exact geometry and checked against the real processor.
- **E**: vision-encoder output tokens, the input of the projector/merger.
- **P**: projector/merger output tokens (the LLM's visual input embeddings).
- **I(ℓ)**: LLM residual stream at the image-token positions, at relative depths 1/4, 1/2, 3/4 (`base` only).
- **Q**: LLM last-token residual (existing read-back probe, `base` only).
- **O**: output margin LSE(yes) − LSE(no).

In all three chat templates the image precedes the question, so E, P and I(ℓ) are question-independent. One
cached image prefix serves every question about the image (prefix KV cache, cropped back after each question).
The runner asserts that cached margins equal full-forward margins on the first items of every run, and that
`base` margins reproduce the read-back feature stores.

### Probe for token stages (multi-instance linear probe, MIL)

score(image, c) = τ · log mean_p exp(w_c·z_p / τ) + b_c over the standardised tokens z_p of the image, one
weight vector per COCO category. τ ∈ {0.25, 1, 4, mean-pool} and L2 ∈ {1e-4, 1e-3, 1e-2} are selected on dev
AUROC (COCO labels). Two supervision regimes:

- **matched** (primary): only the (image, category) pairs of the probe-train questions, i.e. the same supervision
  as the read-back last-token probe.
- **full** (secondary, an upper estimate): all 80 COCO category labels of the probe-train images.

A probe gives a lower bound on the decodable evidence, so a stage that beats the output *certifies* a loss
downstream of it; a stage that does not beat the output is reported as "no detectable loss", never as proof.

## Pre-registered decision rules (fixed before any test evaluation)

All CIs: image-clustered paired bootstrap, 2,000 resamples, seed 17. Test = unique POPE questions (positives
repeated across POPE splits are scored once) with RePOPE labels; POPE labels are reported as secondary.

- **R1 Localisation.** In `base`, a stage s *retains evidence the output loses* if AUROC_s − AUROC_O ≥ +1.0 with
  CI lower bound > 0 (matched supervision), on all unique questions or on the adversarial subset. Per model the
  verdict is DOWNSTREAM LOSS at the earliest such stage, else NO DETECTABLE DOWNSTREAM LOSS. Small objects: recall
  of RePOPE-confirmed positives in the smallest relative-area quintile at the false-positive rate the output has
  on all negatives; a stage beats the output there if Δrecall ≥ +5 points with CI lower > 0.
- **R2 Coverage law.** Among RePOPE-confirmed positives, miss = output margin ≤ 0. Logistic regression of miss on
  log2(1 + token coverage) per model (and on log relative area for comparison). The law holds for a model if the
  slope's CI is below 0. Universality: likelihood-ratio test of model-specific vs shared slope and intercept,
  reported either way. Out-of-sample: the `base` fit predicts the miss rate under each intervention config; the
  prediction holds if it falls inside the observed rate's 95% CI.
- **R3 Resolution is causal.** Within a model, an intervention config *repairs omissions* if the recall of
  RePOPE-confirmed positives in the two smallest area quintiles at margin > 0 rises by ≥ 5 points with CI
  lower > 0. Its hallucination cost is the change in false-positive rate on negatives at margin > 0, reported
  with CI.
- **R4 Taxonomy.** Each RePOPE-confirmed `base` miss is assigned, in order: *out of view* (visible fraction
  < 0.1), *not encoded* (E-stage matched probe below its threshold at the output's FPR), *lost downstream*
  (E-stage says present), and separately whether the `high`/`pad`/`tiles` config repairs it. Shares are reported
  with CIs; there is no pass/fail.
- **R5 Method (Evidence-Budgeted Resolution, EBR).** Escalate a question from the cheap to the rich configuration
  when the cheap margin is within a dev-chosen band around the dev threshold; the final score is a dev-fitted
  logistic stack of the cheap and rich margins (non-escalated items keep a calibrated cheap score). Budget: mean
  visual tokens per question ≤ 1.5 × cheap. EBR WORKS for a model if ΔAUROC vs cheap is ≥ +0.5 on RePOPE (all
  unique questions) and ≥ +1.0 on DASH-B, each with CI lower > 0, **and** EBR beats random escalation at the same
  escalation rate (CI lower > 0) on at least one benchmark. Secondary (Pareto): the share of the rich config's
  AUROC gain over cheap that EBR keeps, and its token cost relative to rich. The paper claims the method if it WORKS for ≥ 3 of 4
  models. Everything is selected on dev (COCO); DASH-B is evaluated once with the COCO-fitted parameters.

## Further pieces that close the read-back study's open issues

- **Captions (generation).** Greedy captions ("Please describe this image in detail.", 256 new tokens) for the
  500 POPE images in `base` and in the main intervention config of each model; CHAIR_i, CHAIR_s and object recall
  with the original CHAIR synonym list (pinned). Recall vs token coverage tests whether the law transfers to
  generation.
- **int8 check.** Qwen2.5-VL-3B in int8 (same skip modules) vs bf16 on the test and DASH-B questions in `base`:
  ΔAUROC with CI and decision agreement.
- **LLaVA on DASH-B, InternVL C3.** Where LLaVA's DASH-B read-back gain sits (absent objects answered yes vs
  present objects), and whether InternVL's C3 gain survives against a calibrated confidence (dev-fitted
  temperature on the margin; margin + object prior).
- **Interventions on more models (old item C6)** is superseded: if R1 finds no downstream loss, no LLM-side
  intervention can raise the output's AUROC beyond the stage probes; this is stated as a bound, not run per method.

## Non-goals

- No training or fine-tuning of the VLMs.
- No new benchmark; COCO/POPE/RePOPE and DASH-B only.
- No claim that a stage *lacks* information beyond what the stated probe class can decode.

## Outputs

`outputs/omission/<model>/<config>/` (features, margins, geometry), `outputs/omission/<model>/analysis.json`,
`outputs/omission/summary.md`, figures, and `paper/` (LaTeX draft with generated tables).

## Amendments (before any test-set evaluation)

- **2026-11-28, MIL temperature grid.** The first dev-only pipeline check (LLaVA, stage E) put the dev optimum at
  τ = 0.25, the edge of the grid. A probe tuned at a grid edge can be under-powered, which would bias R1 toward
  "no detectable downstream loss". The grid is extended to τ ∈ {mean, 4, 1, 0.25, 0.1, 0.05}; L2 fits warm-start
  along the L2 path. Selection remains dev-only.
- **2026-11-28, full supervision.** The `full` (80-label) regime, an upper estimate, is fitted for the stages
  before the language model (E, P), where it answers whether the encoder holds more than the question supervision
  reveals. I(ℓ) stages use matched supervision only.
- **2026-11-28, InternVL configurations.** `InternVLProcessor` enables tiling by default, so `base` is the tiled
  configuration of all earlier results and `low` (one tile) is the intervention (see the configuration table).
- **2026-11-28, int8 numerics.** Prefix-cached and uncached int8 forwards differ by LLM.int8's activation-dependent
  outlier decomposition (mean |Δmargin| ≈ 0.2, sign agreement ≥ 99.3% on 150 dev items). Within this study every
  configuration of a model uses the cached path; the read-back cross-check for int8 requires decision agreement
  ≥ 99%, mean |Δ| ≤ 0.3 and |ΔAUROC| ≤ 0.2.
- **2026-11-28, evaluation subsets.** "Adversarial" is every RePOPE-kept question of the adversarial split (POPE
  repeats positives across splits, so a deduplicated adversarial subset would contain no positives); "all" is the
  deduplicated set.

## Additions after a test-set evaluation (descriptive only; no rule changed)

- **2026-11-29, pipeline check on test data.** `om_analyze.py` was run once on LLaVA with the quick probes
  (`probes_quick/`, 2 × 1 grid, 50 bootstraps) to check the pipeline end to end. Its numbers are not reported. The
  rules R1–R5, the grids and the thresholds are unchanged by it.
- **2026-11-29, R5 flip diagnostic (post hoc).** After that check showed EBR failing for LLaVA, `R5.<bench>.flip_diagnostic`
  was added. For the items whose decision the rich configuration flips (repaired misses, new false positives, lost
  hits, fixed false positives), it reports the share inside the escalation band and the median distance to the
  threshold. It explains the R5 verdict and is reported as post hoc; it does not enter any verdict.
- **2026-11-29, int8 cross-check "pass within noise" (implementation check, not R1–R5).** qwen7b/base/dashb met
  the mean (0.144) and AUROC (92.72 vs 92.81) criteria but not decision agreement (98.25% < 99%). All 47
  disagreements have |reference margin| < 0.498, below the run's own cached-vs-uncached int8 difference (0.524).
  Agreement outside that band is 100% on dev, test and DASH-B; DASH-B has 13.3% of items with |m| < 0.52, against
  2.4% (dev) and 2.9% (test). `om_run.cross_check` now records `status` = pass | pass_within_noise | fail. The
  second status requires the mean and AUROC criteria and every disagreement inside the measured noise. It is
  flagged (†) in the checks table. The DASH-B store was complete when the old rule raised. Its check was recomputed
  with the new rule, and the probe_train split was run afterwards.
- **2026-11-29, int8 DASH-B scored uncached (supersedes the previous item for DASH-B).** internvl/base/dashb
  then failed the int8 check outright: mean |Δ| 0.313 > 0.3, agreement 98.1%, 51 items with |Δ| > 1.
  Diagnosis (`outputs/omission/internvl/base/dashb_crosscheck_diagnosis.json`, 51 worst + 100 random items):
  - our uncached forward equals the read-back reference exactly (max |Δ| 0.000);
  - the processor inputs are identical;
  - the stored cached margins rerun exactly (max |Δ| 0.000);
  - cached vs uncached int8 differ by up to 2.25 (mean 1.28 on the 51, 0.33 on the random 100).
  So the gap is the cached path's int8 numerics, not a capture bug. DASH-B has one question per image and no
  stage capture, so caching saves nothing there. Every DASH-B margin of an int8 model (Qwen2.5-VL-7B, InternVL3-8B,
  and the Qwen2.5-VL-3B int8 control) now comes from an uncached forward, in every configuration
  (`om_run.UNCACHED_INT8`). The cross-check is then the strict fp rule. The cached stores are kept as
  `<config>/dashb_cached` and are not used. POPE dev/test keep the cached path (several questions per image). There
  both int8 models pass the original rule.
- **2026-12-07, caption batch size for InternVL3-8B `base` (engineering, not R1–R5).** Every other configuration
  was captioned at batch 8. For the tiled InternVL view (up to 13 tiles per image), batch 8 exceeded the 16 GB
  card: 3.2 GB spilled to shared system memory and each batch took ~1,300 s (vs. ~45 s for the one-tile view). The
  first 152 images (file order) were captioned at batch 8 and the remaining 348 at batch 4. Decoding is greedy in
  both cases. Under LLM.int8 the outlier columns are chosen per call, so batch composition can change the numerics
  slightly; spilling itself changes only speed. This affects only the caption metrics of this one configuration.
- **2026-12-07, post-hoc descriptive analyses (no rule or verdict changed).** These were added after evaluation:
  1. **L2 sensitivity.** `om_sensitivity.py` refits every probe whose λ fell at the edge of the L2 grid on a grid
     extended to 1e-6, writing `analysis_l2ext.json`. No R1 verdict changes.
  2. **Universality decomposition.** The pre-registered test (shared slope and intercept) rejects once InternVL3-8B
     is included. It is split into a slope-only LRT and an area comparison, and both are reported next to the
     pre-registered test.
  3. **R5 flip diagnostic.** Already logged above; disclosed in the paper's amendments appendix.
