# Evidence Read-Back: results and what they mean

Date: 2026-11-25. Branch `readback`. Spec:
`docs/superpowers/specs/2026-11-24-evidence-readback-design.md`. Numbers below come from
`outputs/readback/summary.md`, which `scripts/readback_report.py` generates from the saved JSON. Each model's full
tables are in `outputs/readback/<model>/tables.md`. The exception is the decoding results in Finding 5, which come
from the rethink study (`outputs/rethink/tables.md`, adversarial split).

## Question and verdict

**Question.** VLMs may encode object presence that they fail to report. Where between the middle layers and the
answer is that evidence lost, and can reading it back improve the answer itself (higher AUROC, missed objects
repaired)?

**Verdict (pre-registered rule: ΔAUROC ≥ +2.0 on adversarial POPE *and* RePOPE, with the 95% CI above 0): NO-GO
on both models.** The method ERB-P adds +0.77 AUROC on adversarial POPE for both LLaVA-1.5-7B and Qwen2.5-VL-3B,
but +0.06 / −0.00 under the corrected RePOPE labels. The negative result is informative: the evidence left to read
back is small (under 0.6 AUROC for LLaVA, none for Qwen), far below the pre-registered +2.0. The rest of this document explains why. Under the spec's go/no-go clause the study pivots to the
diagnosis-and-audit framing.

## Setup (all selections on dev; test scored once)

| Split | Images | Questions | Role |
|---|---|---|---|
| probe-train | 1,500 new COCO val2014 images (seed 23) | 9,000 | probe fitting; out-of-fold stacking |
| dev | 500 trace images (`val.jsonl`) | 2,252 | every selection: layer, window, β, L2, τ, Platt |
| test | 500 POPE images | 9,000 (RePOPE keeps 8,185) | reported once |

The three image sets are pairwise disjoint (asserted in code). The probe-train generator reproduces the existing
dev set exactly (unit test). Features are the last-token residual stream at every layer. Extraction integrity was
checked two ways:

- **Lens check:** the last-layer logit lens reproduces the model's margin (≤0.017 LLaVA fp16; ≤0.17 Qwen bf16,
  explained by bf16 logit rounding).
- **Score check:** test margins equal the earlier rethink first-token scores (max |Δ| 2.4e-7 LLaVA, 3.1e-6 Qwen).

Metrics are AUROC (primary), accuracy at the dev threshold, matched-yes-ratio accuracy, ECE, FN/FP, image-clustered
paired bootstrap CIs and McNemar tests. Controls are an object-identity-only classifier and output + object prior,
both trained on the same probe-train labels.

## Finding 1: at most a small readout gap

| Model | Output AUROC (POPE adv / RePOPE adv) | Best dev-selected probe | ERB-P | ERB-P ΔAUROC adv, RePOPE |
|---|---|---|---|---|
| LLaVA-1.5-7B | 91.43 / 94.55 | 91.75 / 94.35 (layer 15) | 92.20 / 94.62 | +0.06 [−0.49, +0.63] |
| Qwen2.5-VL-3B | 94.06 / 96.80 | 94.77 / 96.73 (layer 27) | 94.83 / 96.80 | −0.00 [−0.34, +0.30] |

- **Probe evidence plateaus early, and the output nearly matches it.** Linear-probe AUROC rises over layers 5–14
  (LLaVA) and then stays flat to the last layer. The logit lens rises over layers 13–16 with no late collapse. With
  RePOPE labels, the dev-selected probe does not beat the model's own output on adversarial questions (94.35 vs
  94.55 LLaVA; 96.73 vs 96.80 Qwen). The per-layer curves in `outputs/readback/<model>/figures/` use POPE labels.
- **The gap is small, not zero, for LLaVA.** Under RePOPE labels LLaVA has small, significant gains: best
  logit-lens layer +0.47 [+0.26, +0.70] and ERB-LL +0.44 [+0.12, +0.76] AUROC on adversarial questions, and ERB-P
  +0.59 [+0.14, +1.07] overall. Qwen's gains are null or negative.
- **There is no consistent late override of missed objects.** The per-item check uses RePOPE-confirmed outcomes of
  the greedy answer and unique questions (`present_share.png`, summary §2). At every informative layer, 26–65% of
  true misses look present to the layer's dev-calibrated probe (ranges over both models and all layers with probe
  dev AUROC ≥ 90). That is between true negatives (3–24%) and true positives (83–99%), and it shows no consistent decline toward the output in either model. The evidence
  for these objects is ambiguous at every depth, not present and then discarded.

## Finding 2: apparent read-back gains are a benchmark prior

On the popular split, an object-identity-only classifier, which never sees the image, reaches **86.2 AUROC** for
both models. POPE's popular negatives are always frequent categories. Output + object prior already gets most of
ERB-P's popular gain:

| Model | Output | Object prior only | Output + prior | ERB-P |
|---|---|---|---|---|
| LLaVA-1.5-7B | 94.29 | 86.18 | 96.62 | 97.23 |
| Qwen2.5-VL-3B | 95.92 | 86.18 | 97.64 | 97.98 |

Any method that learns from POPE-style data, as ICT's shift vectors do from POPE COCO-Random, can absorb this
artifact.

## Finding 3: fewer than half of POPE's "missed objects" are real misses

Counting each POPE question once (POPE repeats every positive in all three splits) and auditing with RePOPE:

| Model (greedy answer) | Misses | True misses | POPE label errors (object absent) | Ambiguous |
|---|---|---|---|---|
| LLaVA-1.5-7B | 356 | 162 (46%) | 108 | 86 |
| Qwen2.5-VL-3B | 302 | 118 (39%) | 98 | 86 |

The true misses are small objects. Miss rate by object-area quintile, for positives RePOPE confirms:

| Model | Q1 (smallest) | Q2 | Q3 | Q4 | Q5 (largest) |
|---|---|---|---|---|---|
| LLaVA-1.5-7B | 33.6% | 23.0% | 8.0% | 2.2% | 1.3% |
| Qwen2.5-VL-3B | 31.9% | 11.1% | 3.6% | 0.9% | 1.3% |

## Finding 4: POPE labels favour a higher yes-ratio (clear for LLaVA, partial for Qwen)

Accuracy-maximising yes-ratio on the same 8,185 questions under each label set (summary §5):

| Model | Subset | Native | Optimum (POPE labels) | Optimum (RePOPE labels) |
|---|---|---|---|---|
| LLaVA | all | 39.7 | 44.8 | 41.6 |
| LLaVA | adversarial | 42.0 | 44.1 | 41.5 |
| Qwen | all | 41.0 | 43.4 | 43.4 |
| Qwen | adversarial | 42.7 | 45.6 | 43.1 |

- **LLaVA:** a +5-point shift toward "yes" gains on POPE labels and loses on RePOPE (all: +0.76 vs −0.43).
- **Qwen:** the effect holds on the adversarial split but not overall. Overall, both label sets have the same
  optimum, and a +2.5-point shift helps under both (POPE +0.89, RePOPE +0.41) because Qwen's native yes-ratio sits
  below the optimum.
- **What this supports:** RePOPE's errors sit mostly in POPE's "yes" labels, so POPE labels can pay for shifts
  toward "Yes", which Mirage (2504.10020) and Bendre et al. (2607.25196) identified as the source of POPE gains.
  This study demonstrates the mechanism clearly for LLaVA only. It is a partial mechanism, not the whole
  explanation.

## Finding 5: IRI-family interventions leave discrimination unchanged; VCD lowers it

ΔAUROC on adversarial POPE / RePOPE, with 95% CI:

| Method | LLaVA-1.5-7B | Qwen2.5-VL-3B |
|---|---|---|
| IRI (paper weights) | +0.00 / +0.02 | +0.02 / +0.01 |
| C-IRI (ours, held-out λ) | +0.01 / +0.03 | +0.02 / +0.01 |
| IRI w/o RR | −0.01 / −0.01 | +0.05 / +0.02 |
| VCD | **−1.97 / −1.53** | not run |

Combined with the rethink study's decoding results for LLaVA:

- **Gains appear only under sampling.** Under the paper's sampling protocol, IRI adds +0.30, uniform IRI +1.80,
  C-IRI +0.97 and VCD +0.47 accuracy. Under greedy decoding all four are ≤ 0: −0.13, −0.23, −0.20 and −1.43.
- **Temperature alone does more.** Simply sampling at T=0.5 gives +2.63, more than any intervention.
- **Qwen2.5-VL-3B shows the same pattern.** IRI adds +0.40 [+0.10, +0.73] under sampling and −0.10 under greedy;
  C-IRI adds +0.20 and −0.17. Greedy decoding with no intervention beats sampling by +1.93 (86.60 vs 84.67).

## Finding 6: the "encoded but disconnected" measurement is not diagnostic

"Encoded but Disconnected" (arXiv 2610.00024, preprint, Sep 2026) reports that on POPE adversarial, middle layers
"encode the ground-truth answer" in 68–91% of errors. Its test fires if the raw logit-lens full-vocabulary top token
is a gold-answer token at any layer in a window. `scripts/readback_eas.py` reproduces this test on the saved
residual streams, using all case and space variants of yes/no and greedy first-token errors. It then adds two null
checks, fixed before the run (`outputs/readback/eas_reproduction.json`).

| | LLaVA-1.5-7B (paper window L12–24) | Qwen2.5-VL-3B (window mapped by relative depth, L13–27) |
|---|---|---|
| Fires for the gold answer on errors (paper) | 72.6% (74.5%) — **reproduced** | 41.3% (paper's 7B: 91.0%; not comparable) |
| Fires for the model's own **wrong** answer on the same errors | **81.9%** | 23.3% |
| Gold minus wrong [95% CI, image-clustered] | **−9.3 [−14.5, −3.9]** | +18.0 [+10.4, +25.6] |
| Fires for the false POPE gold on RePOPE label errors, minus on true errors | **+24.0 [+15.1, +32.3]** | −6.2 [−16.8, +5.3] |
| "Encoded-but-disconnected" errors, POPE → RePOPE labels | 357 → 181 | 0 → 0 |
| Pre-registered verdict | **non-diagnostic** | non-diagnostic (label-error check only; CI includes 0) |

**LLaVA.** The test fires more often for the answer the model got wrong than for the gold answer. It fires for both
"yes" and "no" in 54.5% of errors. It "finds" the gold answer most often exactly where POPE's gold label is false
(88.5%). On LLaVA, "encoded but disconnected" reflects how often yes/no tokens become the lens top-1 somewhere in a
13-layer window, not hidden knowledge of the answer.

**Qwen-3B.** The test prefers the gold answer, but it cannot separate true errors from label errors. The paper's
91% figure was not reproduced, and our model is a different size, so no claim is made about the paper's Qwen-7B.

## ERB as a method: generation check and what it does achieve

Applied live as a first-token logit offset, ERB-P's generated answers equal its score decisions on 500 of 500
questions for both models. These are the first 500 test rows, all from the random split, about 84 images. Live and
batch scores agree to about 1e-6.

**Where ERB-P's accuracy gains come from:** mostly the object-identity prior on the popular split (Finding 2), not
the yes-ratio. Accuracy at the output's own yes-ratio (summary §6):

| Model | Labels | Split | ERB-P vs output |
|---|---|---|---|
| LLaVA | POPE | all | 88.02 vs 86.22 |
| LLaVA | POPE | popular | 90.67 vs 86.60 |
| Qwen | POPE | all | +1.64 [+0.84, +2.42] at an identical yes-ratio of 48.2% |
| Qwen | POPE | popular | +3.43 |
| LLaVA / Qwen | RePOPE | popular | +1.91 / +1.87 |
| LLaVA / Qwen | RePOPE | adversarial | 87.63 vs 88.15 / 89.49 vs 89.64 |

On adversarial questions under RePOPE, ERB-P is slightly below the output at matched yes-ratio. At the dev
threshold it is far below (LLaVA −3.80): the dev-chosen threshold transfers badly to the corrected labels. That is
a threshold-transfer effect, not lost discrimination.

**ERB-LL** (training-free) is the only variant with a consistent small gain on RePOPE adversarial, and only for
LLaVA: +0.44 AUROC and +0.89 [+0.30, +1.49] accuracy.

## What this means for the paper

The positive-method framing is not supported. The diagnosis is consistent across two model families and holds
under corrected labels. Within the novelty audit (`reports/LVLM hallucination novelty audit.md`), these are the
open pieces this study now covers with evidence:

1. A threshold-free, label-corrected audit of **representation-level** interventions (IRI, C-IRI), not just
   contrastive decoding.
2. A layer-wise and per-item test of "the model knows more than it says" on POPE, with the language-prior
   control. Once labels are corrected the gap is under 0.6 AUROC (LLaVA) or absent (Qwen), with no late override,
   which directly qualifies the probe-vs-output gaps reported by detection papers.
3. A decomposition of POPE "missed objects" into true misses, label errors and ambiguous items, plus the
   object-size profile of the true misses.
4. A quantified, partial mechanism by which POPE labels reward yes-shifts (clear for LLaVA, split-dependent for
   Qwen).

Suggested title direction: *"Nothing Left to Read Back: What POPE Gains of Training-Free Hallucination Mitigation
Actually Measure."*

**Main remaining risks for EMNLP 2027:**

- POPE/RePOPE is the only benchmark. Add DASH-B or AMBER-discriminative, and a caption-level metric.
- There are two models and one is small. Add a third model family that fits in 16 GB, such as InternVL3-2B or
  LLaVA-OneVision-0.5B/7B in 4-bit, and state the quantization.
- There is no positive method. The size profile points to perception of small objects as the real bottleneck.
  Crop/zoom methods (ViCrop, ICLR 2025) exist, so a method there must be evaluated with this protocol and
  positioned against them.

## Reproduce

```powershell
.venv\Scripts\python.exe -u scripts/readback_data.py                       # probe-train, RePOPE, areas
.venv\Scripts\python.exe -u scripts/readback_extract.py --model llava      # also --model qwen
.venv\Scripts\python.exe -u scripts/readback_analysis.py --model llava     # selection + one test evaluation
.venv\Scripts\python.exe -u scripts/readback_diagnosis.py --model llava    # RePOPE audit, size, yes-shift
.venv\Scripts\python.exe -u scripts/readback_generate.py --model llava     # live generation check
.venv\Scripts\python.exe scripts/readback_report.py                        # outputs/readback/summary.md
.venv\Scripts\python.exe -m unittest tests.test_readback -v                # 28 tests
```

**Follow-up (2026-12).** The omission study (`docs/omission.md`, branch `omission`) addresses all three risks:

- **Benchmarks.** It adds DASH-B and CHAIR captions.
- **Models.** It covers four models from three families: LLaVA-1.5-7B, Qwen2.5-VL-3B/7B and InternVL3-8B, with int8 stated and controlled.
- **Small objects.** It turns the size profile into a token-coverage law, with resolution tested as a causal intervention.

Its pre-registered uncertainty-gated method (EBR) is reported as a negative result.
