# Evidence Read-Back: results and what they mean

Date: 2026-11-25. Branch `readback`. Spec:
`docs/superpowers/specs/2026-11-24-evidence-readback-design.md`. Every number below is taken from
`outputs/readback/summary.md`, which `scripts/readback_report.py` generates from the saved JSON. Each model's
full tables are in `outputs/readback/<model>/tables.md`.

## Question and verdict

**Question.** VLMs may encode object presence that they fail to report. Where between the middle layers and the
answer is that evidence lost, and can reading it back improve the answer itself (higher AUROC, missed objects
repaired)?

**Verdict (pre-registered rule: ΔAUROC ≥ +2.0 on adversarial POPE *and* RePOPE, with the 95% CI above 0): NO-GO
on both models.** The method ERB-P adds +0.77 AUROC on adversarial POPE for both LLaVA-1.5-7B and Qwen2.5-VL-3B,
but +0.06 / −0.00 under the corrected RePOPE labels. The negative result is informative: little evidence is left
to read back. The rest of this document explains why. Under the spec's go/no-go clause the study pivots to the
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

- **Lens check:** the last-layer logit lens reproduces the model's margin (≤0.016 LLaVA fp16; ≤0.16 Qwen bf16,
  explained by bf16 logit rounding).
- **Score check:** test margins equal the earlier rethink first-token scores (max |Δ| 2.4e-7 LLaVA, 3.1e-6 Qwen).

Metrics are AUROC (primary), accuracy at the dev threshold, matched-yes-ratio accuracy, ECE, FN/FP, image-clustered
paired bootstrap CIs and McNemar tests. Controls are an object-identity-only classifier and output + object prior,
both trained on the same probe-train labels.

## Finding 1: no readout bottleneck

| Model | Output AUROC (POPE adv / RePOPE adv) | Best dev-selected probe | ERB-P | ERB-P ΔAUROC adv, RePOPE |
|---|---|---|---|---|
| LLaVA-1.5-7B | 91.43 / 94.55 | 91.75 / 94.35 (layer 15) | 92.20 / 94.62 | +0.06 [−0.49, +0.63] |
| Qwen2.5-VL-3B | 94.06 / 96.80 | 94.77 / 96.73 (layer 27) | 94.83 / 96.80 | −0.00 [−0.34, +0.30] |

- **Probe evidence plateaus early, and the output matches it.** Linear-probe AUROC rises over layers 5–14
  (LLaVA) and then stays flat to the last layer. The logit lens rises over layers 13–16 with no late collapse. With
  RePOPE labels, the dev-selected probe does not beat the model's own output on adversarial questions (94.35 vs
  94.55 LLaVA; 96.73 vs 96.80 Qwen). The per-layer curves in `outputs/readback/<model>/figures/` use POPE labels.
- **Missed objects are never "yes" in the middle layers and then overridden late.** Their logit-lens trajectory
  separates from true positives around layers 16–19 and follows the true negatives (`lens_trajectory.png`). The
  model's evidence for these objects is weak at every depth.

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

## Finding 4: POPE rewards a pure shift toward "yes"

On the same 8,185 questions, raising the yes-ratio by 5 points from the native answer changes accuracy as follows:

| Model | POPE labels | RePOPE labels |
|---|---|---|
| LLaVA (all) | 87.87 → 88.63 (+0.76) | 90.38 → 89.95 (−0.43) |
| Qwen (all) | 90.56 → 91.22 (+0.66) | 92.36 → 92.12 (−0.24) |

The accuracy-maximising yes-ratio is higher under POPE labels than under RePOPE labels (LLaVA 44.8% vs 41.6%).
RePOPE's errors sit mostly in POPE's "yes" labels. This is a concrete mechanism for the finding of Mirage
(2504.10020) and Bendre et al. (2607.25196) that POPE gains track one-directional shifts toward "Yes": the
benchmark's label noise pays for them.

## Finding 5: interventions do not change discrimination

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
- **Qwen's greedy and sampling generations are still running.** `scripts/rethink_analysis.py` will add them.

## ERB as a method: generation check and what it does achieve

Applied live as a first-token logit offset, ERB-P's generated answers equal its score decisions on 500 of 500 test
questions for both models. Live and batch scores agree to about 1e-6. Its accuracy gains on POPE labels, however,
come from a higher yes-ratio:

- **LLaVA, POPE all:** +2.00 [+1.10, +2.93] at a yes-ratio of 49.0% vs 43.9%.
- **LLaVA, RePOPE adversarial:** −3.80.
- **ERB-LL** (training-free) is the only variant with a consistent small gain on RePOPE, and only for LLaVA:
  +0.89 [+0.30, +1.49] accuracy on adversarial questions.

## What this means for the paper

The positive-method framing is not supported. The diagnosis is consistent across two model families and holds
under corrected labels. Within the novelty audit (`reports/LVLM hallucination novelty audit.md`), these are the
open pieces this study now covers with evidence:

1. A threshold-free, label-corrected audit of **representation-level** interventions (IRI, C-IRI), not just
   contrastive decoding.
2. A layer-wise test of "the model knows more than it says" on POPE, with the language-prior control. The answer
   is no once labels are corrected, which directly qualifies the probe-vs-output gaps reported by detection papers.
3. A decomposition of POPE "missed objects" into true misses, label errors and ambiguous items, plus the
   object-size profile of the true misses.
4. A quantified mechanism by which POPE rewards yes-shifts.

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
