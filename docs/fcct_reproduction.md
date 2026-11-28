# FCCT / IRI independent reconstruction

Target: [arXiv:2511.05923v3](https://arxiv.org/abs/2511.05923v3), AAAI 2026.
The author [FCCT-IRI repository](https://github.com/QimingLi-scir/FCCT-IRI)
was empty at inspection on 2026-11-07. This implementation is a reconstruction.

## Results (completed run, 2026-11-23, RTX 5080 16 GB)

Artifacts: `outputs/fcct/report/report.md`, `comparison.json`, `fcct_heatmaps.png`,
raw traces `outputs/fcct/trace.jsonl`, predictions `outputs/fcct/pope_*.jsonl`,
RR-weighting sensitivity `outputs/fcct/ablations/summary.json`.

### FCCT (Figure 3, LLaVA-1.5-7B) — reproduced qualitatively

1,371 questions on 500 COCO images; 1,088 traced (131 clean answer not "Yes",
70 object cropped out, 82 corruption gap < 0.1). Mean P(Yes) clean 0.908 →
corrupted 0.185. All three findings appear:

1. Last-token MHSA has the strongest attention effect, in middle layers (peak L16, then L15, L13).
2. MLP three-stage progression: object visual tokens (early, ~L4–8) → object/late
   text tokens (~L8–14) → last token (L15–23).
3. Hidden states: object-visual tokens dominate layers 0–10, last token dominates
   layers 15–31, with the shift around L14 (paper: shallow 0–10, deep 18–31, shift ~14).

IRI layers selected from the profile: MHSA sources 13/15/16, MLP sources 15/16/18.

### POPE (Table 2, LLaVA-1.5-7B, 9,000 questions)

Paper/VCD protocol (sampling T=1, top_p=1, "Please answer this question with one word."):

| Split | Regular Acc / F1 (paper) | IRI Acc / F1 (paper) |
|---|---|---|
| random | **83.47 / 81.49** (83.29 / 81.33) | 83.60 / 81.59 (89.76 / 89.32) |
| popular | **82.03 / 80.28** (81.88 / 80.06) | 82.33 / 80.47 (87.67 / 87.07) |
| adversarial | **79.90 / 78.47** (78.96 / 77.57) | 80.20 / 78.76 (85.17 / 84.18) |

* **The baseline reproduces within 1 pp on all six numbers.** The paper's Regular
  (and VCD) rows equal VCD's published MSCOCO numbers, which identifies the
  protocol; greedy decoding instead gives 87.07 / 85.83 / 83.60 accuracy.
* **IRI with the paper's equations and λa=0.26, λm=0.16 does not reproduce the gain**
  (+0.1 to +0.3 pp vs. paper +5.8 to +6.5; McNemar p ≥ 0.09; greedy: −0.1 to −0.2 pp).
  Only 23–33 of 3,000 answers per split change. The cause is scale: our last-token
  RRs peak at 0.21 (MHSA) and 0.19 (MLP), so λ·RR ≈ 0.05 and, after the norm
  preservation of eq. (5), the injection barely rotates the target activation.
  The RR magnitude depends on unpublished choices (noise level, RR aggregation);
  the paper's ablation "w/o RRs" (weights 1) still gains +5.5 pp, which implies
  effective weights of order 1.

RR-weighting sensitivity (same seeds and regular answers; `outputs/fcct/ablations/summary.json`):

| IRI weights | random Acc (Δ) | popular Acc (Δ) | adversarial Acc / F1 (Δ Acc) | McNemar p |
|---|---|---|---|---|
| raw RR (paper eq. 3–4) | 83.60 (+0.13) | 82.33 (+0.30) | 80.20 / 78.76 (+0.30) | 0.56 / 0.16 / 0.093 |
| RR / max source RR | 84.33 (+0.87) | 82.87 (+0.83) | 81.60 / 80.00 (+1.70) | 0.007 / 0.02 / 5e-8 |
| uniform = paper "w/o RRs" | 85.03 (+1.57) | 83.17 (+1.13) | 81.70 / 80.24 (+1.80) | 1e-6 / 0.002 / 2e-8 |
| *paper, full IRI* | *89.76 (+6.47)* | *87.67 (+5.79)* | *85.17 / 84.18 (+6.21)* | |
| *paper, w/o RRs* | | | *84.42 / 83.92 (+5.46)* | |

Order-1 weights give a real, highly significant IRI gain, which confirms the
mechanism and that RR scale suppressed it. The gain is about one third of the
paper's. Remaining unpublished factors that could account for the gap include the
λ values (Table 6 says λ was "individually optimized" per setting), the RR scale and
aggregation, which tokens/steps are injected during generation, and the author backend.

## Scope

| Paper item | Status |
|---|---|
| Figure 3, LLaVA FCCT | Done; qualitative agreement |
| Table 2, POPE LLaVA Regular | Done; within 1 pp |
| Table 2, POPE LLaVA IRI | Done; gain not reproduced with raw RR weights |
| Table 6, RR ablation | Partial: "w/o RRs" and a max-normalized variant (sampling protocol) |
| Figure 3/Tables for Qwen-VL-Chat, LLaVA-NeXT, Qwen2-VL, InternVL2 | Not implemented |
| Figure 4 attention, MME, CHAIR, MMHal-Bench, MHumanEval, Table 7 latency | Not implemented; targets in `configs/fcct_paper_targets.json` |

## Running

```powershell
.\.venv\Scripts\python.exe fcct.py check          # assets, model checksums, >=14 GiB GPU free
.\.venv\Scripts\python.exe -u fcct.py run         # trace -> profile -> POPE (both protocols) -> report
.\.venv\Scripts\python.exe -u fcct.py ablate --rr-weighting uniform --protocol vcd_sampling
.\.venv\Scripts\python.exe -u fcct.py ablate --rr-weighting max_normalized --protocol vcd_sampling
```

Stages can be run separately (`trace`, `profile`, `evaluate [--protocol NAME]`, `report`).
`--config` is a global option placed before the command. Every result file has a
`.meta.json` sidecar with config/code/manifest/environment hashes; a resume with
changed inputs is refused. Results are appended one complete sample per line; an
interrupted final line is dropped on resume. Exit code 3 means a completed run whose
metrics fall outside the ±1 pp tolerance (an honest outcome, not a crash).

Run time on one RTX 5080: tracing 3.5 h, each POPE protocol ~55 min (regular + IRI),
each IRI-only ablation ~30 min. Peak GPU memory 13.8 GiB (FP16, SDPA).

## Assets

```powershell
.\.venv\Scripts\python.exe scripts/setup_fcct.py --paper --pope --annotations-fast --model
.\.venv\Scripts\python.exe fcct.py prepare --download-images
```

* Model `llava-hf/llava-1.5-7b-hf` @ `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` (HF conversion).
* POPE: VCD's copies at `DAMO-NLP-SG/VCD@d6568ff8` (`data/fcct/sources/vcd/`, git-blob
  pinned). Random/popular are content-identical to AoiDragon/POPE; adversarial is the
  upstream file with its 57 "imange" typos, which a later POPE revision fixed. The
  paper's baselines come from these files, so they are used verbatim.
* Tracing set: 500 COCO val2014 images (seed 17) disjoint from all POPE images, up to
  6 present categories each (1,371 questions). The authors' subset is unpublished.

## Method and reconstruction choices

**Tracing.** Clean run, corrupted run (Gaussian noise σ=2.25 on the normalized CLIP
pixel tensor, seeded per question), and 3 components × 7 token groups × 32 layers
restoration runs. MHSA output is after `o_proj`, MLP output before the residual add,
hidden is the decoder-layer output. P(Yes) is the full-vocabulary next-token softmax
of token 3869 after "ASSISTANT:". RR = (P_patched − P_corr)/(P_clean − P_corr), unclipped.
Questions are kept when the clean argmax is "Yes" and the gap ≥ 0.1. Layer curves
average within image, then across images; ratio-of-means curves are also saved.

Restorations use exact suffix recomputation. Attention is causal, so restoring at
layer *l* for positions ≥ *p* leaves all layers < *l* and positions < *p* identical to
the corrupted run. The runner therefore starts at layer *l* from the corrupted layer
input, prepends the corrupted keys/values for positions < *p*, and batches the runs
that share (*l*, *p*). On the 7B model, unpatched suffix runs reproduce the corrupted
probability exactly, and patched runs match full-length recomputation within 8e-4
(fp16 summation order). A unit test checks this against plain forward hooks.

Noise σ was calibrated on 100 tracing images (σ ∈ {0.5…3}) to match the paper's
Fig. 2 illustration (0.99 → 0.40): σ=2.25 gives 0.95 → 0.38 among correct answers.
Token groups: COCO boxes of the queried category are mapped through CLIP resize +
center crop; any-overlap patches are object tokens. Early/late visual are before the
first/after the last object patch. Text groups use tokenizer offsets.

**IRI.** Equations (3)–(5): top-3 source and top-10 target layers per component,
ranked by last-token RR; only sources in strictly earlier layers are injected; the
last-token output is renormalized to its original L2 norm. Sources are recorded before
injection in the same forward pass, at every decoding step.

**POPE.** LLaVA `llava_v1` prompt with the image first, question plus
" Please answer this question with one word.". Primary protocol: multinomial sampling,
temperature 1, top_p 1, no top-k, per-question seed shared by regular and IRI.
Cross-check: greedy decoding. Answers are parsed with the upstream POPE/VCD rule
(first sentence contains No/not/no → no).

No hyperparameter was tuned on POPE for the primary result. The ablations are labelled
sensitivity analyses of an unpublished scale, not replacements for the primary result.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

22 tests cover the RR math, IRI normalization and cache reset during generation,
exact suffix recomputation against hook-based full recomputation on a real tiny
Transformers LLaVA, hook cleanup, grounding through center crop, seeded noise, image-
balanced profiles, resume rejection and interrupted-append recovery, the POPE parser,
McNemar, dataset isolation, and download integrity.
