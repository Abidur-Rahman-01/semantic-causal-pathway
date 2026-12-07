# Semantic causal pathway: where object evidence is lost in vision-language models

This repository holds three connected studies of how vision-language models (VLMs) handle object presence, from
pixels to the yes/no answer. Each one grew out of the result of the one before:

1. **FCCT / IRI reproduction.** An independent reconstruction of *Causal Tracing of Object Representations in
   Large Vision Language Models* ([arXiv:2511.05923v3](https://arxiv.org/abs/2511.05923v3), AAAI 2026) on
   LLaVA-1.5-7B. The tracing reproduces, but the hallucination-mitigation gain does not.
2. **Evidence read-back and latent-knowledge audit.** Do VLMs encode object presence that the answer fails to
   report, and can reading it back help? A pre-registered test on LLaVA-1.5-7B and Qwen2.5-VL-3B returns NO-GO,
   which led to a label-corrected audit of the "model knows more than it says" claims.
3. **Where omission is born** (the paper, branch `omission`). A pre-registered, stage-by-stage study of object
   omission in four VLMs that use three different image front-ends.

Every study fixes its decision rules before test evaluation, scores test data once, reports image-clustered
bootstrap CIs, and keeps negative results.

## Headline results

### 1. FCCT / IRI reproduction ([docs/fcct_reproduction.md](docs/fcct_reproduction.md))

- **FCCT (paper Fig. 3): reproduced qualitatively.** Last-token MHSA peaks in the middle layers (L13–16). The MLP
  shows a visual → textual → last-token progression. Hidden states shift from object-visual tokens (L0–10) to the
  last token (L15–31).
- **POPE baseline (paper Table 2, Regular): within 1 point on all six numbers.** Accuracy 83.47 / 82.03 / 79.90
  vs. the paper's 83.29 / 81.88 / 78.96 (random / popular / adversarial).
- **IRI gain: not reproduced at the paper's scale.** The paper's equations with raw RR weights give +0.1 to
  +0.3 points (not significant). Order-1 weights (the paper's "w/o RRs") give +1.1 to +1.8 points (p < 0.003).
  The paper reports about +6 points.

### 2. Evidence read-back and audit ([docs/readback.md](docs/readback.md))

- **Pre-registered verdict: NO-GO on both models.** The read-back method ERB-P adds +0.77 AUROC on adversarial
  POPE, but +0.06 (LLaVA) and −0.00 (Qwen) under the corrected RePOPE labels. The rule required +2.0.
- **Apparent gains are a benchmark prior.** On POPE's popular split, a classifier that sees only the object's
  identity, never the image, reaches 86.2 AUROC.
- **Fewer than half of POPE's "missed objects" are real misses** once RePOPE labels are applied.
- **IRI-family interventions leave discrimination unchanged, and VCD lowers it.**
- **The "encoded but disconnected" measurement is not diagnostic** once wrong-answer and label-error nulls are
  added.

### 3. Where omission is born ([docs/omission.md](docs/omission.md), [paper/](paper/))

Models: LLaVA-1.5-7B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-8B. Results on POPE with RePOPE labels, plus DASH-B.

| Rule | Verdict | Key evidence |
|---|---|---|
| R1 localisation | **No detectable encoder–LLM gap, 4 of 4 models** | With matched supervision, every token stage ranks presence below the answer (encoder: −1.8 to −3.2 AUROC points). The last-token probe matches the answer within 0.5 points. |
| R2 coverage law | **Holds in 10 of 10 configurations** | Miss probability falls log-linearly with the number of visual tokens on the object. One common slope fits all four front-ends (p = 0.34), but intercepts differ. Out of sample it predicts 3 of 6 interventions. |
| R3 resolution | **Causal** | Halving Qwen's resolution cuts small-object recall by 15.3 (3B) and 14.6 (7B) points with FPR unchanged. LLaVA `tiles` adds +21.0 recall but +7.7 FPR. |
| R4 taxonomy | **"Not encoded" is the largest class in every model** | The HF LLaVA-1.5 centre crop alone causes 37% of that model's misses. |
| R5 method (EBR) | **Does not work, 0 of 4 models (reported as negative)** | Repaired misses and new false "yes" answers fall in the same uncertainty band. |

The coverage law carries over to free-form captions (8 of 8 configurations). Rerunning the probes on a wider L2
grid changes no R1 verdict.

## Branches

| Branch | Content |
|---|---|
| `omission` | This branch: the FCCT / IRI reproduction, the read-back study and audit, the omission study and the paper |
| `main` | FCCT / IRI reproduction, plus a separate evaluation matrix of the FCCT paper's tables (`bench.py`) that is not on this branch |

## Installation

Python 3.12. Install the PyTorch CUDA build for your GPU first, then the pinned requirements. The tested build is
Windows, PyTorch 2.7.0 with CUDA 12.8 (needed for RTX 50-series GPUs) on one 16 GB RTX 5080.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_fcct.py --paper --pope --annotations-fast --model
.\.venv\Scripts\python.exe fcct.py prepare --download-images
```

Asset checksums are recorded in `docs/fcct_*lock.json`. `data/` and `outputs/` are not tracked: every script
recreates them.

## Running the studies

### 1. FCCT / IRI

```powershell
.\.venv\Scripts\python.exe fcct.py check            # needs >= 14 GiB free GPU memory
.\.venv\Scripts\python.exe -u fcct.py run           # trace, fit recovery rates, POPE regular + IRI, report
.\.venv\Scripts\python.exe -u fcct.py ablate --rr-weighting uniform --protocol vcd_sampling
```

`run` peaks at 13.8 GiB in FP16 and resumes after an interruption. Code, configuration, package or dataset changes
refuse resume. On one RTX 5080, tracing takes 3.5 h and each POPE protocol about 55 min. The dataset has 500
tracing images (1,371 object questions) and 500 disjoint POPE images (9,000 questions). Results go to
`outputs/fcct/report/` and `outputs/fcct/ablations/summary.json`.

### 2. Evidence read-back and audit

```powershell
.\.venv\Scripts\python.exe -u scripts/readback_data.py                      # probe-train split, RePOPE, areas
.\.venv\Scripts\python.exe -u scripts/readback_extract.py --model llava     # also --model qwen
.\.venv\Scripts\python.exe -u scripts/readback_analysis.py --model llava    # dev selection + one test evaluation
.\.venv\Scripts\python.exe -u scripts/readback_diagnosis.py --model llava   # RePOPE audit, size, yes-shift
.\.venv\Scripts\python.exe -u scripts/readback_generate.py --model llava    # live generation check
.\.venv\Scripts\python.exe scripts/readback_report.py                       # outputs/readback/summary.md
```

The audit extension (`readback_claims.py`, `readback_dashb.py`, `readback_swaps.py`, `readback_eas.py`) and the
decoding comparison (`rethink.py`) are described in `docs/readback.md`.

### 3. Where omission is born

```bash
.venv/Scripts/python.exe -u scripts/om_geometry.py      # 1. token geometry (CPU)
bash scripts/om_queue.sh                                 # 2. stage capture, every model:config (GPU, resumable)
bash scripts/om_queue2.sh                                # 3. probes, int8 control, captions (GPU)
bash scripts/om_finalize.sh                              # 4. all analyses, report, tables, figures (CPU)
```

`om_finalize.sh` runs the unit tests and recomputes the token geometry of every configuration, which must equal
the saved files exactly. It then regenerates R1–R5, the caption metrics, `outputs/omission/summary.md`, the figures
and every `paper/tables/*.tex` from the saved stores. Later GPU queues (`om_queue3.sh`, `om_queue4.sh`,
`om_queue_int8_dashb.sh`) add the 7–8B models and the int8 DASH-B scoring. See `docs/omission.md` for the per-step
commands, implementation checks and probe settings.

## Paper

```bash
cd paper && latexmk -pdf main.tex                         # builds paper/main.pdf
cd .. && .venv/Scripts/python.exe scripts/om_package_paper.py
```

Every number in the paper's prose comes from the generated `paper/tables/macros.tex`, so nothing is typed by hand.
`om_package_paper.py` writes `release/where_omission_is_born_paper.zip`, a self-contained source package with the
compiled `.bbl` and PDF that builds as is on Overleaf or arXiv. The same sources give a byte-identical zip.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- `tests/test_fcct.py` covers numerical recovery, IRI normalisation and caching, real tiny-Transformer decoder
  integration, dataset isolation, download integrity and reporting.
- `tests/test_readback.py` covers metrics, bootstrap and stacking, split disjointness and the exact reproduction
  of the dev set, residual capture, the RePOPE label audit, the EAS test, DASH-B and image swaps.
- `tests/test_omission.py` covers token geometry, prefix-cached capture, the multi-instance probes and the analyses.

Engineering checks do not establish the reproduction of benchmark results. The trained 7B checkpoint check is
saved in `outputs/fcct_engineering_smoke.json`.

## Project layout

```text
fcct.py                       FCCT command line
src/fcct/                     Library code
  core.py, experiment.py,       FCCT tracing, IRI, provenance, reporting
  llava.py, report.py, ...
  vlm.py, qwen.py               Model backends (fp16/bf16 and LLM.int8)
  study.py                      Multi-model "rethink" stages (decoding comparison)
  rb_*.py                       Read-back study and audit
  om_*.py                       Omission study: views, capture, probes, analysis, CHAIR
scripts/                      Entry points: setup_fcct, readback_*, rethink*, om_*
configs/                      Frozen settings and published comparison values
tests/                        Unit tests for all three studies
docs/                         Per-study results and protocols; asset locks
docs/superpowers/specs/       Pre-registered designs, with amendment logs
docs/superpowers/plans/       Implementation plans
paper/                        LaTeX source; tables/ and figures/ are generated
release/                      Packaged paper (zip)
reports/, research_notes/     Novelty audit and related-work notes
FCCT_IRI_paper.md             Reference text of the reproduced paper
```

## Limitations

- **Probes give a lower bound.** "No detectable loss" holds for multi-instance linear probes; a stronger reader
  could find more.
- **Object presence on COCO only.** The coverage law needs COCO boxes and a spatial token grid, and the R1
  comparison is run on POPE, where answer AUROC is already 96–99.
- **Scale and setup.** Models are 3–8B, the 7–8B models run in LLM.int8, there is one prompt template, and captions
  are greedy.
- **FCCT.** The original author subset, corruption details and evaluation artifacts are needed to justify an exact
  reproduction claim.

Details are in each study's document and in the paper's limitations section.
