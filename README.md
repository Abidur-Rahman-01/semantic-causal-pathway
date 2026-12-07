# FCCT / IRI

Independent reconstruction of **Causal Tracing of Object Representations in Large
Vision Language Models: Mechanistic Interpretability and Hallucination Mitigation**,
[arXiv:2511.05923v3](https://arxiv.org/abs/2511.05923v3), AAAI 2026.

Implemented: LLaVA-1.5-7B FCCT causal tracing (3 components x 7 token groups x 32
layers), Intermediate Representation Injection (IRI), and paired POPE evaluation
under the paper's (VCD) decoding protocol. Full results and method details are in
[the reproduction guide](docs/fcct_reproduction.md) and `outputs/fcct/report/report.md`.

## Results (completed run)

* **FCCT (Fig. 3):** reproduced qualitatively. Last-token MHSA peaks in the middle
  layers (L13-16), the MLP shows a visual -> textual -> last-token progression, and
  hidden states shift from object-visual tokens (L0-10) to the last token (L15-31).
* **POPE baseline (Table 2, Regular):** within 1 pp on all six numbers.
  Accuracy 83.47 / 82.03 / 79.90 vs. paper 83.29 / 81.88 / 78.96 (random / popular / adversarial).
* **IRI gain:** not reproduced at the paper's scale. Paper equations with raw RR
  weights: +0.1 to +0.3 pp (not significant). Order-1 weights (paper "w/o RRs"):
  +1.1 to +1.8 pp (p < 0.003). Paper: about +6 pp.

## Follow-up study: where omission is born (branch `omission`)

A pre-registered study of object omission in four VLMs: LLaVA-1.5-7B, Qwen2.5-VL-3B/7B and InternVL3-8B. Its
findings:

- With supervision and metric matched, probes find no detectable encoder–LLM gap for object presence: no stage ranks presence better than the answer by the pre-registered margin.
- Miss probability follows a token-coverage law.
- Resolution acts as a causal knob.
- The uncertainty-gated escalation method that was pre-registered does not work, and the study reports it as negative.

Protocol, commands and verdicts: [docs/omission.md](docs/omission.md). Paper source: `paper/`.

## Run the experiment

```powershell
.\.venv\Scripts\python.exe fcct.py check
.\.venv\Scripts\python.exe -u fcct.py run
.\.venv\Scripts\python.exe -u fcct.py ablate --rr-weighting uniform --protocol vcd_sampling
```

`check` requires at least 14 GiB of free GPU memory; the run peaks at 13.8 GiB in FP16.
`run` traces, fits layer recovery rates, generates regular and IRI POPE answers under
both protocols (VCD sampling, greedy), and writes the report. Run the same command
after an interruption to resume. Code, configuration, package, or dataset changes
refuse resume. On one RTX 5080: tracing 3.5 h, each POPE protocol about 55 min.

The prepared dataset contains 500 tracing images with 1,371 object questions and
500 separate POPE images with 9,000 questions (VCD's copies of the POPE COCO files).
The image sets have zero overlap.

## Project files

```text
fcct.py                      Experiment command line
FCCT_IRI_paper.md             Paper reference
configs/fcct_llava15.json     Frozen experiment settings
configs/fcct_paper_targets.json Published comparison values
src/fcct/                    Tracing, IRI, data, provenance, and reporting
scripts/setup_fcct.py         Public asset downloads
scripts/smoke_fcct.py         Trained-checkpoint engineering check
tests/test_fcct.py            FCCT tests
docs/fcct_reproduction.md     Protocol, limitations, and detailed commands
docs/fcct_*lock.json          Downloaded asset checksums
data/fcct/                   Images, original annotations, and frozen manifests
outputs/fcct/                Scientific run artifacts, when generated
outputs/fcct_*.json           Engineering checks and readiness records
.venv/                       Python environment and pinned LLaVA cache
```

## Installation and assets

For a new Python 3.12 environment, install the appropriate PyTorch CUDA build first,
then install `requirements.txt`, which includes the pinned FCCT requirements.
The tested Windows build is PyTorch 2.7.0 with CUDA 12.8 (needed for RTX 50-series GPUs):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_fcct.py --paper --pope --annotations-fast --model
.\.venv\Scripts\python.exe fcct.py prepare --download-images
```

## Validation and results

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite tests numerical recovery, IRI normalization and cache handling, real tiny
Transformers decoder integration, dataset isolation, download integrity, and reporting.
A separate trained 7B checkpoint check is saved in `outputs/fcct_engineering_smoke.json`.
Engineering checks do not establish reproduction of the paper's benchmark results.

Completed scientific runs produce `outputs/fcct/report/report.md`,
`outputs/fcct/report/comparison.json`, `outputs/fcct/report/fcct_heatmaps.png`, and
`outputs/fcct/ablations/summary.json`.
The original author subset, corruption details, and evaluation artifacts are still
needed to justify an exact reproduction claim.
