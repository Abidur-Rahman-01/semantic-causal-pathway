# Where omission is born: stage-wise evidence flow in LVLMs

Branch `omission`. Spec and pre-registered rules R1–R5:
`docs/superpowers/specs/2026-11-28-omission-flow-design.md`. Everything below is the reproduction path; numbers
live in generated files only (`outputs/omission/summary.md`, `paper/tables/*.tex`).

## Question

When a vision-language model says "no" to an object that is in the image, at which stage does the evidence go
missing? The stages are the vision encoder (E), the projector (P), the decoder at the image positions (I at L/4,
L/2, 3L/4), the last token (Q) and the output (O). And is the visual token budget the cause?

| Rule | Claim it tests |
|---|---|
| R1 | Is the object's evidence present at a stage, and lost downstream (stage probe vs. output margin)? |
| R2 | Coverage law: P(miss) falls with log2(1 + visual tokens covering the object), on every model |
| R3 | Resolution is a causal knob: more tokens repair misses at matched label noise |
| R4 | Taxonomy of misses: out of view / under-tokenised / encoded-but-lost / ambiguous |
| R5 | EBR (evidence-budgeted re-reading): escalate uncertain items to the rich configuration at ≤ 1.5× cost |

## Models and configurations

| Model | Precision | Earlier config | Interventions |
|---|---|---|---|
| LLaVA-1.5-7B | fp16 | `base` (HF centre crop) | `pad` (original LLaVA pad), `tiles` (pad view + 2×2, 5 passes) |
| Qwen2.5-VL-3B | bf16 | `base` | `half`, `high` (×0.5 / ×2 pixels) |
| Qwen2.5-VL-7B | LLM.int8 | `base` | `half`, `high` |
| InternVL3-8B | LLM.int8 | `base` (tiled, processor default) | `low` (one tile) |
| Qwen2.5-VL-3B | LLM.int8 | `base`, margins only | quantisation control for the 7–8B models |

## Pipeline

```bash
# 1. token geometry (CPU)
.venv/Scripts/python.exe -u scripts/om_geometry.py
# 2. capture (GPU, resumable; prefix-cached; earlier configs are cross-checked against outputs/readback)
bash scripts/om_queue.sh                     # every model:config, sequential
# 3. probes, the int8 control, captions (GPU; two lanes)
bash scripts/om_queue2.sh
# 4. analysis (CPU)
.venv/Scripts/python.exe -u scripts/om_captions_eval.py
for m in llava qwen qwen7b internvl; do .venv/Scripts/python.exe -u scripts/om_analyze.py --model $m; done
for m in llava qwen qwen7b internvl; do .venv/Scripts/python.exe -u scripts/om_sensitivity.py --model $m; done
.venv/Scripts/python.exe -u scripts/om_followups.py
.venv/Scripts/python.exe -u scripts/om_report.py      # summary.md, figures, int8_control.json
.venv/Scripts/python.exe -u scripts/om_tables.py      # paper/tables/*.tex
```

Tests: `.venv/Scripts/python.exe -m unittest tests.test_omission`.

Final pass: `bash scripts/om_finalize.sh` runs on the CPU and regenerates everything that step 4 produces, from the
saved stores. It first runs the tests and `om_geometry.py --check`, which recomputes the token geometry of every
configuration and requires it to equal the saved files exactly.

### Implementation checks (recorded in each `run.json`)

- **Prefix caching.** The image prefix is run once and every question reuses its KV cache. Eight full uncached
  forwards per split are compared with the cached margins (Table `checks_cached`).
- **Read-back cross-check.** In each model's earlier configuration, every cached margin is compared with the
  uncached feature stores of the read-back study. fp16/bf16 must have ≥ 99.9% of items within tolerance. int8
  must have decision agreement ≥ 99%, mean |Δ| ≤ 0.3 and |ΔAUROC| ≤ 0.2. For int8 models, DASH-B (one question per image)
  is scored with uncached forwards in every configuration. The cached int8 path drifted from the uncached one there
  by up to 2.25 in margin. That was diagnosed on 151 items as int8 numerics, not a capture error; see the spec's
  amendment log.
- **int8.** LLM.int8 picks outlier columns from the whole call's activations, so cached and uncached int8 forwards
  differ slightly. Every configuration of a model therefore uses the same cached path.

### Probes

The MIL probes use log-sum-exp pooling over the object's tokens. They are fitted at full dimensionality with
L-BFGS. τ ∈ {mean, 4, 1, 0.25, 0.1, 0.05} and λ ∈ {1e-4, 1e-3, 1e-2} are selected on dev, warm-started along the
λ path. Supervision is "matched" (the POPE question's object). "Full" (all 80 labels) is fitted for E and P only,
as an upper estimate. `om_sensitivity.py` refits every probe whose λ falls at the grid edge on a grid extended to
1e-6 and reruns the analysis into `analysis_l2ext.json`. That run is descriptive; the pre-registered grid stays
primary.

`TokenSet` holds the token stores on the GPU when they fit (`--resident-gib`). Otherwise it streams pinned chunks
(`--chunk-tokens`). With 4096-d stores, streaming is I/O-bound, so fit P/I probes while the GPU is otherwise
free.

## Outputs

| Path | Content |
|---|---|
| `outputs/omission/<model>/<config>/<split>/` | ragged token stores and margins |
| `outputs/omission/<model>/<config>/probes/` | probe weights and dev selection (`*.json`, `*.npz`) |
| `outputs/omission/<model>/analysis.json` | R1–R5 with image-clustered bootstrap CIs (2000) |
| `outputs/omission/captions.json` | CHAIR, recall and the coverage law in captions |
| `outputs/omission/summary.md`, `figures/` | cross-model summary, figures |
| `paper/tables/*.tex` | every number the paper prints |
| `release/where_omission_is_born_paper.zip` | self-contained paper package: source, tables, figures, `.bbl`, PDF (`scripts/om_package_paper.py`) |

## Results

Full numbers with CIs: `outputs/omission/summary.md`, `paper/tables/*.tex`, the paper (`paper/main.pdf`). The
verdicts under the pre-registered rules:

| Rule | Verdict | Key evidence |
|---|---|---|
| R1 | **No detectable downstream loss, 4 of 4 models** | Every token stage ranks presence below the answer (E, matched supervision: −1.8 to −3.2 AUROC points). The last-token probe Q matches the answer within 0.5 points. Qwen2.5-VL-7B's Q beats the answer on small objects (+8.8 [+2.1, +14.0]); this is reported separately and is not part of the verdict. |
| R2 | **Coverage law holds, 10 of 10 configurations** | Slopes are negative with CI < 0 everywhere. Across the four models, one common slope fits (slope-only LRT p = 0.34) but intercepts differ, so a fully shared curve is rejected (p < 0.001). On area the models lie much further apart. Out of sample, coverage predicts the intervention's miss rate in 3 of 6 cases; it over-predicts the ×2 benefit and InternVL's one-tile cost. |
| R3 | **Removing tokens causes omission; adding them repairs at a price** | Halving Qwen's resolution: recall −15.3 (3B) and −14.6 (7B), FPR unchanged. InternVL with one tile: −3.8 [−6.0, −1.7]. LLaVA `tiles`: recall +21.0 but FPR +7.7. `pad` and ×2 give small gains that miss the pre-registered bar. |
| R4 | **"Not encoded" is the largest class in every model** | 45% for LLaVA, which also has 37% out of view through the HF centre crop; 65% / 78% for Qwen 3B / 7B; 74% for InternVL, but of only 19 misses. |
| R5 | **EBR does not work, 0 of 4 models (not claimed)** | Repaired misses and new false "yes" answers fall into the uncertainty band in similar shares. For InternVL none of the flips fall inside the band. |

Additional analyses:

- **Sensitivity.** With the L2 grid extended to 1e-6, no R1 verdict changes, and the largest change in any stage's ΔAUROC is 0.98 points (`analysis_l2ext.json`, paper Appendix).
- **int8 control.** Qwen2.5-VL-3B in int8 vs bf16: RePOPE +0.01, DASH-B −0.07 AUROC.
- **Captions.** The coverage law carries over to free generation: in all 8 of 8 captioned configurations the
  omission slope is negative with its CI below 0, ranging from −0.41 to −0.60. Recall changes with the richer view
  are LLaVA pad +1.4, Qwen-3B ×2 +2.1, Qwen-7B ×2 +0.9 and InternVL tiled +3.2. Only Qwen-3B's and InternVL's are
  above 0. No model shows a CHAIR_i change distinguishable from 0. InternVL's tiled view was captioned partly at
  batch 4 (see the spec's amendment log).
- **Reproducibility.** `om_finalize.sh` regenerated every number from the saved stores on 2026-12-07. The token
  geometry of all 12 configurations, recomputed from scratch, equals the saved files exactly.
