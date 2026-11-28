# Related work for the omission-flow paper (checked 2026-11-29)

## Closest prior work

- **Shi, Gan, Jiang. "Why VLMs Miss Small Objects, and When Zooming In Is Safe."** arXiv 2610.09313 (v1 7 Oct 2026, v3 30 Oct 2026, preprint).
  - Defines a per-object scale S = m·s/t: box scale × resampling / token size, computed from interface rules.
  - Fits recall vs log S logistically (S50 between <0.3 and 1.28), with a model-specific threshold.
  - Evaluation setup:
    - Black-box: 12 mostly closed API models plus Gemma 4 and Qwen3-VL-235B.
    - Data: architectural drawings, FloorPlanCAD and FSC-147 (counting / pointing).
    - No COCO/POPE, no LLaVA-1.5, InternVL or Qwen2.5-VL.
    - No internal probing ("we study the scale, content and cost of a call").
    - No hallucination / FPR, AUROC, RePOPE, DASH-B or CHAIR.
    - No universality test.
  - Their zoom rule: split at S* = 1.5, never zoom out. It needs boxes or target size and is not uncertainty-gated. Cost is 3.1–8.6× tokens.
  - **Our difference:**
    - Exact processor token geometry on open VLMs.
    - Internal stage-wise localisation (R1/R4).
    - Natural images with RePOPE/DASH-B.
    - The false-positive cost of more tokens (R3).
    - A cross-model universality LRT.
    - The HF LLaVA centre-crop artefact.
    - A label-free escalation test (EBR).
- **Zhang et al. "MLLMs Know Where to Look" (ViCrop).** ICLR 2025, arXiv 2502.17422.
  - Accuracy drops for small subjects, and an intervention shows the link is causal.
  - Attention/gradient maps localise correctly even when the answer is wrong, and a crop fixes it.
  - Training-free.
- **Fu, Bonnen, Guillory, Darrell. "Hidden in plain sight: VLMs overlook their visual representations."** arXiv 2506.08008.
  - On vision-centric tasks (depth, correspondence) VLMs score below their own encoders.
  - The gap is attributed to the LLM's use of visual information, not to degradation of the representations.
  - **Contrast with our R1** for object presence (to be filled from the results).
- **HF LLaVA-1.5 preprocessing.** llava-hf/llava-1.5-7b-hf discussion #18: "image processing is different from the github version" (centre crop vs pad).
  - Community-known, not quantified.
  - We quantify it: the share of POPE true misses that are out of view.
  - URL: https://huggingface.co/llava-hf/llava-1.5-7b-hf/discussions/18
- **"From Pixels to Tokens: Revisiting Object Hallucinations in LVLMs."** arXiv 2410.06795.
- **"Towards Interpreting Visual Information Processing in VLMs."** ICLR 2025, arXiv 2410.07149.
  - Object identification drops by over 70% when object-specific tokens are removed.
- **Adaptive resolution / escalation:** (2611.26902 "Perceive Once, Escalate on Demand" could not be verified on 2026-11-29; not cited)
  - AwaRes, arXiv 2603.16932.
  - CARES (ACL 2026), a query-aware resolution selector.
  - "Perceive Once, Escalate on Demand," arXiv 2611.26902: a confidence-gated small→large VLM cascade with a 10–40% budget.
  - HiRED, arXiv 2408.10945 (token dropping).
- **Omission vs fabrication:** "Two Causes, Not One," arXiv 2509.00371 (see `research_notes/LVLM hallucination novelty audit/omission_false_negatives.md`).

## Benchmarks and models (bib keys used in paper/sections/method.tex)

- liu2024llava15: Improved Baselines with Visual Instruction Tuning, CVPR 2024, arXiv 2310.03744.
- bai2025qwen25vl: Qwen2.5-VL Technical Report, arXiv 2502.13923.
- zhu2025internvl3: InternVL3, arXiv 2504.10479.
- dettmers2022llmint8: LLM.int8(), NeurIPS 2022, arXiv 2208.07339.
- li2023pope: Evaluating Object Hallucination in LVLMs (POPE), EMNLP 2023, arXiv 2305.10355.
- neuhaus2025repope: RePOPE, arXiv 2504.15707.
- augustin2025dash: DASH, arXiv 2503.23573.
- rohrbach2018chair: Object Hallucination in Image Captioning, EMNLP 2018, arXiv 1809.02156.

**To verify before submission:** the arXiv ids of the benchmark/model entries above (listed from memory). Check each on arxiv.org.
