# Prior work decomposing training-free LVLM hallucination-mitigation gains into discrimination vs. calibration/bias vs. decoding protocol (novelty audit, coverage to 2026-11-24)

Claim under audit: "Training-free hallucination interventions do not improve discrimination (AUROC of present-vs-absent object under a correct yes/no logit readout); their POPE gains come from shifting the yes/no decision threshold (yes-ratio) and from the decoding protocol (sampling T=1 vs greedy)."

Evidence levels used below: **[READ]** = read in the paper's full text (arXiv HTML/PDF) via fetch; **[ABS]** = read from the arXiv abstract page only; **[SNIPPET]** = search-snippet level only, not verified in the paper.

## Q1. Which papers re-evaluate VCD/ICD/SID/OPERA/PAI etc. under controlled decoding, and do any use AUROC / threshold-free / calibration-aware evaluation?

### Takeaway
Four 2025-2026 papers directly audit contrastive-decoding (CD) gains: Mirage (NeurIPS 2025), Bendre et al. 2607.25196 (NeurIPS 2026 VLM4RWD workshop), Chen et al. 2611.30460 (arXiv, 23 Nov 2026) and Jayakumar & Thilak 2610.25964 (NeurIPS 2026 VLM4RWD workshop, on readout). Together they already publish the "yes-shift + APC/greedy" story for VCD/ICD/SID/AvisC. None reports the AUROC of the final yes/no logit margin for present vs. absent objects, baseline vs. intervention. The closest is 2607.25196, which reports a ranking AUC of the *contrastive shift* ("selectivity AUC") and probe AUCs. I found no re-evaluation of OPERA, PAI or other non-CD training-free methods (attention steering, representation editing) along these axes.

### Cited Findings

**P1. "The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs?"**, Hao Yin, Guangzong Si, Zilei Wang (USTC). arXiv 2504.10020. v1 April 2025, titled "...Fails to Address Multimodal Hallucination"; later versions were retitled. Accepted at NeurIPS 2025 (poster). [READ, v3 HTML]
- Methods: VCD, ICD, SID (HALC and VaLiD are mentioned in related work only). Models: LLaVA-v1.5-7B and 13B, Qwen-VL-Chat-7B. Benchmarks: POPE (COCO, GQA, A-OKVQA × random, popular, adversarial), MME, CHAIR, NoCaps, LLaVA-Bench — [arXiv HTML v3](https://arxiv.org/html/2504.10020v3); venue: [NeurIPS 2025 poster](https://nips.cc/virtual/2025/poster/115342), [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/2f89a23a19d1617e7fb16d4f7a049ce2-Abstract-Conference.html)
- Metrics: accuracy and "Yes (%)" in the main tables, with F1 only in appendix tables. **No AUROC, ROC, threshold-free metric, or calibration/ECE** — [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)
- Spurious baselines:
  - Prompt-Based Adjustment (PBA) appends "Answer Yes if possible" (the introduction words it "Whenever possible, please select Yes").
  - Output Layer Modification (OLM): when |p(Yes) − p(No)| < τ, the prediction is "forcibly set to 'Yes.'" This is a margin-band override, not a constant logit bias. τ is not given numerically in the fetched text.
  - Source: [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)
- Decoding protocol: "the adaptive plausibility constraint accounts for nearly all the performance gains attributed to contrastive decoding"; under APC "the sampling strategy reduces to a greedy search"; "Among the excluded candidates is the option 'Yes.'" They also run a Sample† control (sampling with APC alone) — [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)
- Key claims: "The performance improvements observed on POPE Benchmark are largely driven by two misleading factors"; "entirely unrelated to its intended goal of mitigating hallucinations"; "contrastive decoding methods do not alleviate hallucinations in any meaningful way" — [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)
- CHAIR, greedy setting, LLaVA-1.5 (lower is better):

  | Method | CHAIR-S | CHAIR-I |
  |---|---|---|
  | Greedy | 21.6 | 7.2 |
  | VCD | 25.4 | 8.1 |
  | SID | 24.9 | 7.5 |

  Source: [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)

**P2. "Rethinking the Effectiveness of Contrastive Decoding in Mitigating Hallucinations in MLLMs"**, Arnav Bendre, Guneesh Gupta, Shreyansh Modi, Kavish Grover, Chayan Aggarwal (IIT Roorkee). arXiv 2607.25196, v1 28 Jul 2026, v2 3 Oct 2026. Comments field: "NeurIPS VLM4RWD 2026". The v2 note says the reproduction component was removed and the paper substantially rewritten. A search result shows an earlier HTML title "Rethinking CD: A Reproducibility Study and Extension on the Ineffectiveness of Contrastive Decoding at Mitigating Object Hallucinations in MLLMs" [SNIPPET]. [READ, v2 HTML + abs]
- Venue and dates: [arXiv abs](https://arxiv.org/abs/2607.25196); earlier title: [v1 HTML search result](https://arxiv.org/html/2607.25196v1)
- Methods: VCD, ICD, SID, plus controls: APC-S (sampling with APC but no contrastive term) and a Gaussian "structureless noise" proxy. Models: LLaVA-v1.5-7B, Qwen2.5-VL-7B-Instruct, InternVL3-8B. Benchmarks: POPE (COCO, A-OKVQA, GQA × 3 splits), CHAIR (500 COCO images), LLaVA-Bench-in-the-Wild — [arXiv HTML](https://arxiv.org/html/2607.25196)
- **Selectivity AUC.** Defined on "Yes" answers ranked by −Δℓ, the amount CD pushes away from Yes. It is the probability that a hallucinated question ranks above a correct-positive one, and "equals 0.5 when the shift is unrelated to hallucination."
  - Values (LLaVA-1.5-7B, POPE-COCO): VCD 0.523, ICD 0.639, SID 0.691. An oracle shift reaches about 0.885-0.889.
  - The authors attribute ICD and SID being above chance to mean shifts: "Neither method performs the correction its AUC suggests."
  - This is an AUC of the *intervention's shift*, **not** the AUROC of the final yes/no margin for present vs. absent, baseline vs. method.
  - Source: [arXiv HTML](https://arxiv.org/html/2607.25196)
- **Amateur-pass presence-probe AUC.** A logistic probe on amateur-pass hidden states, 5-fold out-of-fold AUC: VCD 0.777, ICD 0.940, SID 0.799. The expert-pass probe reaches 0.958 at layer 8. "Every amateur still encodes object presence almost as well as the expert" — [arXiv HTML](https://arxiv.org/html/2607.25196)
- **Scalar-bias sweep (App. C.3).** One constant is added to every expert Yes/No margin and swept over [−6, 6] log-odds; b = 0 is greedy. "A single tuned constant outperforms every contrastive method."
  - Best constant: about 86.9% POPE accuracy. Best CD method (SID): 85.9%. Greedy: 85.49%.
  - "this accuracy is obtained without any information about the image"
  - Source: [arXiv HTML](https://arxiv.org/html/2607.25196)
- Greedy vs. sampling: greedy is the reference condition, and sampling uses τ = 1.0. The greedy-vs-sampling argument is made for **captioning**, not POPE.
  - CHAIR-S, LLaVA-1.5-7B: Sample 57.4, VCD 57.2, SID 51.8, APC-S 53.4, Greedy 50.0. "No contrastive method matches plain greedy decoding on any model in CHAIR results."
  - On POPE, CD is compared against greedy only.
  - Source: [arXiv HTML](https://arxiv.org/html/2607.25196)
- Key claims:
  - "The contrastive shift is unrelated to hallucination status at every layer of the network"
  - "does not correct hallucination at the point where the answer is decided"
  - "the gains in captioning come instead from a constraint that narrows sampling towards greedy decoding"
  - "an unstructured perturbation of the same magnitude performs at least as well"
  - "a change in decoding behaviour rather than evidence of hallucination mitigation"
  - Source: [arXiv HTML](https://arxiv.org/html/2607.25196)
- Not reported: calibration/ECE. Within the fetched text, I saw no AUROC of the final decision margin — [arXiv HTML](https://arxiv.org/html/2607.25196)

**P3. "Rethinking the Evaluation of Contrastive Decoding for Hallucination Mitigation in Multimodal Large Language Models"**, Ting Chen (SMU), Geng Li and Guohao Chen (NTU), Hanjia Lyu (SMU). arXiv 2611.30460v1, dated 23 Nov 2026, preprint with no venue stated. [READ, first ~100k characters of HTML]
- Methods: VCD, ICD, SID, AvisC. Models: LLaVA-1.5-7B and 13B, InstructBLIP-Vicuna-7B and 13B. Benchmarks: the new CONCOR (2,000 COCO images, 5-option MCQ), POPE, AMBER, CHAIR — [arXiv HTML](https://arxiv.org/html/2611.30460)
- Metric: Contrastive Grounding Margin, CGM(g,h) = Δg − Δh with Δw = ℓo(w) − ℓd(w). Logits are taken before APC filtering and averaged over 5 answer permutations. POPE Table 1 reports TPR, FPR, Yes/No accuracy and "Overall YR" (yes-ratio). **No AUROC, ECE or calibration metrics, and no threshold-tuned baseline** (PBA/OLM are discussed, not run) — [arXiv HTML](https://arxiv.org/html/2611.30460)
- Decoding: CONCOR uses sampling (T = 1, top-p 1, top-k 0). Appendix C.3 compares APC β = 0.1 against β = 0 on POPE and AMBER. **No greedy comparison is reported** — [arXiv HTML](https://arxiv.org/html/2611.30460)
- Key claims:
  - Obs. 1: "downstream improvements can arise from decoding constraints rather than solely from contrastive reweighting"
  - Obs. 3: "aggregate discriminative scores can favor a method exhibiting a stronger affirmative-answer bias"
  - Abstract: some methods "consistently favor ground-truth candidates, whereas others produce strong corrections but also introduce more errors"
  - Source: [arXiv HTML](https://arxiv.org/html/2611.30460)
- The only prior critique of CD evaluation it cites is Mirage. It does not cite 2607.25196 within the portion read — [arXiv HTML](https://arxiv.org/html/2611.30460)

**P4. "Token-Set Choice Confounds POPE: A Systematic Audit of Yes/No Extraction in VLM Hallucination Evaluation"**, Kesav Kumar Jayakumar, Karthigeyan Thilak. arXiv 2610.25964: v1 19 Oct 2026, v3 23 Oct 2026. Comments: "NeurIPS 2026 VLM4RWD". [READ, full PDF text]
- Venue and dates: [arXiv abs](https://arxiv.org/abs/2610.25964); code: [GitHub](https://github.com/Kesav2k04/ugaa-research)
- Readout finding: a two-token readout (IDs 3582/1217) is never generated by LLaVA-1.5-7B in 9,000 greedy questions; the model emits " Yes"/" No" (3869/1939). The 8-token readout gives adversarial F1 0.8221, a 6.13-point shift. "That 6.13-point adversarial shift exceeds the adversarial gain reported by five of the six papers we surveyed. None of them states its readout" — [arXiv PDF](https://arxiv.org/pdf/2610.25964)
- Yes-rate: the two-token readout "buys recall on the adversarial split through a 0.760 yes-bias, not accurate detection" — [arXiv PDF](https://arxiv.org/pdf/2610.25964)
- Nine inference-time corrections on POPE-adversarial: six grounding/CLIP-gated yes-suppressions, a uniform yes-suppression control, generation-midpoint gating, and VCD-noise.
  - None beat the corrected baseline. VCD-noise reached F1 0.8169, uniform suppression 0.8110.
  - "Every yes-suppression variant buys 1.5 to 6.0 precision points at a cost of 3.0 to 5.8 recall points"
  - Source: [arXiv PDF](https://arxiv.org/pdf/2610.25964)
- Not reported: AUROC/AUC of the yes/no margin (a full-text grep found no "AUROC"), calibration, or sampling. Everything is greedy, and the main run uses 4-bit NF4 quantization — [arXiv PDF](https://arxiv.org/pdf/2610.25964)

**Related evidence on decoding-protocol confounds**
- The SID paper itself (ICLR 2025) reports that in POPE random settings CD methods slightly underperform greedy, while under sampling they clearly beat plain sampling. [SNIPPET] — [SID arXiv 2408.02032](https://arxiv.org/html/2408.02032v3)
- An attention-calibration paper warns that OPERA results come from beam search while other baselines use greedy, so the numbers are not directly comparable. [SNIPPET] — [arXiv 2502.01969](https://arxiv.org/html/2502.01969)
- Zhang et al., "Debiasing Multimodal Large Language Models (via Penalization of Language Priors)", arXiv 2403.05262 (v3 Aug 2025). [SNIPPET]
  - Argues that default decoding configurations distort evaluation and that per-model temperature/top-p/top-k search beats published numbers.
  - Proposes post-hoc affine calibration, so that an image-free input gives roughly uniform answer scores. This is a contextual-calibration/bias-shift remedy for yes/no and MCQ tasks.
  - Source: [arXiv 2403.05262v3](https://arxiv.org/html/2403.05262v3)

**Other reassessments (different axis)**
- "Does Playing it Safe Count as Faithfulness? Reassessing LVLM Hallucination Mitigation Methods", Fazli, Mansouri, Marvania, Zhu. arXiv 2609.01888, 1 Sep 2026, no venue. [ABS]
  - Six inference-time methods, three LVLMs, four benchmarks plus MMStar. The abstract does not name them.
  - Claims that "methods that lower hallucination rates also reduce object recall, visual coverage, or response detailedness" and that current evaluation "may overestimate progress by rewarding conservative generation."
  - No yes-ratio, AUROC, calibration or decoding-protocol content is visible in the abstract.
  - Source: [arXiv abs](https://arxiv.org/abs/2609.01888)

### Inferences
- The "threshold shift explains POPE gains" sub-claim is **already published for contrastive decoding** (VCD/ICD/SID) by Mirage (PBA/OLM) and, more sharply, by 2607.25196. The latter shows a single scalar log-odds constant beating every CD method on POPE — the same one-parameter baseline the claim implies.
- The "decoding protocol" sub-claim is published in two forms: Mirage (APC collapses sampling to greedy, on POPE) and 2607.25196 (APC narrows sampling toward greedy, on CHAIR/LLaVA-Bench). What is **not** published is a direct sampling-T=1 vs. greedy decomposition of *POPE* gains across many training-free method families.
- The "correct readout" qualifier is anticipated by 2610.25964, which shows readout choice alone moves POPE F1 by up to about 6 points and changes the yes-rate. Novelty for the target paper should not rest on readout correctness.

### Gaps
- I found no paper that reports **AUROC (or any threshold-free metric) of the final yes/no logit margin, present vs. absent object, for baseline vs. intervention** on POPE or AMBER. Searches for AUROC, threshold-free and calibration in combination with hallucination mitigation and POPE returned only method papers and detection papers.
- I found no controlled re-evaluation of **OPERA, PAI, VTI/ITI-style steering, attention-recalibration methods (AvisC appears only in P3), DoLa, or HALC** along the discrimination/threshold/protocol axes. Absence is search-based, not proof.
- 2607.25196's appendix (characters 100k+) held only the checklist. I did not see a table of the final-margin AUROC; the scalar-bias numbers come from the main fetch.
- 2611.30460 beyond character 100,000 was not read.

## Q2. Has anyone shown that a one-parameter bias/threshold shift (or "answer yes if possible" prompt, or temperature change) matches published method gains?

### Takeaway
Yes, for CD and for preference-optimization (PO) training. Mirage (prompt and margin-band override), 2607.25196 (single scalar log-odds sweep beats all CD methods) and "Say Less, Hallucinate Less?" 2611.23179 (yes-ratio-matched constant reproduces PO-model POPE accuracy within 0.8 points) all show it. A temperature-only baseline matching gains is covered implicitly by the greedy-vs-sampling results (Mirage, 2607.25196), not as a tuned-temperature baseline.

### Cited Findings
- **Mirage, PBA:** appending "Answer Yes if possible" plus OLM (forcing "Yes" when |p(Yes) − p(No)| < τ) yields POPE gains comparable to VCD/ICD/SID without mitigating hallucination — [arXiv HTML v3](https://arxiv.org/html/2504.10020v3)
  - Note the direction: in Mirage, CD's POPE gain is attributed to a **shift toward "Yes"**, because base LLaVA-1.5 under their protocol is under-yes. In 2610.25964 the opposite yes-bias (0.760) appears under a faulty readout.
  - Implication: the direction of the beneficial shift depends on readout and protocol.
  - Sources: [Mirage](https://arxiv.org/html/2504.10020v3); [Token-Set](https://arxiv.org/pdf/2610.25964)
- **2607.25196:** "A single tuned constant outperforms every contrastive method." Best constant about 86.9% vs. SID 85.9% vs. greedy 85.49% POPE accuracy (LLaVA-1.5-7B, POPE-COCO); "obtained without any information about the image" — [arXiv HTML](https://arxiv.org/html/2607.25196)
- **"Say Less, Hallucinate Less? Diagnosing and Restoring Object Coverage in Preference-Optimized Vision-Language Models"**, Hansang Lee (Seoul Women's University). arXiv 2611.23179v1, 17 Nov 2026, no venue. [READ]
  - Methods: PO checkpoints RLAIF-V, CHAIR-DPO, CSR, HA-DPO (training-based, *not* training-free), all on a LLaVA-1.5-7B base.
  - Setup: "We add one constant to the yes versus no log-odds of the base model so that its yes ratio matches" each PO model. The constant is cross-fitted on image halves.
  - Result: PO accuracy is within 0.79 points of the yes-matched base on all 4 models × 3 splits, with 94.1-99.4% answer agreement. Example Δ for RLAIF-V on random: −0.12 [−0.53, 0.24].
  - Discussion: "the analogue of earlier stopping is a shift of the yes ratio"; "POPE accuracy should be reported with the yes ratio."
  - Not reported: AUROC of POPE log-odds (the only AUC is for its category-restoration selector, 0.68-0.69) and calibration. Everything is greedy.
  - Source: [arXiv HTML](https://arxiv.org/html/2611.23179v1)
- **2610.25964:** a "Uniform yes-suppression" control (fixed suppression on every question) is included "to quantify how much movement is signal-driven versus a static yes-bias correction." Signal-gated variants did not clearly beat it on F1 (0.811 vs. 0.810-0.817), and none beat the baseline — [arXiv PDF](https://arxiv.org/pdf/2610.25964)
- **2611.30460:** discusses PBA/OLM as an "affirmative-answer shortcut" but does not run a threshold baseline — [arXiv HTML](https://arxiv.org/html/2611.30460)

### Inferences
- The yes-ratio-matched or tuned-constant baseline as a control for POPE gains is **now established** for (a) CD methods (2607.25196, Mirage) and (b) DPO/PO training (2611.23179). A paper presenting it as new would be scooped. Applying it **systematically across non-CD training-free families**, and pairing it with threshold-free AUROC to show the margin ranking is unchanged, appears unpublished.
- 2611.23179's cross-fitted yes-ratio matching is the methodologically closest precedent for a "matched-yes-ratio baseline". It should be cited, even though it targets training-based methods.

### Gaps
- No paper found that tunes **temperature alone** as a baseline matching method gains on POPE.
- I could not confirm whether Mirage's OLM τ was tuned per model or split (no number in the fetched text).

## Q3. Calibration / ECE / yes-bias of LVLMs on POPE/AMBER/HallusionBench, and interaction with mitigation methods

### Takeaway
Yes-ratio reporting is common (POPE, MARINE, V-DPO, Mirage, 2608.11024). Several papers show that VCD/ICD *raise* yes-ratio or FPR while F1 stays flat. However, I found **no paper that reports ECE/Brier/reliability for yes/no answers on POPE or AMBER before vs. after mitigation**. Separately, detection papers show that yes-probability already discriminates hallucinated objects well (AUROC about 0.90-0.95), which supports the premise that discrimination is high and the operating point is the issue — but it is not framed as a mitigation audit.

### Cited Findings
- "When Visual Signals Mislead: A Mechanistic Study of Attribute Hallucination in VLMs", Zhang, Zhan, Wang (Zhejiang University). arXiv 2608.11024v1, 11 Aug 2026. [READ]
  - Table I caption: "VCD/ICD Yes-Ratio increases reveal worsening yes-bias masked by stable F1/Accuracy."
  - Example, LLaVA-1.5-7B color attribute (F1 / YR / FPR, %): baseline 67.8 / 62.6 / 47.2, VCD 68.1 / 64.8 / 51.3, ICD 67.9 / 66.1 / 51.3.
  - Greedy only. No AUROC.
  - Source: [arXiv HTML](https://arxiv.org/html/2608.11024)
- The original POPE paper reports LLaVA, MultiModal-GPT and mPLUG-Owl answer "Yes" near 99% of the time [SNIPPET] — [arXiv 2305.10355](https://arxiv.org/pdf/2305.10355)
- MARINE (arXiv 2402.08680) reports POPE yes-ratio, treats 50% as ideal, and claims its training-free guidance moves the ratio toward 50% [SNIPPET] — [arXiv 2402.08680](https://arxiv.org/html/2402.08680v2)
- "Measuring the Measurers" (HQM, arXiv 2406.17115) attributes POPE's inconsistency to response bias: some models show acquiescence (yes), others dissent (no) [SNIPPET] — [arXiv 2406.17115](https://arxiv.org/pdf/2406.17115)
- H-POPE (arXiv 2411.04077) finds a yes-skew for existence questions but a no-lean for attribute questions [SNIPPET] — [arXiv 2411.04077](https://arxiv.org/html/2411.04077v1)
- CLOSE (arXiv 2611.28589) [SNIPPET]
  - Yes-probability separates hallucinated vs. real objects with AUROC 0.90-0.95 on LLaVA-1.5-7B and Qwen3-VL-8B (COCO, AMBER).
  - Probabilities "lack a common scale across models," so CLOSE sets thresholds by rank/quantile.
  - Says it does not act on yes/no benchmarks such as POPE and RePOPE.
  - Source: [arXiv 2611.28589](https://arxiv.org/html/2611.28589)
- BCEA (arXiv 2606.16667) reports verifier AUROC on POPE random/popular/adversarial splits (e.g., LLaVA-NeXT random 0.56 → 0.72 with evidence acquisition). This is a verifier/abstention AUROC, not a mitigation audit [SNIPPET] — [arXiv 2606.16667](https://arxiv.org/pdf/2606.16667)
- HALP (arXiv 2603.05465): hidden-state probes detect hallucination before decoding, up to 0.93 AUROC [SNIPPET] — [arXiv 2603.05465](https://arxiv.org/html/2603.05465v1)
- VL-Calibration (arXiv 2604.09529) reports ECE for verbalized confidence on reasoning tasks, not POPE [SNIPPET] — [arXiv 2604.09529](https://arxiv.org/pdf/2604.09529)
- "Overconfidence is Key" (arXiv 2405.02917) finds GPT-4V and Gemini overconfident, using verbalized confidence on recognition tasks [SNIPPET] — [arXiv 2405.02917](https://arxiv.org/pdf/2405.02917)

### Inferences
- The calibration angle is **open**. I found no published ECE, Brier or reliability analysis of LVLM yes/no outputs on POPE, AMBER or HallusionBench comparing baseline vs. training-free interventions.
- High baseline yes-probability AUROC (CLOSE, HALP, the 2607.25196 probes at 0.958) is indirect published support for "discrimination is already high and the bottleneck is the operating point". The specific test — intervention AUROC ≈ baseline AUROC under a correct readout — is not published.

### Gaps
- No HallusionBench-specific calibration and mitigation analysis was found.
- Details for MARINE, HQM and H-POPE are snippet-level and need verification before citation.

## Q4. Critiques of POPE itself (yes-bias, saturation, label noise, distractors)

### Takeaway
POPE has well-documented problems:
- label noise (RePOPE; POPE-R)
- weak negatives and distractors (HOPE; THRONE)
- response bias (HQM; H-POPE)
- readout sensitivity (2610.25964)

None of these re-evaluates training-free mitigation methods on label-corrected POPE. RePOPE re-ranks base models only, as far as was verified.

### Cited Findings
- **RePOPE: Impact of Annotation Errors on the POPE Benchmark**, Yannic Neuhaus, Matthias Hein (University of Tübingen). arXiv 2504.15707, April 2025. [SNIPPET + HTML snippet]
  - Among "Yes" questions: "9.3% label errors and 13.8% ambiguous cases". Among "No" questions: 1.7% wrong and 4.3% ambiguous.
  - Re-annotates all 500 images; model rankings shift.
  - Per a secondary summary, random-subset false positives roughly double under RePOPE.
  - Code: github.com/YanNeu/RePOPE.
  - Sources: [arXiv HTML](https://arxiv.org/html/2504.15707v1), [HF page](https://huggingface.co/papers/2504.15707), [Liner summary](https://liner.com/review/repope-impact-annotation-errors-on-pope-benchmark)
- Asymmetric label noise (more errors on "Yes" items) directly biases yes-ratio-sensitive comparisons. This is relevant to any threshold-shift argument — inference from [RePOPE](https://arxiv.org/html/2504.15707v1)
- **POPE-R:** cleaned POPE annotations (incorrect and ambiguous ones fixed) in "Interpreting and Mitigating Hallucination in MLLMs through Multi-agent Debate", arXiv 2407.20505 [SNIPPET] — [arXiv 2407.20505](https://arxiv.org/pdf/2407.20505)
- **HOPE:** "What Makes 'Good' Distractors for Object Hallucination Evaluation in LVLMs?", Xie et al., arXiv 2508.06530, Aug 2025. [SNIPPET]
  - Argues POPE's sampling ignores image-specific information and is becoming outdated.
  - Uses category, content-aware (CLIP) and description-based distractor search.
  - Reports lowering model precision by 9-23%.
  - Dataset: 3,000 yes/no questions on 500 COCO images.
  - Sources: [arXiv HTML](https://arxiv.org/html/2508.06530v1), [HF dataset](https://huggingface.co/datasets/MM-Hallu/HOPE/blob/main/README.md)
- **THRONE** (arXiv 2405.05256): POPE's 500-image negative sampling underestimates hallucination; extending to all of COCO drops performance across 11 models [SNIPPET] — [arXiv 2405.05256](https://arxiv.org/pdf/2405.05256)
- **HQM / "Measuring the Measurers"** (arXiv 2406.17115): a benchmark-quality audit that flags POPE response-bias inconsistency [SNIPPET] — [arXiv 2406.17115](https://arxiv.org/pdf/2406.17115)
- **Readout:** 2610.25964 (see Q1, P4) — [arXiv PDF](https://arxiv.org/pdf/2610.25964)

### Inferences
- A threshold-free (AUROC) analysis is partly robust to POPE's yes-bias and threshold issues, but **not** to RePOPE's label noise. Label errors concentrated on "Yes" items cap the achievable AUROC and could mask small discrimination gains. A novelty-safe paper should report AUROC on both POPE and RePOPE labels; no such dual evaluation of mitigation methods was found.

### Gaps
- "POPEv2" was not found under that name; it may not exist or may be indexed differently.
- No direct evidence on POPE "saturation" was found. The closest is H-POPE's best accuracy of about 76.8% vs. 88.7% on POPE-random [SNIPPET] — [H-POPE](https://arxiv.org/html/2411.04077v1)
- Venues for RePOPE and HOPE were not verified.
- I did not verify whether RePOPE evaluated any mitigation method; snippets mention only open-weight VLMs.

## Summary for the novelty audit: which sub-claims are already published vs. unpublished (as of 2026-11-24)

### Takeaway
"POPE gains of CD come from a yes-shift" and "APC/greedy decoding explains CD gains" are **published** (Mirage, NeurIPS 2025; 2607.25196; 2611.30460). "A one-constant log-odds shift matches the gains" is **published** for CD (2607.25196) and PO training (2611.23179). "Readout choice confounds POPE" is **published** (2610.25964). The unpublished part is the threshold-free core: showing with AUROC of the correct yes/no margin that interventions leave present-vs-absent discrimination unchanged. Also unpublished: extending the decomposition beyond CD to other training-free families with an explicit POPE sampling-T=1 vs. greedy factor, and any calibration (ECE) analysis.

### Cited Findings
- Published: yes-shift explains CD's POPE gains (VCD/ICD/SID; LLaVA-1.5-7B/13B, Qwen-VL) — [Mirage](https://arxiv.org/html/2504.10020v3)
- Published: APC reduces sampling to greedy and drives CD gains — [Mirage](https://arxiv.org/html/2504.10020v3); for captioning, [2607.25196](https://arxiv.org/html/2607.25196); APC β ablation, [2611.30460](https://arxiv.org/html/2611.30460)
- Published: a single tuned scalar log-odds constant beats all CD methods on POPE — [2607.25196](https://arxiv.org/html/2607.25196)
- Published: a yes-ratio-matched constant reproduces PO models' POPE accuracy within 0.8 points — [2611.23179](https://arxiv.org/html/2611.23179v1)
- Published: the CD shift is uninformative about hallucination status (VCD selectivity AUC 0.523), and probes show the model still encodes presence (AUC up to 0.958) — [2607.25196](https://arxiv.org/html/2607.25196)
- Published: readout token-set choice shifts POPE F1 by up to about 6 points and the yes-rate to 0.760 — [2610.25964](https://arxiv.org/pdf/2610.25964)
- Published: VCD/ICD raise yes-ratio and FPR on attribute questions while F1 stays flat — [2608.11024](https://arxiv.org/html/2608.11024)

### Inferences (unpublished sub-claims, to the best of this search)
1. **AUROC of the final, correctly read-out yes/no logit margin (present vs. absent), baseline vs. intervention, showing ΔAUROC ≈ 0.** Not reported by Mirage, 2611.30460, 2610.25964, 2611.23179 or 2608.11024. 2607.25196 reports related but different AUCs (of the shift, and of probes). **This is the most defensible novelty**, but reviewers will see 2607.25196's selectivity AUC as close. The audit should explicitly contrast: AUC of Δ (2607.25196) ≠ AUROC of the post-intervention margin.
2. **Coverage beyond contrastive decoding.** No paper found applies the discrimination/threshold/protocol decomposition to OPERA, PAI, attention-steering, representation-editing (VTI/ITI-style) or AvisC-style methods. 2611.30460 includes AvisC but has no AUROC and no greedy comparison. 2609.01888 covers six methods but on an informativeness axis.
3. **Explicit POPE decomposition into sampling T=1 vs. greedy across methods.** Mirage shows APC→greedy on POPE for CD only. 2607.25196 makes the sampling argument for captioning and compares POPE to greedy only. A per-method additive decomposition (protocol effect + threshold effect + residual discrimination effect) appears unpublished.
4. **Calibration (ECE/Brier) of yes/no outputs before and after mitigation**: not found.
5. **Label-noise-robust variant** (AUROC on RePOPE labels for mitigation methods): not found.
6. **Multi-family model coverage.** Prior audits use LLaVA-1.5, Qwen-VL, InstructBLIP, Qwen2.5-VL and InternVL3 (2607.25196 has the widest coverage). Novelty from model breadth alone is weak.

### Gaps
- Coverage relies on web search plus full-text reads of five key papers. OpenReview ICLR 2026/2027 submissions and ACL Anthology 2026 were not exhaustively browsed, so an unindexed workshop paper could exist.
- The provenance of 2607.25196's v1 title ("Rethinking CD: A Reproducibility Study and Extension...") is snippet-only. Its v1 contained a reproduction of Mirage, so it may be indexed as a reproducibility-track submission.
- 2611.30460 was posted 23 Nov 2026, the day before this audit. Later versions may add AUROC-style analyses, so re-check before submission.
