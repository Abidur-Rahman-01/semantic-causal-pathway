# Representation- and attention-level training-free hallucination interventions for LVLMs: method map and audit status (coverage to 2026-11-24)

Method note: I downloaded every method PDF from arXiv or the ACL Anthology and extracted the text with `pdftotext`. The decoding protocols, numbers and quotes below come from the paper text, except where a line says otherwise. "Adv" means the POPE MS-COCO adversarial split on LLaVA-1.5-7B (Acc / F1) unless noted. Lines marked **[computed]** are my own arithmetic on the published precision, recall and confusion-matrix numbers (balanced 50/50 split: yes-ratio = 0.5·R/P).

---

## Q1. What is the family of hidden-state, attention and injection interventions, and how does each one evaluate POPE?

### Takeaway
More than 20 methods published from 2024 to 2026 edit attention, hidden states or neurons, or inject intermediate representations. Nearly all of them report POPE only as accuracy and F1 at the model's default answer threshold. None of them reports AUROC on POPE, and none reports a yes-ratio as a standard column. CAST reports confusion matrices and VTI, ACG and DMAS report P/R, so FP/FN can be recovered for those. Many papers compare their method against a "Regular" baseline that one source paper labels as direct sampling (temperature 1). The same LLaVA-1.5-7B adversarial baseline row (78.96 / 77.57) is reused verbatim by ICT, FCCT/IRI, CAST, CRG and DMAS, even though several of them say they ran greedy decoding.

### Cited Findings

**Per-method records** (venue, mechanism, POPE decoding protocol, LLaVA-1.5-7B adversarial numbers, metrics reported)

- **IRI, from FCCT: "Causal Tracing of Object Representations in LVLMs: Mechanistic Interpretability and Hallucination Mitigation"** (Qiming Li, Zekai Ye, Xiaocheng Feng et al., HIT), arXiv 2511.05923, v1 submitted 8 Nov 2025, AAAI 2026 Oral according to the arXiv comments — [arXiv](https://arxiv.org/abs/2511.05923)
  - **Mechanism:** FCCT uses causal tracing to compute per-layer "Recovery Rates" for the MHSA and MLP outputs at the last token. IRI records those outputs at the top-k1=3 source layers and adds them, scaled by RR·α, to the top-k2=10 later target layers. It then rescales the result to the original L2 norm. For LLaVA-1.5-7B, α_a=0.26 and α_m=0.16 — [arXiv](https://arxiv.org/abs/2511.05923)
  - **Decoding protocol:** the paper does not state one. The extracted text contains no occurrence of "greedy", "sampling" or "temperature" — [arXiv](https://arxiv.org/abs/2511.05923)
  - **Adv:** Regular 78.96 / 77.57 → IRI 85.17 / 84.18 (+6.21 Acc). The baseline rows in the same table are VCD 80.88/81.33, OPERA 81.24/81.38, PAI 83.17/81.67 and VTI 82.57/82.11 — [arXiv](https://arxiv.org/abs/2511.05923)
  - **Tuning on the evaluation set:** the caption of the Table 6 ablation says "For each experiment, the parameter α_a and α_m is individually optimized to ensure fair comparison". These ablations were run on MS-COCO POPE — [arXiv](https://arxiv.org/abs/2511.05923)
  - **Metrics:** Acc and F1 only. No yes-ratio, FP/FN or AUROC — [arXiv](https://arxiv.org/abs/2511.05923)
- **PAI, "Paying More Attention to Image"** (Liu, Zheng, Chen), ECCV 2024, arXiv 2407.21771 — [ECVA PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10933.pdf)
  - **Mechanism:** amplifies the image-token attention in the attention heads, and subtracts the logits of a pure-text input (CFG-style).
  - **Decoding protocol:** evaluated under greedy, beam search and nucleus sampling. POPE results are averaged over splits (500 images × 6 questions per split). LLaVA single-turn: greedy 84.76 → 85.82 Acc (+1.06), nucleus 80.25 → 81.72 (+1.47). There is no adversarial breakdown.
  - **Metrics:** Acc and F1 only — [arXiv](https://arxiv.org/abs/2407.21771)
- **VTI, "Reducing Hallucinations in Vision-Language Models via Latent Space Steering"** (Sheng Liu, Haotian Ye, Lei Xing, James Zou), ICLR 2025, arXiv 2410.15778 — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b4008025c2182bfe16fcc8566ee14d64-Abstract-Conference.html)
  - **Mechanism:** visual and textual steering directions are precomputed from 50 examples and added to the vision-encoder and LLM hidden states.
  - **Decoding protocol:** "Regular" is beam search. α and β were grid-searched over {0.1…1.0}.
  - **Adv (Appendix B):** Regular 76.03 / 76.45 → VTI 82.57 / 82.11 (+6.54 Acc). The appendix reports P and R. **[computed]** yes-ratio goes from ~50.5% to ~47.4%.
  - **Metrics:** no AUROC — [arXiv](https://arxiv.org/abs/2410.15778)
- **ICT, "Image-Object Cross-Level Trusted Intervention"** (Junzhe Chen et al.), CVPR 2025, arXiv 2411.15268 — [arXiv](https://arxiv.org/abs/2411.15268)
  - **Mechanism:** SVM probes select attention heads, and image-level and object-level shift vectors are added to the outputs of those heads' `o_proj`.
  - **Training data for the shift vectors:** "1,500 QA pairs with 'Yes' responses from the COCO Random subset of the POPE dataset."
  - **Tuning:** a grid search over 16 configurations.
  - **Contradictory protocol:** the Table 1 caption says "Regular represents the setting where direct sampling is applied", but Appendix A says "we used greedy search to ensure reproducibility".
  - **Adv:** Regular 78.96 / 77.57 → ICT 84.43 / 83.74 (+5.47).
  - **Metrics:** Acc and F1 — [arXiv](https://arxiv.org/abs/2411.15268)
- **Nullu, "HalluSpace Projection"** (Le Yang et al., XJTU), arXiv 2412.13817, CVPR 2025
  - **Mechanism:** the MLP weights are projected onto the null space of a "HalluSpace" that is estimated by SVD of truthful-minus-hallucinated feature differences. This is a weight edit with no runtime overhead.
  - **POPE protocol:** the Table 12 caption says "Original denotes direct sampling".
  - **Adv:** 77.97 / 80.24 → 79.40 / 80.88 (+1.43 Acc, +0.64 F1). Precision and recall are reported.
  - **Baseline reproduction:** baselines were reproduced through the HALC codebase "to reproduce the reported results" — [arXiv](https://arxiv.org/abs/2412.13817)
- **ClearSight / VAF, "Visual Amplification Fusion"** (Hao Yin, Guangzong Si, Zilei Wang, USTC), arXiv 2503.13107, CVPR 2025
  - **Mechanism:** amplifies the attention to visual tokens in the middle layers.
  - **Decoding protocol:** "all methods use greedy". An appendix also reports results under direct sampling.
  - **POPE results:** reported averaged over COCO, A-OKVQA and GQA. LLaVA-1.5 adversarial ≈ 80.1 (+2.5) Acc and 81.0 (+1.6) F1. The column mapping comes from layout-garbled text, so confidence is moderate — [arXiv](https://arxiv.org/abs/2503.13107)
- **VISTA, "The Hidden Life of Tokens"** (Zhuowei Li et al.), ICML 2025, arXiv 2502.03628
  - **Mechanism:** a visual steering vector plus self-logits augmentation.
  - **Decoding protocols:** greedy, beam, and nucleus sampling (top-p 0.9, T=1.0). "We reproduce all baseline results using identical evaluation data and settings (e.g., prompt, temperature)."
  - **On PAI:** the paper notes that PAI "shows less efficacy for sampling-based decoding" — [arXiv](https://arxiv.org/abs/2502.03628)
- **ASD, "Activation Steering Decoding"** (Su, Chen, Li et al.), ACL 2025 (long), pages 12967ff
  - **Mechanism:** bidirectional hidden-state steering, contrasting the +λ and −λ steered models during decoding.
  - **Decoding protocols:** greedy and direct sampling. POPE MSCOCO (aggregation over splits not stated in the extracted table), LLaVA-1.5-7B:
    - greedy: 85.13 → 88.01 (+2.88)
    - direct sampling: 81.49 → 87.19 (+5.70)
  - **Metrics:** Acc and F1 — [ACL Anthology](https://aclanthology.org/2025.acl-long.634/)
- **TruthPrInt** (Duan et al.), ICCV 2025, arXiv 2503.10602
  - **Mechanism:** a hidden-state "truthful direction" detector triggers a pre-intervention. Detector thresholds are set at a target FPR on a validation set.
  - **Evaluation:** offline / generative POPE (OPOPE) against a greedy baseline, reported with ±std. On the adversarial split: Greedy 85.75 → TruthPrInt 88.44 (backbone column not verified from the extraction) — [arXiv](https://arxiv.org/abs/2503.10602)
- **AFTER, "Adaptive Factual-Guided Activation Editing"** (Tianbo Wang et al., Beihang), arXiv 2601.01957, Jan 2026. The PDF carries an AAAI 2026 copyright line, so the venue is AAAI 2026 (inferred).
  - **Mechanism:** head-level activation editing toward factual textual semantics, with K=64 heads, α=7, and query-adaptive offsets.
  - **Setup:** "adhere to the experimental setup outlined in (Leng et al. 2024; Chen et al. 2024a)", i.e. the VCD and ICT setup. No explicit greedy/sampling statement was found.
  - **POPE results:** averaged over 3 datasets × 3 splits. LLaVA-1.5: baseline 80.1/82.3, VTI 83.2/83.4, ICT 83.7/83.7, AFTER 85.7/85.6. There is no adversarial breakdown in the main table — [arXiv](https://arxiv.org/abs/2601.01957)
- **CAST, "Caption-Guided Visual Attention Steering"** (Qiming Li, Zekai Ye, … Bing Qin; the same lab and first authors as FCCT), arXiv 2605.04641, v2 dated 29 Jul 2026, ICML-style preprint
  - **Mechanism:** probes find "caption-guided" heads, and their attention outputs are steered.
  - **Decoding protocol:** "In the experiment of POPE, 'regular' refers to the direct sampling setting. We used direct sampling decoding".
  - **Adv:** 78.96 / 77.57 → 84.27 / 84.41 (+5.31).
  - **Metrics:** Appendix K reports confusion matrices on POPE random and popular for "yes-bias" — [arXiv](https://arxiv.org/abs/2605.04641)
- **CNS, "Contrastive Neuron Steering"** (Lyu et al.), arXiv 2602.00621, preprint dated 3 Feb 2026
  - **Mechanism:** a Matryoshka BatchTopK SAE is trained on the visual representations, and image-specific neurons are amplified or suppressed.
  - **Decoding protocol:** "we adopt sampling-based decoding as the default".
  - **Adv:** 75.87 / 78.27 → 79.16 / 81.52 (+3.29) — [arXiv](https://arxiv.org/abs/2602.00621)
- **TLVS, "Steer Where It Matters: Token-Level Visual-Sensitivity Steering"** (Ruipeng Zhang, Zhihao Li, C. L. Philip Chen, Tong Zhang), arXiv 2606.07647, ICML 2026 template
  - **Mechanism:** steering is applied only at tokens with high image-vs-no-image sensitivity.
  - **Adv:** 81.80 → 87.85 (+6.05).
  - **AUROC:** reported only for its pseudo-label token classifier (0.9585–0.9863), not for POPE — [arXiv](https://arxiv.org/abs/2606.07647)
- **Per-instance disentangled subspaces, "Beyond Global Editing"** (Cheraghian et al.), arXiv 2608.09344, 10 Aug 2026. The template is BMVC style (inferred).
  - **Mechanism:** builds on Nullu with clustered, multiple HalluSpaces and sample-adaptive null-space projection.
  - **Evaluation:** POPE and OPOPE, with Greedy and Beam baselines. It claims to work with "any decoding scheme". I did not extract its adversarial numbers — [arXiv](https://arxiv.org/abs/2608.09344)
- **CRG, "Causal Route Gating"** (Zhe Cheng, Wenyu Chen et al.), arXiv 2605.24024, ICML 2026 template
  - **Mechanism:** heads are gated by their causal effect on Δ = log p(Yes) − log p(No).
  - **Decoding protocol:** "We use greedy decoding unless otherwise specified."
  - **Adv:** 78.96 / 77.57 → 84.43 / 83.77 (+5.47). The PAI (83.17/81.67) and VTI (82.57/82.11) rows are identical to the FCCT/CAST rows — [arXiv](https://arxiv.org/abs/2605.24024)
- **ILVAD, "Inter-Layer Visual Attention Discrepancy"** (Yutong Xie, … Yuheng Jia), arXiv 2605.20965, ICML 2026 template
  - **Mechanism:** attention discrepancy between layers is used to find the salient visual evidence tokens.
  - **Decoding protocol:** "we use greedy decoding for all the comparison methods", run with their default parameters.
  - **POPE (Table 1, split not given):** Greedy 84.50/85.22 → 85.76/86.12 (+1.26) — [arXiv](https://arxiv.org/abs/2605.20965)
- **ACG, "Attention-space Contrastive Guidance"** (Yujin Jo, Sangyoon Bae, Taesup Kim, SNU), arXiv 2601.13707, CVPR 2026 Findings
  - **Mechanism:** a single-pass contrast inside self-attention between the conditional output and an approximate text-only output, keeping only the orthogonal component (γ=2.4).
  - **Decoding protocol:** greedy throughout.
  - **Adv:** 79.13 / 80.98 → 83.23 / 82.65 (+4.10 Acc, +1.67 F1). Recall drops from 88.87 to 79.87. **[computed]** yes-ratio falls from ~59.7% to ~46.6%.
  - **Sources:** [arXiv](https://arxiv.org/html/2601.13707); [CVF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Jo_Attention-Space_Contrastive_Guidance_for_Efficient_Hallucination_Mitigation_in_LVLMs_CVPRF_2026_paper.pdf)
- **DMAS, "Dynamic Multimodal Activation Steering"** (Jianghao Yin et al., ECNU), ICLR 2026, arXiv 2602.21704
  - **Mechanism:** attention-head activation steering.
  - **Decoding protocol:** "we set the temperature to 0 and top p to 1".
  - **Adv (Table 6):** Regular 78.96 / 77.57 (P 83.06, R 72.75) → 83.07 / 83.33 (P 82.04, R 84.67). **[computed]** yes-ratio rises from ~43.8% to ~51.6%. In other words, it gains while moving toward *more* yes answers from that baseline — [arXiv](https://arxiv.org/abs/2602.21704)
- **Others found but not deeply checked:**
  - SSL, SAE-latent steering, arXiv 2505.16146 (greedy and beam) — [arXiv](https://arxiv.org/abs/2505.16146)
  - MHSA, steered attention, arXiv 2605.14966. It trains a generator, so it is not training-free — [arXiv](https://arxiv.org/pdf/2605.14966)
  - EMNLP 2025 "Steering Hallucination in LVLMs via Representation …" — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.725.pdf)
  - L2S, input-dependent steering, arXiv 2508.12815 — [arXiv](https://arxiv.org/pdf/2508.12815)
  - MESA, "Mitigating Entangled Steering…", arXiv 2604.07914, which argues that steering directions are entangled and alter generation behavior — [arXiv](https://arxiv.org/pdf/2604.07914)

**The shared baseline row**

- ICT, FCCT/IRI, CAST, CRG and DMAS all report the identical LLaVA-1.5-7B adversarial "Regular" row 78.96 / 77.57. ICT and CAST explicitly label this row direct sampling. CRG says it uses greedy, and DMAS says temperature 0.
  - Sources: [ICT](https://arxiv.org/abs/2411.15268); [FCCT](https://arxiv.org/abs/2511.05923); [CAST](https://arxiv.org/abs/2605.04641); [CRG](https://arxiv.org/abs/2605.24024); [DMAS](https://arxiv.org/abs/2602.21704)
- The "VTI 82.57 / 82.11" row in FCCT, CAST and CRG equals VTI's own adversarial number. In VTI's own paper, that number was measured against a **beam-search** Regular of 76.03, not 78.96 — [VTI](https://arxiv.org/abs/2410.15778)
- FCCT (Table 7) and CAST (Table 6) contain identical latency rows. The baseline is 99.8 ms TTFT / 36.0 ms TPOT, and the method row is 102.2 / 36.5 in both, labelled IRI in one paper and CAST in the other. The accuracies differ: 85.17 vs 84.50.
  - Sources: [FCCT](https://arxiv.org/abs/2511.05923); [CAST](https://arxiv.org/abs/2605.04641)

**CAST's confusion matrices vs its own Table 1**

- CAST Appendix K reports these baseline confusion matrices:
  - Popular: TP 1360, FN 140, FP 274, TN 1226.
  - Random: TP 1340, FN 160, FP 197, TN 1303.
- **[computed]** These imply a baseline accuracy of 86.2% (popular) and 88.1% (random). That is about 4.3–4.8 points above the "Regular" values in Table 1 (81.88 and 83.29).
- **[computed]** CAST's own matrices give 88.57% (popular) and 90.23% (random). Measured against its own confusion-matrix baseline, the gain is therefore about +2.1 to +2.4 points, not the +6.44 / +6.58 reported in Table 1.
- **[computed]** The yes-ratio falls from 54.5% to 46.6% on popular and from 51.2% to 45.8% on random.
- Source: [CAST](https://arxiv.org/abs/2605.04641)

### Inferences
- The 78.96 / 77.57 row matches what ICT labels a direct-sampling baseline (and CAST's identical row is also labelled direct sampling), and IRI's results sit in exactly the same tables as CAST's. So IRI's POPE baseline is very likely a direct-sampling (T=1) number copied from earlier work, not a greedy run. Whether IRI itself was decoded greedily or by sampling cannot be confirmed from the paper.
- This means IRI's +6.21 adversarial gain probably mixes two effects: (i) the switch from sampling to argmax-like decoding, and (ii) the intervention itself. CAST's own confusion matrices suggest that part (ii) is only about 2 points for this family of methods.
- ICT's shift vectors are trained on POPE-COCO-Random "Yes" pairs. In POPE, the random, popular and adversarial splits draw on the same 500 images and the same positive objects; only the negative objects differ. If so, ICT's adversarial evaluation is not independent of its training data. This is my inference from how POPE is built; it is not stated in the ICT paper.
- The large adversarial gains (+5 to +6 points) come from papers that compare against the sampling baseline or that tune on POPE. Papers that re-run under greedy (ILVAD, ASD-greedy, ACG) report smaller gains for their own methods, roughly +1.3 to +4 points.

### Gaps
- I could not confirm IRI's decoding protocol or seed. No IRI code issue tracker was found.
- I did not extract adversarial-split numbers for 2608.09344, SSL or the EMNLP 2025 representation-steering paper.
- The venues for CAST, TLVS, CRG and ILVAD are inferred from their ICML 2026 templates ("Proceedings of the 43rd ICML" for three of them; CAST says "Preprint"). Acceptance was not verified on the ICML site.

---

## Q2. Has anyone reported that these methods fail to reproduce, or that their gains vanish under greedy decoding or threshold control?

### Takeaway
Yes, but only in scattered pieces. I found no MLRC report or dedicated reproducibility paper on the steering/injection family, and no audit of IRI specifically. Independent greedy re-runs inside later method papers, a third-party benchmark repo and GitHub issues repeatedly find that PAI, VTI, VISTA and VAF give about zero or negative POPE gains under greedy decoding. Separate 2025–2026 audit papers on contrastive decoding show that its POPE gains come from the sampling→greedy shift, or from a simple shift of the yes/no bias. One of them finds that a single constant logit bias beats every contrastive decoding method.

### Cited Findings

**Re-runs inside later method papers**

- **ACG (CVPR 2026 Findings)** re-ran its baselines with official code under unified greedy decoding. On LLaVA-1.5 adversarial:
  - Greedy 79.13 vs **PAI 79.30 (+0.17)**, **VISTA 76.73 (−2.40)**, VCD 81.53.
  - The authors add: "prior reports indicate that the official hyperparameters [of VISTA] do not reproduce the reported results", so they ran a parameter search.
  - Source: [ACG](https://arxiv.org/html/2601.13707)
- **TLVS (2606.07647)** re-ran its baselines on LLaVA-1.5-7B POPE adversarial. Against vanilla 81.80:
  - **VTI 80.43 (−1.37)**, **VISTA 80.98 (−0.82)**, VCD 81.33 (−0.47), SPARC 81.03, SHARP 79.00.
  - VTI and VISTA gain only on the popular and random splits.
  - Source: [TLVS](https://arxiv.org/abs/2606.07647)
- **ILVAD (2605.20965)** ran every comparison method under greedy decoding with its paper's default parameters, LLaVA-1.5-7B:
  - **VAF/ClearSight POPE Acc 83.03 vs Greedy 84.50 (−1.47)**.
  - VCD 84.74 (+0.24), ONLY 85.13, VAR 84.82.
  - Source: [ILVAD](https://arxiv.org/abs/2605.20965)
- **ASD (ACL 2025)** reports VCD on POPE MSCOCO, LLaVA-1.5-7B:
  - +0.03 Acc under greedy (85.13 → 85.16), but +3.92 under direct sampling (81.49 → 85.41).
  - ASD's own gain halves from +5.70 (sampling) to +2.88 (greedy).
  - Source: [ASD](https://aclanthology.org/2025.acl-long.634/)
- **PAI's own paper** shows only +1.06 Acc under greedy (averaged POPE, LLaVA). That is much smaller than the +4.21 adversarial gain that FCCT, CAST and CRG attribute to PAI over the sampling baseline (78.96 → 83.17).
  - Sources: [PAI](https://arxiv.org/abs/2407.21771); [FCCT](https://arxiv.org/abs/2511.05923)

**GitHub and third-party re-runs**

- **VISTA GitHub issue #7** ("pope"):
  - Opened 17 Aug 2026: "The results on pope can not achive as the paper written."
  - On 13 Oct 2026 a second user reported POPE below vanilla, and repeated runs gave the same result.
  - The maintainer cited "a known gap between hyperparameter scale in this repo and what reported in the paper" and suggested λ≈0.01.
  - At λ=0.005, POPE was still about 1 point below vanilla. Large λ caused empty or repetitive outputs.
  - The issue was closed on 11 Nov 2026 without any matching numbers being reported.
  - Source: [GitHub VISTA #7](https://github.com/LzVv123456/VISTA/issues/7)
- **Third-party benchmark repo** EasonAI-5589/LLaVA-Hallucination (greedy, LLaVA-1.5-7B), adversarial COCO:
  - Greedy 85.1/84.2, **PAI 85.3/84.3**, **VISTA 85.2/84.5**, VCD 81.2/82.7.
  - In its own words, PAI's gains are "marginal, at most ~0.2" points of Acc, and VISTA's changes are mostly under 1.5 points, sometimes below greedy.
  - VTI's numbers are listed as "To be Completed."
  - The repo also flags a mismatch in PAI's α (0.5 in the code vs 0.2 in the official example).
  - Source: [GitHub README](https://github.com/EasonAI-5589/LLaVA-Hallucination/blob/main/README.md)
- **"steering-with-clear-eyes"** (AndreKoraleski, MIT license, 2026) is an independent benchmark in progress.
  - It ports VISTA, VTI, Nullu and REVIS from their official code and runs them under one shared protocol.
  - It adds random-direction (norm-matched) controls and a random replacement of each method's fitted component.
  - Models: LLaVA-1.5-7B, Qwen3-VL-8B and LLaVA-OneVision-1.5-8B, evaluated on POPE, RePOPE, CHAIR and MME.
  - It reports yes-ratio, balanced accuracy, MCC and AUROC, with bootstrap CIs and McNemar tests.
  - Generation uses the checkpoint defaults with fixed seeds; there is no explicit greedy-vs-sampling arm.
  - Source: [GitHub repo](https://github.com/AndreKoraleski/steering-with-clear-eyes)

**Audits of contrastive decoding (adjacent family, same failure mode)**

- **"Rethinking the Effectiveness of Contrastive Decoding in Mitigating Hallucinations in MLLMs"** (Bendre et al.), arXiv 2607.25196, NeurIPS VLM4RWD 2026 workshop.
  - On POPE COCO, LLaVA-1.5-7B, under greedy decoding: VCD 85.49 → 85.04, ICD 85.47 → 85.04, SID 85.47 → 85.89.
  - "A single tuned constant outperforms every contrastive method": a constant +0.84 logit bias reaches 86.86%.
  - "greedy decoding accounts for most of the improvement reported by VCD, SID and ICD."
  - A norm-matched Gaussian perturbation does as well as the methods on CHAIR.
  - Source: [arXiv](https://arxiv.org/html/2607.25196)
- **"The Mirage of Performance Gains: Why Contrastive Decoding Fails to Mitigate Object Hallucinations in MLLMs?"** (Hao Yin, Guangzong Si, Zilei Wang — the ClearSight/VAF authors), arXiv 2504.10020, v4 dated Jun 2026.
  - POPE gains come from "crude, one-directional changes" to the output distribution, and from the adaptive plausibility constraint that turns sampling into near-greedy search.
  - Purpose-built "spurious improvement" methods match the contrastive methods.
  - Source: [arXiv](https://arxiv.org/abs/2504.10020)
- **"Token-Set Choice Confounds POPE"** (Jayakumar & Thilak), arXiv 2610.25964, VLM4RWD workshop.
  - On LLaVA-1.5-7B, greedy decoding, the yes/no readout token set alone moves adversarial F1 by 6.13 points (0.7608 vs 0.8221) and the yes-rate from 0.760 to 0.452.
  - "Five of six surveyed papers report adversarial gains smaller than 6.13 points", and none of them states its readout.
  - None of the nine inference-time corrections the authors tried beat the corrected baseline.
  - Source: [arXiv](https://arxiv.org/html/2610.25964)
- **SID (2408.02032)** found that under greedy decoding, contrastive decoding helps somewhat on adversarial but slightly underperforms greedy on the random split — [arXiv](https://arxiv.org/pdf/2408.02032)

**Label quality**

- **RePOPE** (Neuhaus & Hein, arXiv 2504.15707) found 9.3% label errors and 13.8% ambiguous items among the POPE "Yes" questions, versus 1.7% and 4.3% among the "No" questions. Model rankings shift under the corrected labels.
- **[inference]** Because the errors are concentrated in the "Yes" items, the benchmark interacts directly with methods that shift the yes-ratio.
- Source: [arXiv](https://arxiv.org/abs/2504.15707)

### Inferences
- Taken together, the evidence suggests a pattern for this family: reported adversarial gains of +4 to +7 points shrink to about 0–2 points, or turn negative, when the baseline is greedy and baselines are re-run under one shared protocol. That is confirmed for PAI, VTI, VISTA and VAF. It is untested for IRI, CAST, ICT, AFTER and CRG.
- The contrastive-decoding audits (constant bias ≥ methods; greedy explains the gains) give a direct template for auditing representation interventions. No published paper has yet applied that template to hidden-state or attention steering.

### Gaps
- No MLRC/ReScience report, and no peer-reviewed reproducibility paper, targets PAI, VTI, ICT, IRI or CAST.
- I could not retrieve OpenReview reviews for VTI (ICLR 2025) or DMAS (ICLR 2026). Searches returned only the paper pages, so whether reviewers raised decoding or baseline-copying critiques is unknown.
- No GitHub issues were found for IRI/FCCT, CAST, ICT or PAI reproduction. Only VISTA's tracker produced a clear complaint.
- The full Rethinking-CD paper was only partly read (first ~100k characters). I could not confirm whether it touches steering methods; the read portion does not.

---

## Q3. Does any work show that steering or injection leaves AUROC unchanged, i.e. that it acts as a near-monotone transform of the yes/no margin?

### Takeaway
No peer-reviewed paper shows this. The only direct evidence is a GitHub issue in the independent "steering-with-clear-eyes" benchmark (Nov 2026). It reports that POPE-adversarial AUROC stays at 0.940–0.942 across all conditions, including VTI, on LLaVA-OneVision. VTI only moved the yes-ratio there. Several published papers supply indirect support: a constant logit bias beats contrastive decoding, and published P/R or confusion matrices show that the method gains coincide with large yes-ratio shifts.

### Cited Findings
- **steering-with-clear-eyes Issue #22**, "Report POPE by its threshold-free metrics and yes ratio on every model" (opened 18 Nov 2026, closed 20 Nov 2026 via PR #54):
  - "the AUROC of every condition stays at 0.940 to 0.942 on OneVision."
  - VTI moves the yes-ratio from 0.462 to 0.488 and d′ from 2.295 to 2.201.
  - "No method changes how well either model tells present from absent objects."
  - The unmodified LLaVA-1.5-7B answers yes to 61.7% of POPE-adversarial questions, and that yes-bias "decides the sign of a change in F1."
  - The logit lens on LLaVA-1.5-7B is said to show the same pattern, but no numbers are given.
  - The issue is not peer-reviewed and does not state a decoding protocol.
  - Source: [GitHub issue #22](https://github.com/AndreKoraleski/steering-with-clear-eyes/issues/22)
- The repo's README states that sensitivity and AUROC do not move when a method "merely makes the model say yes more or less often". This is framed as the motivation for the metrics; the README reports no results yet — [GitHub repo](https://github.com/AndreKoraleski/steering-with-clear-eyes)
- **Rethinking-CD (2607.25196):** a constant +0.84 bias on the yes/no logit (86.86%) beats VCD, ICD and SID. This is a pure threshold shift, which by construction leaves AUROC unchanged — [arXiv](https://arxiv.org/html/2607.25196)
- **Token-Set audit (2610.25964):** the yes-minus-no logit gap is a confidence signal (|gap| 2.066 TP, 1.482 TN, 0.700 FP, 0.962 FN; Cohen's d=1.06 correct vs wrong). Readout choice alone swings the yes-rate by 31 points. No AUROC is reported — [arXiv](https://arxiv.org/html/2610.25964)
- **CRG (2605.24024)** explicitly uses Δ = log p(Yes) − log p(No) as its causal objective, but it reports only Acc and F1 on POPE, with no AUROC — [arXiv](https://arxiv.org/abs/2605.24024)
- **Yes-ratio shifts computed from published numbers [computed]:**
  - ACG adversarial: ~59.7% → ~46.6% — [ACG](https://arxiv.org/html/2601.13707)
  - CAST: popular 54.5% → 46.6%, random 51.2% → 45.8% — [CAST](https://arxiv.org/abs/2605.04641)
  - VTI adversarial: ~50.5% → ~47.4% — [VTI](https://arxiv.org/abs/2410.15778)
  - DMAS adversarial: ~43.8% → ~51.6% — [DMAS](https://arxiv.org/abs/2602.21704)
- **Other papers that use AUROC:** TLVS reports AUROC only for its internal token classifier — [TLVS](https://arxiv.org/abs/2606.07647). A risk-aware selective prompting paper (2605.28123) uses AUROC for its own risk signal and reports changes in yes-rate — [arXiv](https://arxiv.org/pdf/2605.28123)

### Inferences
- Every method whose P/R or confusion matrix I could check gains POPE accuracy alongside a yes-ratio shift of 3–13 points. The shift is toward "no" when the baseline over-says yes (ACG, CAST), and toward "yes" when the baseline under-says yes (DMAS against a sampling baseline at 43.8%). This is consistent with, but does not prove, the hypothesis that these interventions mostly re-threshold the yes/no margin.
- AUROC or threshold-controlled evaluation of IRI, CAST, ICT, PAI or AFTER would be novel. Apart from the GitHub issue covering VTI on OneVision, I found no prior work that reports it.

### Gaps
- There is no published AUROC-on-POPE result for any representation- or attention-intervention method.
- The steering-with-clear-eyes leaderboard numbers for LLaVA-1.5-7B, and for VISTA, Nullu and REVIS, were not visible in the pages fetched. Its `results/leaderboard.csv` and `docs/methods.md` were not read.
- I could not determine whether any 2026 paper (beyond the ones above) reports a yes-ratio-matched or threshold-recalibrated comparison for steering methods. Searches returned none.
