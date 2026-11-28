# Omission / False-Negative Object Errors in LVLMs (prior-work audit, coverage to 2026-11-24)

Context for the report writer: our own data has greedy LLaVA-1.5-7B making 1,069 FN vs 236 FP over 9,000 POPE questions, with a yes-ratio of about 41% on a 50/50 benchmark. Budget: about 18 search/fetch calls. Most papers were checked from the arXiv HTML or abstract pages. Papers I know of but did not verify in this session are listed under Gaps as unverified leads, not as findings.

## Q1. Papers on omission hallucination, object omission, negative/no-bias and conservative bias, including caption-level omission metrics

### Takeaway
Omission is now named as a distinct hallucination type. The most direct paper is "Two Causes, Not One" (arXiv 2509.00371, Aug 2025). It splits object hallucination into omission and fabrication, uses internal states (localization-head attention and hidden-state steering), and proposes a training-free fix for omissions, VPFC. However, it measures the gain with POPE accuracy/F1 only, not FN counts or recall. At caption level, omission is almost always measured as coverage/recall: AMBER Cover, CHAIR recall, CompreCap, and ARGUS for video. I found no multimodal paper that documents a systematic "no-bias" from instruction tuning. The "negative bias" literature I found is text-only LLM work, and the multimodal yes/no literature overwhelmingly reports a yes-bias.

### Cited Findings
**Two Causes, Not One: Rethinking Omission and Fabrication Hallucinations in MLLMs.** arXiv 2509.00371 (v1 submitted 30 Aug 2025). Si, Yin, Li, Ding, Liao, He, Peng (USTC / CowaRobot). No peer-reviewed venue is listed. [arXiv HTML](https://arxiv.org/html/2509.00371v1)
  - Definitions: omission is when the model "fails to identify or describe objects that are present in the visual input". Fabrication is when it describes objects that do not exist. [Source](https://arxiv.org/html/2509.00371v1)
  - Cause of omission: "insufficient confidence when mapping perceived visual features to linguistic expressions". The paper argues the visual encoder often does capture the object (its spoon example) but the model gives that evidence low confidence. Fabrication is attributed to "spurious associations within the cross-modal representation space" driven by co-occurrence statistics (e.g., sink and toilet). [Source](https://arxiv.org/html/2509.00371v1)
  - Internal states: yes. It uses attention maps from "localization heads" (Kang et al., 2025), attention interventions on high- vs low-credibility regions, a hidden-state steering vector per head, and gradient-based head saliency. [Source](https://arxiv.org/html/2509.00371v1)
  - Method (VPFC, Visual Potential Field Calibration): training-free. It enhances the region around the centroid of the top-25% attended tokens, computes a steering direction, and adds it to the hidden states of the selected heads (α=4, γ=25%). [Source](https://arxiv.org/html/2509.00371v1)
  - Models and benchmarks: LLaVA-v1.5-7B and Qwen-VL-7B (greedy). POPE (COCO random/popular/adversarial), MME subsets, CHAIR (500 images), LLaVA-Bench, MM-Hal. Baselines: VCD, SID, MemVR. [Source](https://arxiv.org/html/2509.00371v1)
  - Results: POPE accuracy for LLaVA-1.5 Random rises from 87.10 to 89.80, and Adversarial from 83.60 to 85.80 (F1 82.29 to 84.60). CHAIR_S drops from 50.2 to 46.8. [Source](https://arxiv.org/html/2509.00371v1); [search summary](https://www.arxiv.org/pdf/2509.00371)
  - Limitation (confirmed from the text): the paper reports only POPE Accuracy and F1. It gives no precision, recall, FN/FP counts or yes-ratio, so the claim that VPFC "reduces omissions" is not shown directly with recall or FN numbers. It cites no prior omission-specific work. Its closest cite is Yin et al. (2025), for the claim that fabrications outnumber omissions on the Adversarial split. [Source](https://arxiv.org/html/2509.00371v1)
  - Note: the phrase "seeing but not believing" was attributed to this paper by a secondary summary, but it does not appear in the paper's text. It belongs to Liu et al., below. [Source](https://arxiv.org/html/2509.00371v1)

**Seeing but Not Believing: Probing the Disconnect Between Visual Attention and Answer Correctness in VLMs.** arXiv 2510.17771, ICLR 2026. Zhining Liu et al.
  - Finding: "shallow layers focus primarily on text, while deeper layers sparsely but reliably attend to localized evidence regions". VLMs "often perceive the visual evidence when outputting incorrect answers", which the authors call "seeing but not believing". [arXiv](https://arxiv.org/html/2510.17771v1); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10010230)
  - Method: Visual Evidence Augmentation (VEA), an inference-time, attention-based masking that highlights evidence. Internal states: yes (layer-wise attention). It targets general VQA errors, not FN specifically. [Source](https://arxiv.org/html/2510.17771v1)
  - Counterpoint: arXiv 2606.17389 reports that attention spatial structure "has almost no statistical relationship with correctness". [Source](https://arxiv.org/html/2606.17389)

**Caption-level omission metrics**
  - AMBER Cover measures how well a caption mentions the ground-truth objects (recall-like). AMBER also reports CHAIR, Hal and Cog, and covers 337 objects vs 80 COCO categories. [SAGE 2603.27898](https://arxiv.org/pdf/2603.27898); [SAVAA 2602.13600](https://arxiv.org/pdf/2602.13600); [HALMES 2611.09957](https://arxiv.org/pdf/2611.09957)
  - CHAIR "ignor[es] the recall of ground-truth objects". This criticism comes from THRONE (arXiv 2405.05256), a free-form object hallucination benchmark. [Source](https://arxiv.org/pdf/2405.05256)
  - ACG (arXiv 2601.13707) notes that a low CHAIR can come from captions that leave out many valid objects, and uses object-level F1 to balance the two. [Source](https://arxiv.org/html/2601.13707)
  - CompreCap (CVPR 2025, arXiv 2412.08614) is a directed scene-graph benchmark for comprehensive captioning. It analyses the "segmentation map coverage distributions of 9 LVLMs' error objects" and finds that LVLMs often ignore tiny objects. It also finds that caption quality does not correlate with caption length. [CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Lu_Benchmarking_Large_Vision-Language_Models_via_Directed_Scene_Graph_for_Comprehensive_CVPR_2025_paper.pdf); [arXiv](https://arxiv.org/html/2412.08614v2)
  - ARGUS (ICCV 2025, video) scores "hallucination and omission" together. Omission is content in the human caption that is missing from the model caption. [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Rawal_ARGUS_Hallucination_and_Omission_Evaluation_in_Video-LLMs_ICCV_2025_paper.pdf)

**Negative/no-bias**
  - The MLLM hallucination survey (arXiv 2404.18930) states that in binary QA models generally lean toward "yes". VQAv2-IDK was proposed to evaluate this. [Source](https://arxiv.org/html/2404.18930)
  - "A Multifaceted Analysis of Negative Bias in Large ..." (arXiv 2511.10881) defines negative bias in yes/no QA as a format-level tendency. It studies text LLMs, not LVLMs (per the search summary; I did not fetch it). [Source](https://arxiv.org/pdf/2511.10881)
  - MFC-Bench (arXiv 2406.11288, multimodal fact-checking, not POPE) reports that GPT-4V, Claude3-Haiku, Yi-VL and InternVL tend to answer "no" more often. [Source](https://arxiv.org/pdf/2406.11288)
  - VEPO (arXiv 2611.18096) reports that Hindi-only preference optimisation "can collapse to overly conservative 'no' answers". [Source](https://arxiv.org/html/2611.18096)
  - "Difficult Task Yes but Simple Task No" (arXiv 2410.11437) reports that LLaVA-1.5-7B in its setting answers "yes" to all yes/no questions ("model laziness"). This is the opposite of our finding, and points to prompt/readout dependence (see Q2). [Source](https://arxiv.org/html/2410.11437)

### Inferences
- Omission as a named category is recent (2025) and thin. The one omission-focused method paper (2509.00371) never reports recall or FN, so a paper that measures FN directly, explains FNs mechanistically with internal states, and fixes them without raising FP would fill a real gap.
- The "seeing but not believing" result (evidence is attended to, but the answer is wrong) and 2509.00371's "low confidence in perceived features" are the closest mechanistic precedents for FN errors in which the object is perceived. A novelty claim built on internal-state FN analysis should be positioned against both.
- I found no paper attributing a no-bias to instruction tuning or RLHF conservatism in LVLMs. Any such claim in our work would be new, and would need our own evidence.

### Gaps
- I could not verify Yin et al. (2025), which 2509.00371 cites for "fabrications outnumber omissions on Adversarial". It is possibly the ClearSight / visual-information-flow work by Hao Yin et al. (unverified).
- Unverified leads I know of but did not check this session: "Holistic Analysis of Hallucination in GPT-4V(ision): Bias and Interference Challenges" (Bingo, Cui et al., 2023); HallE-Control (Zhai et al., 2023), which controls the balance between hallucination and object coverage; and "Less is More: Mitigating Multimodal Hallucination from an EOS Decision Perspective" (Yue et al., ACL 2024), which trades caption length/recall for precision. The writer should not cite these without checking.
- I found no paper using the exact phrases "hallucination of omission" or "under-reporting" for image LVLMs.

## Q2. Does any work decompose POPE errors into FP vs FN across many models and show FN dominate? Which models are yes-biased vs no-biased?

### Takeaway
I found no multi-model paper that explicitly concludes "FN dominate POPE errors". The strongest match is "Token-Set Choice Confounds POPE" (arXiv 2610.25964, Oct 2026). With the correct yes/no token readout, LLaVA-1.5-7B has yes-rates of 0.411 to 0.452 and FN exceeds FP on every COCO split. Summed over the three splits that is 944 FN vs 337 FP, which closely matches our 1,069 FN / 236 FP at a 41% yes-ratio. That paper frames the issue as an evaluation confound and does not state FN dominance as a finding. Whether LLaVA-1.5 looks yes-biased or no-biased depends heavily on the readout, prompt, decoding and split. Several papers report it as yes-biased.

### Cited Findings
**Token-Set Choice Confounds POPE: A Systematic Audit of Yes/No Extraction in VLM Hallucination Evaluation.** arXiv 2610.25964 (v3, 23 Oct 2026). Jayakumar and Thilak. Submitted to the VLM4RWD workshop. [Source](https://arxiv.org/html/2610.25964)
  - LLaVA-1.5-7B (4-bit NF4), 3,000 questions per split:

    | Split | Readout | Yes-rate | Precision | Recall | FP | FN |
    |---|---|---|---|---|---|---|
    | Adversarial | Eight-token | 0.452 | 0.8658 | 0.7827 | 182 | 326 |
    | Popular | Eight-token | 0.434 | 0.9140 | 0.7940 | 112 | 309 |
    | Random | Eight-token | 0.411 | 0.9652 | 0.7940 | 43 | 309 |

    The two-token readout flips this to yes-rates of 0.644 to 0.760 with FP dominating. [Source](https://arxiv.org/html/2610.25964)
  - The model emits space-prefixed tokens (" Yes" = 3869, " No" = 1939). The two-token rule checks IDs the model never generates. "Two-token evaluation buys recall on the adversarial split through a 0.760 yes-bias, not accurate detection." [Source](https://arxiv.org/html/2610.25964)
  - The paper also evaluates LLaVA-1.6-Mistral, InstructBLIP, mPLUG-Owl2 and Qwen2-VL, but reports only F1 for them, so their yes/no bias is not given. [Source](https://arxiv.org/html/2610.25964)
  - Internal states: no, only output logits/tokens. [Source](https://arxiv.org/html/2610.25964)

**Other LLaVA-1.5 POPE numbers (they conflict, depending on setup)**
  - "Regular" decoding on MSCOCO Random (VCD-style sampling): precision 92.13, recall 72.80. This is FN-dominant. [2505.17529](https://arxiv.org/pdf/2505.17529)
  - HA-DPO repository: LLaVA-1.5 Adversarial precision 74.43, recall 90.66, yes-ratio 60.90%. This is FP-dominant. [GitHub](https://github.com/opendatalab/HA-DPO/blob/main/ha_dpo/models/llava-v1_5/README.md)
  - RelCheck (arXiv 2609.27890): the raw LLaVA (v1) baseline has a strong yes-bias, with yes-rate 0.76 to 0.86. Note that this is LLaVA v1, not 1.5. [Source](https://arxiv.org/pdf/2609.27890)

**Cross-model yes-ratios**
  - "Cure or Poison?" (arXiv 2508.01678), POPE baseline yes-ratios: Qwen2.5-VL-7B 0.32 (no-leaning), InstructBLIP-7B 0.53, LLaVA-v1.5-7B 0.62. When the question is embedded in the image, LLaVA-1.5 and InstructBLIP jump to 0.99. [Source](https://arxiv.org/pdf/2508.01678)
  - The original POPE paper (arXiv 2305.10355) reports yes-ratio "as a reference to analyze the model behaviors". Early LVLMs in that paper were strongly yes-biased. [Source](https://arxiv.org/pdf/2305.10355)
  - "Analyzing and Mitigating Object Hallucination: A Training Bias Perspective" (arXiv 2508.04567, Aug 2025, Li, Zhou, Zhao, Fang, Wen). This is the POPEv2 benchmark built from counterfactual training images with objects masked. Models "often answer 'yes'" about masked objects, and probing places the training bias mainly in the LM head. The proposed fix is Obliviate, which unlearns only the LM head (about 2% of parameters). It defines a Prediction Balance Offset (PBO) metric, where positive means yes-preferring. This is FP-oriented, and it does use internal states (probing). [abs](https://arxiv.org/abs/2508.04567); [PBO description via search](https://arxiv.org/pdf/2508.04567)

### Inferences
- Our 41% yes-ratio and FN:FP of about 4.5:1 are consistent with 2610.25964's correct-readout LLaVA-1.5-7B numbers: yes-rate 0.41 to 0.45, FN:FP about 2.8:1 summed, and 7:1 on Random. This is independent confirmation that LLaVA-1.5-7B is no-leaning on COCO-POPE when it is read out properly. The differences in our ratio are plausibly due to fp16 vs 4-bit precision and prompt wording (inference).
- Our numbers suggest that much of the earlier literature calling LLaVA-1.5 yes-biased reflects readout or sampling artefacts. That claim should be made carefully and should cite 2610.25964.
- Qwen2.5-VL (yes-ratio 0.32) looks even more no-biased than LLaVA-1.5. A multi-model FN analysis that includes Qwen-family models would probably find FN dominance there too (inference, not verified).

### Gaps
- I found no systematic multi-model (5 or more models) FP/FN decomposition on POPE that explicitly concludes FN dominate.
- The PBO values per model in 2508.04567 could not be extracted (PDF parsing failed), so it is unknown which models that paper finds no-leaning.

## Q3. Which methods trade recall vs precision, and do mitigation papers note that they increase FN?

### Takeaway
Yes, and this was documented explicitly in 2026. "Does Playing it Safe Count as Faithfulness?" (arXiv 2609.01888, Sep 2026) shows that hallucination reduction correlates strongly with recall/coverage loss: r=0.73 on CHAIR and r=0.70 on AMBER. Several other 2026 papers note that their methods, or their baselines, become more conservative. Most of this evidence is at caption level (recall/Cover), not POPE FN counts.

### Cited Findings
- **2609.01888** (Fazli, Mansouri, Marvania, Zhu, George Mason University; arXiv, 1 Sep 2026). It tests VCD, M3ID, AGLA, CAAC, CEI and AFTER on LLaVA-1.5, LLaVA-NeXT and InstructBLIP (7B), using CHAIR, AMBER and MMStar. Evaluation may overestimate progress "by rewarding conservative generation". The paper calls this pattern "risk suppression": reducing unsupported claims "by reducing visual commitment". [Source](https://arxiv.org/html/2609.01888)
  - Example on LLaVA-NeXT: AGLA lowers recall from 64.7 to 59.4. AFTER lowers AMBER Cover from 61.1 to 58.7 while Hal falls from 50.3 to 35.6. One exception: AFTER on LLaVA-1.5 raised Cover. [Source](https://arxiv.org/html/2609.01888)
  - The paper reports no POPE, FN or yes-ratio analysis, and no internal-state analysis. [Source](https://arxiv.org/html/2609.01888)
- **Adaptive visual grounding** (arXiv 2604.24396): selective zoom raises InternVL2-8B recall from 73.20 to 80.40. The Active-Look baseline loses recall (67.0 to 64.9) because it produces "more conservative captions after suppressing unsupported objects". [Source](https://arxiv.org/html/2604.24396)
- **HALMES** (arXiv 2611.09957) frames intervention timing as a trade-off between hallucination mitigation and visual coverage. It prioritises recall, which raises FP. [Source](https://arxiv.org/html/2611.09957)
- **ACG** (arXiv 2601.13707) reports object-level F1 because low CHAIR can hide omission. [Source](https://arxiv.org/html/2601.13707)
- **EAZY** (arXiv 2503.07772) removes "hallucinatory image tokens". The few real objects it wrongly removed "tended to be small or positioned at the periphery of the image". Its appendix notes that small objects can be entirely removed, so the model cannot recognise them. This is mitigation-induced omission. [Source](https://arxiv.org/html/2503.07772v2)
- **Token-Set audit** (2610.25964): the choice of readout alone moves LLaVA-1.5 between FP-dominant and FN-dominant regimes. This means POPE "gains" from mitigation methods may partly be bias shifts. [Source](https://arxiv.org/html/2610.25964)

### Inferences
- The literature now recognises a precision/recall trade-off for captions. For POPE, though, most mitigation papers report only Acc/F1, or a yes-ratio without an FN analysis. For a no-leaning base model, a method that further suppresses "yes" would increase FN. This is unmeasured territory that our FN analysis can address.

### Gaps
- I found no mitigation paper that explicitly reports a POPE FN increase for LLaVA-1.5. I did not check VCD, OPERA or PAI recall tables directly (VCD-style numbers appear in 2505.17529).

## Q4. Links between object size / COCO area and FN rate in LVLMs

### Takeaway
There is qualitative and causal evidence that LVLMs miss or misperceive small objects. CompreCap analyses coverage of segmentation maps; "MLLMs Know Where to Look" ran an intervention study on size; EAZY notes small objects are lost. I found no paper that stratifies POPE FN rate by COCO area bins (small/medium/large). That would be a novel analysis.

### Cited Findings
- **MLLMs Know Where to Look: Training-free Perception of Small Visual Details with Multimodal LLMs.** arXiv 2502.17422, ICLR 2025, Zhang et al. "Their performance is very sensitive to the size of the visual subject of the question", and "this effect is in fact causal" (intervention study). The attention ratio on the ground-truth box is above 1 in most layers, so models "know where to look" even when they answer wrong. The fix is training-free cropping guided by attention or gradients. It is VQA (TextVQA etc.), not POPE. Internal states: yes (attention and gradients). [arXiv](https://arxiv.org/html/2502.17422v1); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/aaa0ac4253da75faf9b0dc0dda062612-Abstract-Conference.html)
- Precursor: arXiv 2310.16033 (BLIP-2, zero-shot VQA). Small-detail failures are mitigated by visual cropping. [Source](https://arxiv.org/pdf/2310.16033)
- **CompreCap** (CVPR 2025): LVLMs often ignore tiny objects, based on segmentation-coverage distributions of error objects across 9 LVLMs. [Source](https://arxiv.org/html/2412.08614v2)
- **Relationship hallucination benchmark** (arXiv 2406.16449): "existing LVLMs cannot detect and identify small objects", so the authors filter to significant regions with GroundingDINO. [Source](https://arxiv.org/html/2406.16449)
- **EAZY** (arXiv 2503.07772): small or peripheral real objects are disproportionately lost under token removal. [Source](https://arxiv.org/html/2503.07772v2)
- The original POPE paper analyses hallucination by object frequency and co-occurrence, not by area: "the top 30 objects comprise approximately 70% of all hallucinated objects". This is FP-oriented. [Source](https://arxiv.org/pdf/2305.10355)

### Inferences
- Combining "MLLMs Know Where to Look", "Seeing but Not Believing" and "Two Causes, Not One" gives this picture: for many missed objects the evidence is localised in attention but not converted into a "yes". Size is a causal factor. A FN-by-COCO-area analysis linked to internal states (e.g., whether a linear probe detects presence despite a "no") would extend these works to POPE existence questions (inference).

### Gaps
- I found no published FN-rate-by-COCO-area analysis for POPE or LLaVA-1.5. The writer should treat this as open, given about 18 searches. Occlusion and low-resolution effects specifically on existence FN were not found as separate studies.
