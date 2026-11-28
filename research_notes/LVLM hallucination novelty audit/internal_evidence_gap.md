# Internal Evidence vs Output in LVLMs: probes, "knows but doesn't say", and internal-evidence corrections

Scope note: Coverage is through 2026-11-24. Numbers come from arXiv abstract and HTML pages, read with WebFetch on 2026-11-24. The fetch tool summarises pages, so treat quoted numbers as "as reported by the page". Check them against the PDF tables before using them in a paper. If a field says "not stated", the page I read did not contain it.

## Q1. Which hidden-state or attention probes detect object presence or hallucination better than the output? (probe AUROC vs output AUROC)

### Takeaway
Many papers find that probes on hidden states detect hallucination far better than output-probability signals. On POPE, VIB-Probe reports about 96 AUROC, against 78 for entropy and 64 for average token probability. On COCO captions, Jiang et al. (ICLR 2025) report a logit-lens "internal confidence" score at 0.68–0.83 ROC AUC, against 0.47–0.55 for output probability. Most of these detectors are trained probes. The training-free ones (logit-lens internal confidence, VisER) also beat output baselines, but by smaller margins. Attention sharpness, by contrast, is reported to be almost useless as a correctness predictor.

### Cited Findings
**Analyzing and Mitigating Object Hallucination: A Training Bias Perspective** (arXiv 2508.04567; arXiv preprint, 6 Aug 2025; no venue listed)
- Method: linear probes on LLaVA-1.5-7B hidden states. Probes sit on layers 1, 16 and 32, on the vision-encoder features and on the projector outputs. The data are counterfactual images for the target object "dog" (7,000 training images, 177 test images) — [arXiv HTML](https://arxiv.org/html/2508.04567)
- Probes reach "high classification accuracy on counterfactual questions (>95%)". Image-feature probe accuracy falls "from 100% to 94.92%" with depth. The paper contrasts probing with generation performance "(from 94.92% to 80.79%)" — [arXiv HTML](https://arxiv.org/html/2508.04567)
- Benchmark: POPEv2, with 500 original and 500 counterfactual MSCOCO-2017 images and 1,000 yes/no questions. It is evaluated on LLaVA-1.5-7B/13B, LLaVA-NeXT, InternVL2 (4B/8B/26B) and Qwen2-VL (2B/7B/72B) — [arXiv HTML](https://arxiv.org/html/2508.04567)
- Mitigation: "Obliviate" fine-tunes only the LM head, about 2% of parameters. On POPEv2 with LLaVA-1.5-7B, TNR rises "from 49.00% to 84.20%" and F1 from 77.44 to 82.91 — [arXiv HTML](https://arxiv.org/html/2508.04567)
- Metrics: accuracy, precision, recall, F1, TNR and PBO only. **No AUROC.** The paper targets false positives, not false negatives — [arXiv HTML](https://arxiv.org/html/2508.04567)

**Where Reliability Lives in Vision-Language Models: A Mechanistic Study of Attention, Hidden States, and Causal Circuits** (arXiv 2605.08200; 5 May 2026; ICLR 2026 Workshop on Multimodal Reasoning)
- Models: LLaVA-1.5, PaliGemma and Qwen2-VL (3–7B). Benchmarks: POPE and object identification — [arXiv abs](https://arxiv.org/abs/2605.08200)
- A single linear probe on hidden states reaches "AUROC>0.95 on POPE" for 2 of the 3 families — [arXiv abs](https://arxiv.org/abs/2605.08200)
- Attention barely predicts correctness, with "R_pb(C_k,y)=0.001" and "R_pb(H_s,y)=-0.012" (n=3,090). Self-consistency (K=10) is the strongest behavioural predictor at "R_pb=0.43", for about 10x the inference cost — [arXiv abs](https://arxiv.org/abs/2605.08200)
- Masking the top 30% of attended patches lowers accuracy by 8.2–11.3 pp. Ablating the top-5 probe neurons lowers LLaVA object-ID accuracy by 8.3 pp, while PaliGemma and Qwen2-VL lose ≤1 pp — [arXiv abs](https://arxiv.org/abs/2605.08200)
- The paper is diagnostic only. It proposes no intervention, and the abstract gives no output-confidence AUROC baseline next to the probe's 0.95 — [arXiv abs](https://arxiv.org/abs/2605.08200)

**VIB-Probe: Detecting and Mitigating Hallucinations in VLMs via Variational Information Bottleneck** (arXiv 2601.05547; v2 17 Apr 2026; venue not stated; Fudan University)
- Models: MiniGPT-4, LLaVA-v1.5-7B, LLaVA-v1.6-Mistral-7B and Qwen2.5-VL-7B. Benchmarks: POPE, AMBER, M-HalDetect and COCO-Caption — [arXiv HTML](https://arxiv.org/html/2601.05547)
- POPE AUROC / AUPRC averaged over the 4 models: **VIB-Probe 95.92 / 95.56; AvgEnt 78.05 / 69.26; AvgProb 64.29 / 64.57**. Per-model VIB-Probe AUROC: MiniGPT-4 94.19, LLaVA-1.5 96.52, LLaVA-1.6 95.99, Qwen2.5-VL 96.98 — [arXiv HTML](https://arxiv.org/html/2601.05547)
- Mitigation: the method takes gradients of the probe's risk with respect to head outputs and picks the top 5% of heads. When risk exceeds a threshold it scales those heads by λ=0.001 and regenerates the token. This needs no training at inference time, but the probe itself is trained — [arXiv HTML](https://arxiv.org/html/2601.05547)
- Mitigation is reported in **accuracy, F1 and CHAIR only, not AUROC**. LLaVA-v1.5-7B gets ACC 83.7 / F1 85.2 on POPE, and LLaVA-v1.6 gets ACC 88.2 / F1 89.5 — [arXiv HTML](https://arxiv.org/html/2601.05547)

**Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations** (Jiang, Kachinthaya, Petryk, Gandelsman; arXiv 2410.02762; ICLR 2025)
- Method: a logit lens applied to image-token representations. "Internal confidence" is the maximum probability of an object word over image tokens and layers. "ProjectAway" then linearly orthogonalises image features against the hallucinated object's text embedding — [arXiv abs](https://arxiv.org/abs/2410.02762)
- Hallucination detection, internal confidence vs output probability. **ROC AUC: InstructBLIP 0.55→0.83; LLaVA 0.47→0.68. mAP: InstructBLIP 0.53→0.78 (+47.17%); LLaVA 0.49→0.60 (+22.45%)** — [arXiv HTML v2](https://arxiv.org/html/2410.02762v2)
- ProjectAway cuts hallucinations by "up to 25.7%" on COCO2014. Correctly detected objects change by only +0.07% (InstructBLIP) and +0.01% (LLaVA), and the recall count "slightly increases". Middle layers work best for LLaVA: edit at layer 19, extract text embeddings at layer 21 — [arXiv HTML v2](https://arxiv.org/html/2410.02762v2)
- The paper analyses only objects that appear in captions. It does not measure objects that are present internally but never generated — [arXiv HTML v2](https://arxiv.org/html/2410.02762v2)

**Grounded or Guessing? LVLM Confidence Estimation via Blind-Image Contrastive Ranking (BICR)** (arXiv 2605.10893; v1 11 May 2026, v3 19 Sep 2026; arXiv preprint)
- Method: a frozen LVLM plus a small probe trained on real-image hidden states. A ranking loss penalises higher confidence on a blacked-out-image view. At inference there is a single pass — [arXiv abs](https://arxiv.org/abs/2605.10893)
- Models: Qwen3-VL-8B, LLaVA-NeXT-13B, InternVL3.5-14B, Gemma-3-27B and DeepSeek-VL2. The probe is trained on GQA. The test set includes POPE (9,000 samples) plus medical, finance, MMMU-Pro and LLaVA-in-the-Wild data — [arXiv HTML v3](https://arxiv.org/html/2605.10893v3)
- Cross-LVLM average AUROC: **BICR 78.63; P(I Know) 76.57; InternalInspector 74.85; SAPLMA 72.94; Self-Probing 65.63; Prompt Ensembles 60.00; P(True) 55.66** — [arXiv HTML v3](https://arxiv.org/html/2605.10893v3)
- BICR's gains are smallest on POPE, where "binary hallucination detection is learnable largely from language priors". No raw yes-probability baseline is reported — [arXiv HTML v3](https://arxiv.org/html/2605.10893v3)

**VisER: Visual Evidence and Reliance for Object Hallucination Detection in LVLMs** (arXiv 2608.30480; 31 Aug 2026; arXiv preprint; University of Melbourne)
- A training-free score, s = αVE + (1−α)VR, combining visual evidence and visual reliance. Models: LLaVA-1.5-7B, LLaVA-NeXT-7B, InstructBLIP and MiniGPT-4, extended to 13B, InternVL3, Shikra and Qwen2.5-VL — [arXiv HTML](https://arxiv.org/html/2608.30480)
- Object-level AUROC on the MSCOCO average: **VisER 84.89 vs Entropy 60.31 vs NLL 63.03**; GLSim is the strongest baseline at 81.26. On Pascal VOC: 83.89 vs 57.39 vs 58.39. On LLaVA-1.5-7B MSCOCO: 86.17 vs 71.41 (Entropy) vs 70.28 (NLL) — [arXiv HTML](https://arxiv.org/html/2608.30480)
- VisER is a post-hoc detector. It "does not modify the decoding process", and abstention or revision are left as future work — [arXiv HTML](https://arxiv.org/html/2608.30480)

**HaloProbe: Bayesian Detection and Mitigation of Object Hallucinations in VLMs** (arXiv 2604.06165; v1 7 Apr 2026, v3 8 Nov 2026; listed as "Accepted at ICML 2026")
- Method: a Bayesian factorisation of external description statistics and internal decoding signals into a token-level hallucination posterior. It is used for non-invasive guided decoding — [arXiv abs](https://arxiv.org/abs/2604.06165)
- Detection AUROC on LLaVA-1.5-7B: **93.50 vs DIML 90.19**. Internal-confidence and uncertainty baselines are listed without AUROC. Mitigation is evaluated with CHAIR_s, CHAIR_i and F1 (e.g. beam search F1 76.1 vs 74.6), not AUROC — [arXiv HTML](https://arxiv.org/html/2604.06165)

**TruthPrInt: Mitigating LVLM Object Hallucination via Latent Truthful-Guided Pre-Intervention** (Duan et al.; arXiv 2503.10602; ICCV 2025)
- Method: detect hallucinated tokens from the latent subspace, then steer generation toward a learned "truthful direction". ComnHallu aligns hallucination subspaces across models and datasets. Models: MiniGPT-4, LLaVA-1.5, mPLUG-Owl2, Qwen2-VL and InternVL-2.5. Benchmarks: CHAIR, POPE and LLaVA-Bench — [arXiv HTML v2](https://arxiv.org/html/2503.10602v2); [ICCV page](https://iccv.thecvf.com/virtual/2025/poster/426)
- I did not retrieve the detector's AUROC. The paper is reported to cite a likelihood ratio LR+ near 20 for internal-state detection, but I did not verify this in the PDF — [arXiv](https://arxiv.org/pdf/2503.10602)

**Other detectors that use internal signals**
- **UniProbe** (arXiv 2608.10835) is a learned token-level detector on a frozen backbone. It reports 63.1 F1 / 90.0 AUC on POPE, against 41.0 / 75.0 for Token Grounding (I read only the search snippet) — [arXiv](https://arxiv.org/pdf/2608.10835)
- **HALP** (EACL 2026; arXiv 2603.05465) probes pre-generation internal states and reaches "up to 0.93 AUROC" on Gemma-3-12B, Phi-4-VL and Molmo-7B. Its best layers are mid-to-deep. I saw no POPE-specific numbers — [ACL Anthology](https://aclanthology.org/2026.eacl-long.287.pdf); [arXiv](https://arxiv.org/html/2603.05465v1)
- **TruthLens** (ECCV 2026; arXiv 2608.05616) fine-tunes the model to produce a truthfulness score for each object token. It reports beating the prior best on MS-COCO by "over 17% in AUROC" with Qwen2.5-VL-7B, and claims real and hallucinated object tokens "exhibit clear separability" in hidden-state space — [arXiv abs](https://arxiv.org/abs/2608.05616)
- **Reference-free Hallucination Detection for LVLMs** (arXiv 2408.05767) compares uncertainty, consistency and supervised hidden-state probes. It is early background for probe-vs-output comparisons; I did not extract numbers — [arXiv](https://arxiv.org/html/2408.05767v1)
- **Efficient Contrastive Decoding (ECD)** (arXiv 2504.12137) uses a lightweight detector on intermediate-layer features, reaching AUPRC "up to 74.05%" (search snippet only) — [arXiv](https://arxiv.org/pdf/2504.12137)

### Inferences
- The probe-vs-output gap on POPE is large and has been reproduced several times: probes score about 0.95–0.97 AUROC (VIB-Probe; Where Reliability Lives), against 0.64–0.78 for output probability or entropy (VIB-Probe baselines). Showing that the gap *exists* is therefore not novel.
- Caveat: VIB-Probe's AvgProb and AvgEnt baselines average over generated tokens. They may not be the same as the AUROC of the yes/no logit margin on POPE, which is the standard output score. I found no paper that directly reports "POPE AUROC of P(yes)−P(no)" next to a probe AUROC on the same model. This is worth checking in the PDFs. BICR notes that POPE detection is "learnable largely from language priors".
- Training-free internal signals (Jiang's internal confidence, VisER) beat output signals by 13–25 AUROC points on caption-level object detection.

### Gaps
- I could not get TruthPrInt's detection AUROC, UniProbe's per-model POPE breakdown, or BICR's POPE-only AUROC (it is in Appendix J, which I did not read).
- I found no paper reporting POPE AUROC of the yes/no logit margin side by side with a probe on the same LLaVA-1.5 checkpoint.

## Q2. Is there published "knows but doesn't say" evidence in LVLMs, especially visual information that exists at intermediate layers but is lost at the output, and specifically for missed objects (false negatives)?

### Takeaway
Yes for the general phenomenon. Several papers show that evidence is decodable or ranked high at intermediate layers but suppressed or overridden at the final layers: DeCo, VISTA, Diagnosing Visual Ignorance, Seeing but Not Believing, MLLMs Know Where to Look, and BlindTest. The closest to false negatives is VISTA's "hidden genuine information": visually grounded tokens that are never decoded still keep high rankings. DeCo also shows ground-truth tokens peaking around layers 20–28 and then dropping below hallucinated tokens at the last layers. **I found no paper that probes POPE-style "No" answers for present objects (yes/no false negatives) and shows the hidden state encodes presence.** Most work targets false positives.

### Cited Findings
**MLLM Can See? Dynamic Correction Decoding for Hallucination Mitigation (DeCo)** (arXiv 2410.11779; ICLR 2025)
- Claim: "although MLLMs incorrectly generate the objects in the final output, they are actually able to recognize visual objects in the preceding layers" — [arXiv abs](https://arxiv.org/abs/2410.11779)
- Probe: a probe at the last token of each of LLaVA-1.5-7B's 32 layers predicts whether an object exists. Accuracy is "higher in the preceding layers" and then falls. The model "still maintains around 80% accuracy" on non-existent objects — [arXiv HTML v2](https://arxiv.org/html/2410.11779v2)
- In an example, ground-truth tokens ("umbrella", "blue") are high-probability from about layer 18 but "drop sharply from layer 30", ending *below* the hallucinated tokens at the final layer. Across 500 images, activated ground-truth tokens fall mostly in layers 20–28, with a hit rate of 61.69% for layers 20–28 and 71.14% for 15–28 — [arXiv HTML v2](https://arxiv.org/html/2410.11779v2)
- This directly shows correct visual content being overridden late in the model, though framed around hallucinated objects being substituted for true ones.

**The Hidden Life of Tokens: Reducing Hallucination of LVLMs via Visual Information Steering (VISTA)** (Li et al.; arXiv 2502.03628; ICML 2025, PMLR v267)
- The paper finds "gradual visual information loss", "early excitation" (meaningful tokens peak before the final layer) and "hidden genuine information": visually grounded tokens that are never decoded still keep relatively high rankings — [arXiv abs](https://arxiv.org/abs/2502.03628); [PMLR](https://proceedings.mlr.press/v267/li25ca.html)
- VISTA is training-free and combines visual steering with early-layer logits. It reports about 40% less hallucination. I read that figure in a garbled secondary extract, so verify it — [ResearchGate](https://www.researchgate.net/publication/388792007_The_Hidden_Life_of_Tokens_Reducing_Hallucination_of_Large_Vision-Language_Models_via_Visual_Information_Steering); [GitHub](https://github.com/LzVv123456/VISTA)
- "Hidden genuine information" is the closest published analogue to latent false negatives in captioning: true objects that are internally ranked but never emitted. (Inference from the abstract wording.)

**Diagnosing Visual Ignorance in Vision-Language Models** (Zhou, Zhang, Wang, Peking University; arXiv 2606.06890; v2 Sep 2026; preprint)
- Models: Qwen2.5-VL-3B/7B and LLaVA-v1.6-Mistral-7B, on 12 benchmarks including RePOPE — [arXiv HTML](https://arxiv.org/html/2606.06890)
- In counting edits where the final answer follows the language prior, a probe gives the correct visual count >50% probability at an intermediate layer, with >90% held-out probe accuracy. This happens in 49.8% of Qwen-3B cases and 62.5% of Qwen-7B cases — [arXiv HTML](https://arxiv.org/html/2606.06890)
- Internal-to-output coupling is weak in layers 12–23 (β=0.123) and strong in layers 24–35 (0.876). The override is localised to layer-27 attention (+0.160 vs MLP −0.003) — [arXiv HTML](https://arxiv.org/html/2606.06890)
- It does not study object presence or false negatives, and proposes no AUROC-improving intervention — [arXiv HTML](https://arxiv.org/html/2606.06890)

**Seeing but Not Believing: Probing the Disconnect Between Visual Attention and Answer Correctness in VLMs** (Liu et al.; arXiv 2510.17771; ICLR 2026)
- Deep layers "sparsely but reliably attend to localized evidence regions" even when the final answer is wrong. VEA (Visual Evidence Augmentation) is a training-free method that highlights those regions and improves **accuracy** on LLaVA, Qwen, Gemma and InternVL — [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10010230); [arXiv](https://arxiv.org/html/2510.17771v1)

**MLLMs Know Where to Look: Training-free Perception of Small Visual Details with Multimodal LLMs** (Zhang, Khayatkhoei, Chhikara, Ilievski; arXiv 2502.17422; ICLR 2025)
- Attention locates the relevant region even when the answer is wrong, and accuracy is causally sensitive to object size. ViCrop is a training-free method that crops using the model's own attention or gradient maps. It is evaluated with accuracy on 7 VQA benchmarks — [arXiv](https://arxiv.org/abs/2502.17422); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/aaa0ac4253da75faf9b0dc0dda062612-Abstract-Conference.html)
- Small, missed details are one mechanism behind false negatives. (Inference.)

**Related "fails to say" papers in other domains**
- **Vision Language Models are Blind (BlindTest)** (arXiv 2407.06581): linear probes show visual information is kept before and after the projector, "but is lost in the LLM" — [arXiv](https://arxiv.org/html/2407.06581v6)
- **Lost in Read-out** (arXiv 2611.22564; 17 Nov 2026): image quality is "linearly decodable from the vision encoder and still from the last language layer". A closed-form edit to one last-layer neuron recovers 86–100% of the ridge-head gain beyond the answer. It does not transfer to yes/no questions, and the page reports no SRCC or AUROC — [arXiv abs](https://arxiv.org/abs/2611.22564)
- **Probing Visual Concepts in Lightweight VLMs for Automated Driving** (arXiv 2603.06054): reports a "cognitive failure" case where a probe decodes the answer from the final layers but the generated answer is wrong — [alphaXiv](https://www.alphaxiv.org/abs/2603.06054)
- **The Visual Insensitivity Gap** (arXiv 2609.00868): even when the vision encoder registers a change, the final predicted word changes in only 2–11% of cases (search snippet) — [alphaXiv](https://www.alphaxiv.org/abs/2609.00868)
- **The First to Know** (arXiv 2403.09037): linear probes on LLaVA-1.5 work best at middle layers, and the signal fades over later generated tokens. The task is inappropriate-instruction detection, not objects — [arXiv](https://arxiv.org/html/2403.09037)
- Counter-evidence: **Do You Remember? Toward Memory-Centric Multimodal AI** (arXiv 2607.11919) reports that LLM hidden states at visual-token positions keep almost no information recoverable for *pixel-level reconstruction* — [arXiv](https://arxiv.org/pdf/2607.11919)

**False-negative coverage**
- The training-bias paper (2508.04567) focuses on false positives on counterfactual images. Its recall is high, and it does not analyse false negatives — [arXiv HTML](https://arxiv.org/html/2508.04567)
- DeCo lowers AMBER Cover slightly (47.5 vs 48.9 greedy), meaning fewer true objects are mentioned. The authors note its diversity is "somewhat lacking". Internal-evidence corrections tuned against false positives can cost recall — [arXiv HTML v2](https://arxiv.org/html/2410.11779v2)
- A targeted search for "LVLM object omission / false negatives / internal representations" turned up only behavioural observations, such as LogicCheckGPT noting the omission of "less conspicuous yet existent objects". It found no probe study — [ACL Findings 2024](https://aclanthology.org/2024.findings-acl.414.pdf)

### Inferences
- "Intermediate layers know, the final layers override" is established for hallucinated objects (DeCo), for counting under edits (Visual Ignorance), for spatial and low-level tasks (BlindTest, Lost in Read-out) and for attention localisation (Seeing but not Believing; MLLMs know where to look).
- VISTA's "hidden genuine information" is the nearest claim about true objects that are encoded but not emitted, and it concerns captions. **A probe or logit-lens study of yes/no false negatives on POPE (present object, answer "No") showing intermediate-layer presence evidence appears to be an open niche.** This is a negative finding from about 25 searches and fetches, not proof of absence.

### Gaps
- I did not read the full VISTA tables for any recall-oriented metric (e.g. AMBER Cover) or quantitative "hidden genuine" statistics.
- "Probing the 'Conscious' Mind: Selective Access and Global Workspace in VLMs" (arXiv 2611.26590) appeared only through a bytez summary and is unverified — [bytez](https://bytez.com/docs/arxiv/2611.26590/paper)

## Q3. Which training-free or lightweight methods use internal evidence to change the final yes/no or caption, and does any of them improve threshold-free discrimination (POPE AUROC) rather than only accuracy?

### Takeaway
There are many training-free methods that use internal evidence: layer contrast and early exit (DeCo, VaLiD, EVA, TCD, iTaD, VEGD), steering (VISTA, TruthPrInt, ProjectAway, VIB-Probe head suppression), and attention re-use (VEA, ViCrop). **Every one I checked reports POPE accuracy, F1, yes-ratio, CHAIR or MME, not the AUROC of the corrected model's own yes/no score.** The AUROC gains in the literature belong to separate detectors (VIB-Probe, internal confidence, BICR, VisER, HaloProbe), not to the edited output. I found no published intervention shown to raise POPE AUROC of the model's own output.

### Cited Findings
**Layer-contrast and early-exit decoding**
- **DeCo** (ICLR 2025; arXiv 2410.11779) picks preceding layers adaptively and mixes their logits into the final layer. It is training-free with about 1.2x latency — [arXiv abs](https://arxiv.org/abs/2410.11779)
  - POPE **F1** with greedy decoding: InstructBLIP 80.0→84.9; MiniGPT-4 58.5→77.4; LLaVA-1.5 82.2→86.7; Qwen-VL 85.2→86.3.
  - Other reported numbers: average suppression of caption hallucination of 10.8%.
  - Not reported: AUROC and POPE accuracy.
  - Source: [arXiv HTML v2](https://arxiv.org/html/2410.11779v2)
- **VaLiD: Visual Layer Fusion Contrastive Decoding** (arXiv 2411.15839) contrasts the final *visual-encoder* layer with early ones. It reports POPE accuracy, precision, recall, F1 and yes-ratio, with no AUROC seen — [arXiv HTML](https://arxiv.org/html/2411.15839)
- **EVA: Extracting Visual Facts from Intermediate Layers** (arXiv 2507.15652) uses early exit on image+text and text-only inputs and picks a layer by JS divergence. It is training-free — [arXiv HTML](https://arxiv.org/html/2507.15652v1)
- **Tri-layer Contrastive Decoding (TCD)** (arXiv 2510.14304) contrasts mature, amateur and visually grounded layers using early exit plus a watermark visual prompt — [arXiv HTML](https://arxiv.org/html/2510.14304)
- **iTaD** (NAACL 2025) contrasts against the intermediate layer whose visual-token representation is farthest from the last layer — [ACL Anthology](https://aclanthology.org/2025.naacl-long.75.pdf)
- **VEGD: Visual Evidence-Guided Decoding** (arXiv 2611.25524) finds direct evidence access is strongest in middle layers. It is evaluated on POPE, CHAIR and MME-Hallucination (snippet only) — [arXiv](https://arxiv.org/pdf/2611.25524)
- **ECD** (arXiv 2504.12137) combines contrastive decoding with a lightweight intermediate-layer hallucination detector — [arXiv](https://arxiv.org/pdf/2504.12137)

**Steering and editing with internal evidence**
- **VISTA** (ICML 2025) is training-free and combines visual steering vectors with early-layer logits — [arXiv](https://arxiv.org/abs/2502.03628)
- **ProjectAway** (Jiang et al., ICLR 2025) reduces CHAIR hallucinations by up to 25.7% while keeping recall about the same — [arXiv HTML v2](https://arxiv.org/html/2410.02762v2)
- **TruthPrInt** (ICCV 2025) uses a detector to intervene before decoding — [arXiv](https://arxiv.org/html/2503.10602v2)
- **VIB-Probe** suppresses heads using gradients of its risk score. Results are in accuracy and F1 only — [arXiv HTML](https://arxiv.org/html/2601.05547)
- **Nullu** (arXiv 2412.13817) projects weights away from a "HalluSpace" — [arXiv](https://arxiv.org/pdf/2412.13817)

**Attention-based re-looking**
- **VEA** (ICLR 2026) improves accuracy — [ICLR](https://iclr.cc/virtual/2026/poster/10010230)
- **ViCrop** (ICLR 2025) improves accuracy — [arXiv](https://arxiv.org/abs/2502.17422)

**Methods closest to threshold-free or calibration framing**
- **HaloProbe** (ICML 2026) uses its detector posterior to guide beam search. Detection AUROC is 93.50, but mitigation is measured in CHAIR and F1 — [arXiv HTML](https://arxiv.org/html/2604.06165)
- **Energy-Guided Decoding** (arXiv 2507.07731) directly targets the "Yes" over-confidence imbalance on POPE, MME and MMVP. It reports a 15.59% average reduction in yes-ratio gap, with accuracy and F1 rather than AUROC — [arXiv HTML](https://arxiv.org/html/2507.07731)
- **Look Again Before You Abstain (BCEA)** (Xu et al.; arXiv 2606.16667; v4 Jul 2026; preprint) chooses among answer, abstain and acquire-evidence (zoom or crop) on a "balanced object-existence benchmark". Its motivation is that a state-of-the-art conformal filter must abstain on >80% of claims to keep hallucination below 5%. The abstract does not say whether internal signals are used, nor report AUROC or false-negative analysis — [arXiv abs](https://arxiv.org/abs/2606.16667)
- A targeted search for "POPE AUROC decoding intervention" found HaloProbe, Energy-Guided Decoding, VaLiD, CMAC (CVPR 2026) and IMCCD. None of them reported a POPE AUROC gain for the corrected output — [CMAC CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Cross-Modal_Attention_Calibration_for_LVLM_Hallucination_Mitigation_CVPR_2026_paper.pdf); [IMCCD](https://arxiv.org/html/2501.01926v1)

**Self-consistency of internal readouts**
- "Where Reliability Lives" measures behavioural self-consistency (K=10; R_pb=0.43) as a predictor, not as a correction method — [arXiv abs](https://arxiv.org/abs/2605.08200)
- I found no paper that uses agreement across layer-wise logit-lens readouts to *rewrite* the yes/no answer and reports AUROC.

### Inferences
- **The literature splits into two disconnected lines.** (a) Detectors from internal evidence report AUROC gains, but leave the model's answer unchanged or abstain. (b) Decoding and steering corrections report accuracy, F1 or CHAIR. Accuracy and F1 gains on POPE can come purely from shifting the yes/no threshold or the yes-ratio; Energy-Guided Decoding explicitly targets the yes-ratio gap. A method shown to raise the *rank-based* discrimination (AUROC) of the model's own P(yes)−P(no) score on POPE, rather than its operating point, appears unpublished as of 2026-11-24. This is an inference from absence across about 25 searches and fetches; check papers' appendices before claiming novelty.
- **False negatives are under-served.** Most corrections are built to cut false positives (Obliviate's TNR gain, DeCo, ProjectAway, VIB-Probe), and DeCo shows a small coverage loss. A method that uses intermediate-layer presence evidence to flip false "No" answers, with AUROC as the evaluation, would be distinct from the work found.
- DeCo's "ground-truth tokens peak at layers 20–28 then drop at layer 30" and VISTA's "hidden genuine information" are the strongest prior-art claims that a false-negative-oriented method must cite and separate itself from.

### Gaps
- I did not open the full tables of VaLiD, EVA, TCD, iTaD, VEGD, CMAC or VISTA to confirm no AUROC appears in any appendix.
- I could not confirm the venues or dates of EVA, TCD, VEGD, UniProbe or ECD beyond their arXiv IDs.
- BCEA's models, internal-signal use and false-negative handling could not be read from the abstract page.
