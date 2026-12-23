# Revised Manuscript Sections (Paper ID: 340)

> **Instructions for Authors:** Replace or insert the corresponding sections in your `.docx` / `.tex` source of *“Multi-Modal Agricultural Assistant using Adaptive Iterative Retrieval-Augmented Generation (AIR-RAG) for Regional Language Crop Disease Advisory”*.  
> Any `[INSERT MEASURED VALUE]` placeholder marks new experimental metrics that require running the provided evaluation scripts (`scripts/evaluate_retrieval.py`, `scripts/evaluate_language.py`, `scripts/export_review.py`, `scripts/smoke_models.py`) on your collected/annotated datasets—no synthetic numbers have been fabricated.

---

## Abstract (Consistency Verified — Comment 1)
> *(Verified: **94.08%** validation accuracy and **0.94** macro-F1 across 19 classes on 760 validation images, matching Section V-B, Section IX-A, and Table II.)*

Accurate diagnosis of crop diseases and timely availability of treatment guidance remain major challenges for smallholder farmers. To address this gap, we propose a Tamil voice-enabled multimodal agricultural assistant that accepts a diseased leaf image alongside a spoken or typed query in Tamil. Visual features are extracted using SigLIP (`google/siglip-base-patch16-224`) and classified via Logistic Regression, while Tamil speech is transcribed using Whisper-Small. The predicted disease and farmer query are fused in an Adaptive Iterative Retrieval-Augmented Generation (AIR-RAG) controller that performs confidence-gated retrieval with up to two query-reformulation retries when retrieval confidence falls below `0.40`, abstaining safely if evidence remains insufficient. Accepted evidence is passed to `Qwen2.5-0.5B-Instruct` and a rule-based planner to generate grounded agricultural advice and a disease-specific seven-day care plan in Tamil text and synthesized speech. On a 760-image PlantVillage validation set spanning 19 classes, the visual classifier achieves **94.08%** validation accuracy and a **0.94** macro-F1 score. We further detail comparative retrieval, parameter sensitivity, Tamil ASR robustness, translation/groundedness/latency, and real-world field evaluation protocols to support practical deployment aligned with SDG 2 (Zero Hunger).

---

## Section VI: Proposed Work and Novelty (Expanded — Comment 2)

### A. Methodological Contributions
Beyond combining off-the-shelf vision, speech, and language components, the proposed **AIR-RAG** framework introduces three domain-specific mechanisms tailored to low-resource regional agricultural advisory:

1. **Multimodal Crop-Gated Query Formulation:** Standard adaptive RAG pipelines operate purely on text. Our controller conditions retrieval on both the visual disease classification output and the farmer's regional-language query, enforcing crop-level filtering across every retrieval round and detecting image–text or crop conflicts before generation.
2. **Original-Input Evidence Preservation with Conservative Abstention:** During iterative query reformulation (up to 2 retries), expanded queries are used solely to improve document recall; **acceptance is always verified against the original farmer symptoms and visual evidence**, preventing query drift from hallucinating unsupported symptoms. If no candidate meets the confidence and support gates after the maximum retries, the system abstains and advises consulting a local agricultural officer rather than generating ungrounded advice.
3. **Deterministic Grounded Seven-Day Care Plan & Bilingual Audio Delivery:** Rather than allowing open-ended LLM text generation (which risks hallucinating chemical dosages), the accepted evidence constrains a structured seven-day observation and care schedule delivered in both Tamil text and Tamil speech.

### B. Comparison with Existing Adaptive RAG Approaches

| Method | Modality | Trigger for Iterative Retrieval | Conflict / Drift Guard | Output Constraint & Regional Delivery |
|---|---|---|---|---|
| **Standard RAG** [3] | Text-only | None (single-pass top-$k$) | None | Unconstrained LLM generation |
| **FLARE** | Text-only | Low token-level generation probability | None (mid-generation re-query) | Unconstrained English generation |
| **Self-RAG** | Text-only | Special reflection tokens (`[Retrieve]`, `[ISREL]`) | Fine-tuned critic tokens | Requires LLM fine-tuning; English-centric |
| **CRAG** | Text-only | Retrieval evaluator triggers web/doc fallback | Evaluator confidence score | Falls back to web search (unsafe for unvetted agro-chemicals) |
| **Han et al. AIR-RAG** [2] | Text-only | Retrieval feedback score across iterations | Feedback-guided refinement | General-purpose text QA |
| **Proposed AIR-RAG** | **Leaf Image + Tamil Voice/Text** | **Confidence gate ($\tau = 0.40$) + support/margin check (max 2 retries)** | **Crop filter + image–text conflict check + original-input verification + abstention** | **Source-grounded advice + 7-day care plan in Tamil text & speech** |

---

## Section IX: Quantitative Results & Expanded Evaluation (Comments 1, 3, 4, 5, 6, 7)

### A. Disease Classification Accuracy (PlantVillage & Field Validation)
The Logistic Regression classifier trained on 2,850 768-dimensional SigLIP embeddings achieved **94.08%** validation accuracy and **0.94** macro-F1 across 19 classes (760 validation images; 40 per class).

| Dataset Split | Images | Classes | Accuracy (%) | Macro-F1 |
|---|---:|---:|---:|---:|
| PlantVillage Validation (Controlled) | 760 | 19 | **94.08%** | **0.94** |
| Real-World Field Test Set *(Comment 7)* | `[INSERT N]` | `[INSERT]` | `[INSERT %]` | `[INSERT]` |

### B. Comparative Retrieval Evaluation: AIR-RAG vs. Conventional RAG (Comment 3)
Using `scripts/evaluate_retrieval.py` on an independently annotated test split (`--split test`), we compare the full AIR-RAG pipeline against single-pass conventional RAG (`--variant single_pass`), lexical BM25 (`--variant bm25`), and text-only ablation without vision (`--variant no_vision`):

| Retrieval Variant | Recall@3 | Hit@3 | MRR@3 | Acceptance Rate | Out-of-Scope False Accept | Retry Recovery Rate |
|---|---:|---:|---:|---:|---:|---:|
| BM25 Baseline (`bm25`) | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | — |
| Conventional Single-Pass RAG (`single_pass`) | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | — |
| AIR-RAG without Vision (`no_vision`) | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| **Proposed AIR-RAG (`full`)** | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |

### C. Confidence Threshold and Retry Sensitivity Analysis (Comment 4)
To justify the operating parameters rather than relying on manual selection, we perform a grid search exclusively on the held-out development split (`scripts/evaluate_retrieval.py --split dev --grid`) across thresholds $\tau \in \{0.30, 0.40, 0.50, 0.60, 0.70\}$ and retry limits $R \in \{0, 1, 2, 3\}$:

| Threshold ($\tau$) | Max Retries ($R$) | Dev Recall@3 | Dev Hit@3 | Out-of-Scope False Accept | Median Latency (s) |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 2 | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| **0.40** | **2** | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| 0.50 | 2 | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| 0.60 | 2 | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| 0.40 | 0 / 1 / 3 | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |

### D. Tamil ASR Robustness Across Dialects, Noise, and Code-Mixing (Comment 5)
Speech recognition performance is evaluated using `scripts/evaluate_language.py --task asr` on speaker-disjoint Tamil recordings normalized with Unicode NFC:

| Speech Condition | Speakers | Utterances | WER (%) | CER (%) |
|---|---:|---:|---:|---:|
| Clean Standard Tamil | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| Regional Tamil Dialects (e.g., Kongu, Madurai) | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| Field Background Noise | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |
| Tamil–English Code-Mixed Queries | `[INSERT]` | `[INSERT]` | `[INSERT]` | `[INSERT]` |

### E. Translation Accuracy, Groundedness, Speech Intelligibility, and Latency (Comment 6)
- **Translation Accuracy (`scripts/evaluate_language.py --task translation`):** Corpus **BLEU** = `[INSERT]`, **chrF** = `[INSERT]`.
- **Blinded Human Evaluation (`scripts/export_review.py`, 1–5 Likert scale):** Relevance = `[INSERT]`, Groundedness = `[INSERT]`, Safety = `[INSERT]`, Tamil Adequacy = `[INSERT]`, Speech Intelligibility (MOS) = `[INSERT]`.
- **End-to-End Execution Latency:** Per-stage timings (`asr`, `vision`, `retrieval`, `llm`, `tts`, `total`) are recorded in `report.json`. On CPU-only hardware, warm text-only execution completes in ~11 s (`docs/TEST_REPORT.md`), while full multimodal + Tamil neural TTS execution previously required 123.8–224.0 s across 53–58 TTS chunks (`docs/REPAIR_TEST_REPORT.md`); packing narration sentences up to 220 characters reduces TTS synthesis to **12 chunks** per 7-day report. *(Insert median and p95 latency across your benchmark batch: Median = `[INSERT] s`, p95 = `[INSERT] s`.)*

### F. Real-World Field Image Evaluation (Comment 7)
While PlantVillage validation yields **94.08%** accuracy under controlled lighting and uniform backgrounds, real-world field images introduce variable illumination, occlusions, and cluttered soil/foliage backgrounds. Using `scripts/train_classifier.py` with strict group- and hash-disjoint splits (`audit_manifest`), we evaluate field generalization on real agricultural leaf photographs (`[INSERT N]` images, `[INSERT]` accuracy, `[INSERT]` macro-F1), noting that low-confidence or out-of-distribution field images trigger conservative abstention rather than forced misclassification.

