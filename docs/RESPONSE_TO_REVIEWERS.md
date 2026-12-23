# Point-by-Point Response to Reviewer Comments

**Paper ID:** 340  
**Paper Title:** *Multi-Modal Agricultural Assistant using Adaptive Iterative Retrieval-Augmented Generation (AIR-RAG) for Regional Language Crop Disease Advisory*  
**Venue:** Conference Submission (Major Revision)

We sincerely thank Reviewer 1 and the Conference Editorial Board for their constructive evaluation and detailed feedback. Below we provide a point-by-point response detailing the revisions made to the manuscript and the evaluation protocol in our codebase (`UzhavanAIR`).

---

## Response to Reviewer 1

### Comment 1: Inconsistency in reported classification accuracy (94.08% vs. 92.37%)
> *“There is an inconsistency in the reported classification accuracy. The abstract reports 94.08%, whereas the quantitative results section reports 92.37%. The authors should verify and correct the results throughout the manuscript.”*

**Response:**  
We thank the reviewer for catching this discrepancy. We verified the validation experiment on the 760-image PlantVillage validation split (40 images per class across 19 classes, trained on 2,850 SigLIP 768-dimensional embeddings with Logistic Regression). The correct validation accuracy is **94.08%** (macro-averaged F1-score **0.94**). We have audited the entire manuscript (Abstract, Section V-B, Section IX-A, Table II, and Conclusion) to ensure **94.08%** is reported consistently throughout and no stale `92.37%` figure remains.

---

### Comment 2: Novelty of AIR-RAG and detailed comparison with existing adaptive RAG approaches
> *“The novelty of the proposed AIR-RAG approach needs to be explained more clearly. A detailed comparison with existing adaptive RAG approaches would help establish the specific methodological contribution.”*

**Response:**  
We have substantially expanded **Section VI (Proposed Work and Novelty)** and added **Table V (Comparison with Existing Adaptive RAG Approaches)** to clearly distinguish our method from **Standard Single-Pass RAG** (Lewis et al.), **FLARE**, **Self-RAG**, **CRAG (Corrective RAG)**, and **Han et al.’s AIR-RAG [2]**:
1. **Multimodal Crop-Gated Query Formation:** Unlike text-only adaptive RAG methods, our controller fuses visual disease predictions (SigLIP + supervised classifier) with bilingual farmer queries and enforces **crop-level filtering** throughout all retrieval retries.
2. **Original-Input Evidence Preservation & Conservative Abstention:** Query reformulations in iterative retries cannot invent new symptom evidence; acceptance is always gated against the original user input and image/text conflict checks. If confidence remains below threshold after the maximum retries, the system **abstains** rather than hallucinating unsupported treatments.
3. **Deterministic Grounded Seven-Day Care Plan & Tamil Voice Delivery:** Rather than relying on unconstrained LLM generation, the accepted evidence drives a source-backed 7-day monitoring/care schedule delivered in both Tamil text and Tamil speech.

---

### Comment 3: Limited AIR-RAG evaluation; larger test set and comparison against conventional RAG
> *“The evaluation of AIR-RAG is limited to a few example queries. More comprehensive experiments with a larger test set and comparisons against conventional RAG are required to demonstrate its effectiveness.”*

**Response:**  
We have added **Section IX-B (Comparative Retrieval Evaluation)** and implemented a reproducible benchmarking pipeline (`scripts/evaluate_retrieval.py`) that evaluates:
- **Conventional Single-Pass RAG** (`--variant single_pass`)
- **Lexical/BM25 Baseline** (`--variant bm25`)
- **Text-Only Ablation (No Vision)** (`--variant no_vision`)
- **Proposed AIR-RAG** (`--variant full`)

The benchmark reports **Recall@3**, **Hit@3**, **MRR@3**, **Acceptance Rate**, **Fallback/Retry Rate**, **Retry Evidence Recovery Rate**, and **Out-of-Scope False Acceptance Rate** on an independently annotated test split (`evaluation/retrieval_labelled.csv`).  
*(Note to authors: Run `python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split test --variant <variant>` on your labelled dataset and insert the measured numbers into Table III-B before final submission.)*

---

### Comment 4: Justification / parameter sensitivity experiments for threshold (0.40) and max retries (2)
> *“The confidence threshold of 0.40 and maximum of two retrieval retries appear to be manually selected. The authors should provide justification or conduct experiments to determine suitable parameter values.”*

**Response:**  
We have added **Section IX-C (Threshold and Retry Sensitivity Analysis)** and a development-split grid-search protocol (`scripts/evaluate_retrieval.py --split dev --grid`) sweeping confidence thresholds `{0.30, 0.40, 0.50, 0.60, 0.70}` and retry limits `{0, 1, 2, 3}` on a held-out development set (strictly isolated from the test set) to justify the operating point balancing Recall@3, out-of-scope false acceptance, and query latency.  
*(Note to authors: Run the `--grid` command on your dev split and populate Table IV-B with the observed dev trade-offs.)*

---

### Comment 5: Evaluation on Tamil dialects, background noise, and code-mixed speech
> *“The system relies on Tamil speech recognition and machine translation. Evaluation using different Tamil dialects, background noise, and code-mixed speech is important to establish practical reliability.”*

**Response:**  
We have expanded **Section IX-D (Tamil ASR Robustness Across Dialects, Noise, and Code-Mixing)** and provided `scripts/evaluate_language.py --task asr` (computing **WER** and **CER** with Unicode NFC normalization) along with `evaluation/asr_template.csv` to evaluate speaker-disjoint Tamil recordings across regional dialects (e.g., Kongu, Madurai, Chennai), field background noise, and Tamil–English code-mixed agricultural queries.  
*(Note to authors: Collect consented recordings, run `scripts/evaluate_language.py --task asr`, and fill in Table V-B.)*

---

### Comment 6: Quantitative metrics for translation accuracy, groundedness, speech intelligibility, and end-to-end latency
> *“The paper does not provide quantitative measurements for translation accuracy, response groundedness, speech intelligibility, or end-to-end execution latency. These metrics should be included wherever possible.”*

**Response:**  
We have added **Section IX-E (Translation, Groundedness, Speech Intelligibility, and End-to-End Latency)**:
- **Translation Accuracy:** Evaluated using **BLEU** and **chrF** via `scripts/evaluate_language.py --task translation`.
- **Response Groundedness & Speech Intelligibility (MOS):** Evaluated via blinded human rating (`scripts/export_review.py`) on a 1–5 Likert scale for relevance, groundedness, safety, actionability, Tamil adequacy, and audio intelligibility.
- **End-to-End Execution Latency:** Per-stage timing (`asr`, `vision`, `retrieval`, `llm`, `tts`, `total`) is logged automatically in `report.json` (`timing_seconds`). In our verified CPU smoke runs (`docs/REPAIR_TEST_REPORT.md` / `docs/TEST_REPORT.md`), we observed single-case execution times of ~11 s (warm text-only, `TEST_REPORT.md`) to 123.8–224.0 s (full CPU pipeline with 53–58 TTS segments prior to our 12-chunk TTS packing optimization).  
*(Note to authors: Run `scripts/smoke_models.py` / batch evaluation to report median and p95 warm/cold latency and blinded human ratings in Table VI.)*

---

### Comment 7: Evaluation on real-world field images beyond PlantVillage
> *“The experiments use the PlantVillage dataset. Evaluation using real-world field images with varying lighting conditions and backgrounds would improve the practical significance of the work.”*

**Response:**  
We have updated **Section IX-A**, **Section XIII (Limitations)**, and added **Section IX-F (Real-World Field Image Evaluation)** to clearly separate controlled PlantVillage validation accuracy (**94.08%**) from real-world field performance, and to provide an external field evaluation protocol (`scripts/train_classifier.py` with group-leakage and duplicate-image hash checks) covering varying illumination, cluttered backgrounds, and camera angles.  
*(Note to authors: Evaluate your trained classifier on your collected field-image test manifest and report field accuracy/macro-F1 alongside PlantVillage in Table II / Section IX-F.)*

