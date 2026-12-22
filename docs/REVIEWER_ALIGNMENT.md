> Historical v1 document. For the current repair, see REPAIR_TEST_REPORT.md and ../README.md. Earlier metrics are not new repair results.

# Reviewer alignment and manuscript limits

This mapping is based on the reviewer-evaluation headings embedded in `FINAL_ICAISDA_2026_AIR_RAG_Reviewer_Aligned.ipynb`. Separate reviewer letters, paper text, venue template, page limit and submission rules were not supplied. Those document-format requirements cannot be certified from the notebook alone.

| Concern represented in the notebook | Delivered implementation | Still needed before reporting completion |
|---|---|---|
| Contribution/novelty framing | Explicit system-integration framing; adaptive retrieval and model roles documented | Align the actual paper with its venue and relevant literature; do not claim pretrained-model novelty |
| R1 1–2 / R2 2–3: gold evidence and baselines | Independent-label CSV, ID catalogue, Recall@3, Hit@3, MRR, raw traces, ablations | Real farmer queries, independently assigned labels and untouched test split |
| Threshold/retry sensitivity | Dev-only threshold × retry grid; test-grid rejection | Choose settings on dev, report held-out results and costs |
| Classifier performance | Safe head training/export, group and duplicate split checks, per-class metrics, confusion matrix, dev calibration | Actual labelled data, fitted head, external field validation and calibration evaluation |
| Tamil ASR | Real multilingual Whisper adapter; WER/CER script; transcript correction | Consented natural Tamil recordings, independent verbatim references, speaker-disjoint evaluation |
| R1 4 / R2 6: translation/bilingual adequacy | Aligned Tamil/English records, seven-day output and complete Tamil narration; BLEU/chrF utility for separate translation experiments | Bilingual review of every record and real outputs; do not claim NLLB use in this version |
| R2 5: evidence provenance and corpus | 20 condition records with 20 source records and explicit review status | Agronomist review, dated maintained corpus, broader field coverage; 20 is still small |
| R2 6–7: answer relevance, grounding, latency | Saved actual outputs, stage timing, blinded human-review export and rubric | Independent raters, inter-rater agreement, representative end-to-end cases and measured median/p95 |
| R2 7: abstention and safe advice | Weak-input rejection, conflict gate, source/action whitelist, urgent-today instructions, bounded uploads | Expert review and systematic adversarial/field testing beyond automated checks |
| Project usability | Responsive app, Tamil font, image/voice/text, editable transcript, audio/export/print | Native farmer usability study, noisy audio testing, platform testing on target devices |

## Accurate paper description

“Uzhavan AIR integrates pretrained multimodal models with crop-filtered adaptive evidence retrieval, constrained action selection and aligned Tamil/English care guidance. The interface delivers a seven-day observation/care schedule and Tamil narration. Model and retrieval scores are treated as heuristics; insufficient or conflicting evidence causes abstention.”

Do not turn this paragraph into a claim of validated diagnostic efficacy. Do not claim a plant will be saved in seven days. The calendar is an application protocol; only explicitly attributed care actions are adapted from extension sources. No chemical doses are generated.

## Changes from the supplied notebook

- Corrected the image path: actual PIL images enter the SigLIP processor; feature extraction is not called with the wrong processed object.
- Separated data/model initialisation, inference, evaluation and the browser interface so cells need not be executed in a fragile order.
- Replaced English-only semantic retrieval with multilingual BGE-M3 plus bilingual lexical/symptom matching.
- Made all seven days bilingual and included them in the actual downloadable Tamil audio.
- Replaced distance-derived “confidence” with an explicitly uncalibrated score and original-input evidence gate.
- Added traceable condition/source records; no reviewer labels, ratings, superiority claims or accuracy numbers are invented.
- Replaced unrestricted generated treatment and runtime NLLB translation with constrained action selection and paired language records. This is an architecture change that must be reflected in the paper.

The research tools are ready to run; human annotation, data collection and scientific validation remain work for the research team. Include failed/degraded model modes in reports rather than silently excluding them.
