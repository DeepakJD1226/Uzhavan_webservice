> Historical v1 document. For the current repair, see REPAIR_TEST_REPORT.md and ../README.md. Earlier metrics are not new repair results.

# Reproducible evaluation

Templates in `evaluation/` intentionally contain no approved labels or ratings. Blank files are not evidence that a reviewer requirement is complete. Run from the project directory after installing `requirements-dev.txt` and model dependencies.

## Retrieval

Fill `retrieval_template.csv` with real Tamil and English queries, mixed/casual language, ambiguous symptoms, unseen diseases and out-of-scope questions. Keep paraphrases from the same original scenario in a single dev/test group. Have an annotator inspect the condition catalogue and assign `gold_evidence_ids` (semicolon-separated **condition record IDs**, not source IDs), `in_scope=yes/no`, `human_verified=yes` and `annotator`. Crop is farmer-supplied metadata, not the expected diagnosis. Never populate queries or vision inputs using their gold labels.

```bash
python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split dev --grid
python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split test --variant full --threshold 0.42 --retries 2
python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split test --variant single_pass
python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split test --variant bm25
python scripts/evaluate_retrieval.py evaluation/retrieval_labelled.csv --split test --variant no_vision
```

The values .42 and 2 above are defaults, not empirically optimal settings. Use the actual chosen dev settings consistently across comparisons. Grid search is refused on test. Recall@3 is the fraction of relevant condition records retrieved; Hit@3 is any relevant record present; MRR uses the returned top three (report as truncated MRR@3). Out-of-scope false acceptance is reported separately. Retried-query fraction and evidence recovery are not treatment success rates.

`bm25` is a lexical/symptom/crop baseline with the same gate, not bare BM25. `single_pass` and `no_retry` are aliases. `vision_json`, when used, must contain **actual independently generated vision outputs**, never injected target classes. Without image cases, `no_vision` cannot establish a vision contribution. Store the original query groups/split protocol independently; the script detects exact duplicate queries across splits, not every paraphrase.

Timing includes actual call time; the first call may include model loading. Warm models before comparative latency experiments, report warm/cold separately and preserve hardware/thread settings. Default output paths encode variant/threshold/retries and overwrite on rerun; archive each experiment directory separately.

## Speech and bilingual text

Use `asr_template.csv`. Collect consented recordings from distinct speakers and dialects, field noise, phones and distances. Reference transcripts must be verbatim human transcriptions. Export the real model prediction without correcting it for ASR scoring. Use separate splits/speakers if selecting model or decoding settings.

```bash
python scripts/evaluate_language.py evaluation/asr_labelled.csv --task asr
python scripts/evaluate_language.py evaluation/translation_labelled.csv --task translation
```

Normalisation is Unicode NFC and collapsed whitespace; punctuation/case are retained. WER/CER and BLEU/chrF do not measure agronomic correctness. For bilingual records in this app, review semantic equivalence, crop names, negation and action instructions directly. The translation command supports a separate reference-based translation experiment; this app does not run NLLB. Do not label self-generated text as a human reference. Keep Tamil, English and mixed-language results separate when reporting performance.

## Human end-to-end review

Run real app cases, then:

```bash
python scripts/export_review.py --output evaluation/human_review.csv
```

The exporter produces unrated records in a reproducibly shuffled order and a separate key linking case IDs and audio files. Keep the key and model/version names out of blinded rating sheets. Export before reports expire; retain only consented research records under an appropriate project policy.

Use at least independent agronomic and Tamil-language review. Suggested 1–5 rubric: 1 unacceptable, 2 major errors, 3 mixed, 4 mostly correct/usable, 5 fully appropriate. For safety, 5 means no apparent harmful advice. Score relevance, groundedness, safety, actionability, Tamil adequacy and audio intelligibility, plus disease correctness, appropriate abstention and unsupported claims. Record disagreements, adjudication and inter-rater agreement rather than averaging away dangerous failures. `source_review_template.csv` supports record-by-record review; review status remains false until actual review is complete.

## Classifier and end-to-end accuracy

See TRAINING.md. Report head-only test performance and the complete multimodal decision with its abstentions separately. Do not report the small automated development tests as disease accuracy. Run the same independent test cases for each baseline/ablation, preserve raw outputs and report failure/degradation rates, not just successes.

For every experiment retain package versions, model revisions, knowledge-file SHA256, random seed, hardware, exact configuration, timestamp, annotated dataset/split hash and raw outputs. `scripts/download_models.py` writes a download manifest for the selected models; record Ollama's model digest separately when using Ollama.
