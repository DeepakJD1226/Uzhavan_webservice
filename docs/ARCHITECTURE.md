# Repair architecture
1. Validate photo, audio and typed input; Whisper transcribes Tamil/English without translation.
2. Resolve crop from user selection or original text. SigLIP screens leaf scope, then a supervised plant classifier scores supported labels. A supplied custom SigLIP head remains supported.
3. Retrieve crop-filtered bilingual evidence with keyword evidence, BM25 and optional BGE-M3. Iterative query expansion cannot create new original symptom evidence.
4. Reject crop conflicts or strong image/text conflicts. Scores are development heuristics, not calibrated probabilities.
5. Qwen (or configured Ollama) selects only allowed source/action IDs. Invalid/unavailable LLM output uses a visible source-template fallback.
6. Compose bilingual care and seven-day monitoring steps using source-adapted actions and condition-specific observation targets. Complete Tamil narration uses native Tamil MMS in short chunks.
7. Save an independent report and audio under a new random case ID. Frontend changes invalidate old results; voice replaces symptoms unless append is selected.

Large models are released between stages in low-memory mode; the small Tamil voice stays warm. Requests are serialised to avoid overlapping inference.
The UI is a local FastAPI application with bundled Tamil fonts. No hosted model API is required by default.
