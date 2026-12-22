> Historical v1 document. For the current repair, see REPAIR_TEST_REPORT.md and ../README.md. Earlier metrics are not new repair results.

# Verification report — 14 October 2026

## Executed in the development environment

Linux x86-64, Python 3.12.14, CPU, PyTorch 2.6.0+cpu; model computations used four PyTorch threads. Exact package versions and Hugging Face revisions are retained in `tested_environment.json` and `live_integration_results.json`.

| Check | Observed result | What it establishes |
|---|---|---|
| Automated suite | 28 passed | Defined API, language-pair, seven-day, audio, uncertainty, evidence and evaluation guards behave as tested |
| Python/JavaScript syntax | Application/scripts compile; browser JavaScript parses | No syntax errors in those files |
| Notebook | All 10 cells structurally valid; code cells compile | Syntax only; Colab was not executed |
| BGE-M3 | Real multilingual model loaded; Tamil symptom query returned tomato_early_blight | Semantic adapter and corpus integration run |
| Qwen 0.5B | Real generation produced an accepted, schema-checked action selection | LLM path was used, not a fallback in the recorded example |
| SigLIP | Real image inference ran on a generic bee/flower photograph; healthy/out-of-distribution response | Adapter inference and conservative abstention run; no disease-image accuracy was measured |
| English Whisper | Synthetic English audio transcribed exactly in this one check | Audio decoding and English ASR path run |
| Tamil Whisper | Real Tamil decoding returned a transcript with substantial errors on a robotic synthetic clip | The Tamil adapter runs; satisfactory Tamil recognition is **not established** |
| Tamil synthesis | Actual non-silent WAV produced; complete example narration lasts about 188 seconds | A real downloadable audio file exists and all advice/plan text enters narration; human intelligibility is not rated |
| Browser workflow | Real voice upload, editable transcript, image + Tamil text, BGE/Qwen, seven plan cards, audio playback/download, language tabs | End-to-end browser integration works in the tested environment |
| Responsive layout | Desktop 1440 px and mobile 390 px checked; no horizontal overflow or JavaScript errors | Basic browser layout compatibility, not a farmer usability study |
| Tamil font | Bundled Noto Sans Tamil loaded and rendered | Tamil text renders without relying on system fonts |
| Evaluation utilities | Recall distinguishes fractional recall from any-hit; unverified gold rejected; group/identical-image leakage rejected; ASR/translation exact-match fixtures score correctly | Metric/code smoke checks, not research performance results |

Raw browser observations are in `browser_integration_results.json`. The sample text-only full workflow took about 11 seconds with models already loaded, and the browser image/text workflow about 39 seconds including first-use model work. These are individual smoke timings on this machine, **not median/p95 latency benchmarks**.

The automated suite uses lightweight configurations/fakes for some model-dependent branches so it runs without downloading weights. It also checks real eSpeak audio. Separate live-model checks exercise the actual adapters. One Starlette/AnyIO deprecation warning was present; tests passed.

## Not executed or not established

- Training a classifier or measuring field diagnostic accuracy: no checkpoint or labelled field dataset was attached.
- Natural Tamil farmer recordings, dialect/noise robustness, human Tamil translation or audio-intelligibility scoring.
- Agronomist review, crop recovery outcomes, pesticide selection/dosing, or a seven-day cure claim.
- Native Windows/macOS installers, Google Colab, CUDA, Docker, optional Ollama and online neural-TTS service integration.
- Load testing, multi-user security review, public deployment or venue-specific manuscript formatting.

A failed generic-image rejection or noisy voice transcript must not be relabelled as an accurate disease diagnosis. The shipped examples are synthetic scenarios and the evaluation templates remain unrated/unlabelled.
