# Repair verification — final source package, 2026-10-16

Final source regressions: 45 passed (one dependency deprecation warning). Python compilation and JavaScript syntax checks passed. See regression_results.txt.
The unit speech fixture is explicitly labelled UNIT_TEST_WAVEFORM_NOT_SPEECH; it does not establish speech quality.

Observed real-model checks on the repaired implementation, 2026-10-15:
- Native Tamil MMS voice and the trained MobileNetV2 plant classifier loaded and executed.
- Seven public PlantVillage examples produced the expected six disease labels and one apparently healthy tomato label: tomato early blight, tomato late blight, tomato bacterial spot, potato early blight, potato late blight, maize common rust, healthy tomato.
- A blank image and a synthetic document were rejected as unclear.
- English synthetic input was transcribed as: My tomato leaves have brown spots. What should I do?
- A 10.38-second Tamil neural sample was automatically identified as Tamil (language score 0.9464). The transcript contained errors and omitted part of the utterance. This is not proof of native intelligibility or accurate Tamil ASR.
- A combined tomato image/synthetic Tamil voice case returned possible tomato early blight using real BGE-M3, Qwen and MMS. Its complete Tamil audio was 249.30 seconds in 58 segments; total processing was 223.989 seconds on that CPU.
- A Tamil-text maize case returned possible maize common rust using real BGE-M3, Qwen and MMS. Its complete Tamil audio was 215.47 seconds in 53 segments; total processing was 123.756 seconds.
- Both completed reports contained all seven Tamil day actions and had different narration and audio hashes.
- Peak process RSS observed after those cases was 7,472,504 KiB in an 8 GiB Linux environment; 16 GB system RAM is recommended, especially on Windows.
- A complete healthy-photo narration run was started, but completion was not retained across the workspace refresh. No successful full healthy-report audio run is claimed.

Observed browser checks on the same repaired frontend, 2026-10-15:
- Chromium 134 / Playwright 1.51 loaded the bundled Tamil font.
- Seven bilingual plan days and language tabs worked.
- A genuine generated audio file was served and downloaded by FastAPI.
- An injected failed next analysis cleared the old result and audio.
- Editing inputs invalidated the old output.
- Voice replaced text by default; explicit append worked.
- Invalid image upload cleared the previous photo. New case reset fields.
- No horizontal overflow at widths 320, 390 and 1440; no JavaScript errors.
Browser tests replayed a genuine backend report through HTTP fixtures. Model inference was exercised separately.

The original generated report/audio files from those two long runs were not retained in the resumed workspace. The measurements above are recorded from the successful execution output, not recreated as new runs. The supplied source checkpoint preserves the core implementation tested there.

Limitations:
Public PlantVillage examples may overlap training data; these checks are NOT held-out accuracy or field validation.
Synthetic input does not establish farmer speech recognition accuracy.
Human Tamil listening review, farmer usability testing, local agronomic validation and native Windows execution remain outstanding.

Fresh final-package speech check, 2026-10-16: native Tamil MMS generated the included 12.64-second, four-segment, mono 16 kHz WAV from the supplied Tamil-script narration. The WAV has audible signal and valid sample data. No human listening score is claimed.
