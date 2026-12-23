---
title: Uzhavan AIR 2.0
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: "5.23.3"
python_version: "3.12"
app_file: hf_app.py
---

# Uzhavan AIR 2.0
Tamil / English crop assistance with leaf photos, typed symptoms and Whisper voice input.
Reports include bilingual explanations, seven days of care and observation, sources, and full Tamil neural narration.

## Update your existing Windows project
1. Stop the old server with Ctrl+C. Back up your project folder.
2. Extract this ZIP. Copy the contents of its UzhavanAIR folder into your existing UzhavanAIR folder, replacing source files. Keep your existing .venv, .env and models folders.
3. Run UPDATE_WINDOWS.bat. It installs the new dependencies, migrates the old eSpeak setting, downloads the trained plant classifier and Tamil voice, then loads the models to check them.
4. Run START_WINDOWS.bat. Open http://127.0.0.1:8000 and press Ctrl+F5.
5. Use New case between different plants. Voice transcription replaces existing text unless you select the append checkbox.

For a fresh installation, install Python 3.12.10 (64-bit) with the Python launcher, then run SETUP_WINDOWS.bat. Python 3.11 also works. Python 3.13 can remain installed; the setup selects a supported version. An existing .venv made with Python 3.13 must be renamed before fresh setup.
Internet is required for installation and model downloads. Default inference runs locally after setup.
Allow several GB for models and dependencies. 16 GB RAM is recommended. CPU analysis can take minutes; the first case also loads models.

## What changed
- SigLIP screens image scope; a pretrained MobileNetV2 leaf classifier supplies disease evidence when a custom SigLIP classifier has not been supplied.
- Photo-only cases can select a supported crop and possible condition. Healthy, unclear, conflicting and unsupported photos have separate outcomes.
- Original symptom evidence is preserved throughout iterative retrieval. Image/text conflicts abstain.
- Plans use condition-specific observation targets and context, with source-backed care distinguished from the app's monitoring schedule.
- Native Tamil MMS narration replaces robotic eSpeak. Every day and all Tamil report sections are narrated. Missing speech weights produce an explicit error.
- Input edits and failed requests clear the previous report and audio; voice text does not silently accumulate across cases.
- Large models are released between stages by default (AIR_LOW_MEMORY=true).

## Coverage and limits
The guidance collection has 22 conditions across tomato, rice, banana, chilli, maize, groundnut and potato.
Default photo classification supports tomato, potato, maize and bell pepper labels (11 disease classes linked to care records, plus healthy-leaf classes). Bell pepper training does not establish performance on local chilli varieties.
Rice, banana and groundnut use symptom text/voice guidance until suitable trained image models are supplied.
A custom compatible models/classifier.npz plus classifier.json uses the existing SigLIP head workflow; see docs/TRAINING.md.

The image score is not field accuracy. Some classifier labels have no approved care record; those cases receive observation and referral guidance.
A possible cause is not a confirmed diagnosis, and the seven-day schedule does not guarantee a cure.
Chemical prescriptions are not generated. Farmer-facing Tamil wording and audio require native-speaker review; disease identification and care require local agronomic validation before deployment.
MMS is CC-BY-NC 4.0. The pretrained plant model lists its license as "other"; review permission before commercial deployment. Model weights are downloaded separately, not distributed here.

A newly generated Tamil voice sample is included in examples/tamil_voice_sample/tamil.wav, alongside its exact Tamil text. Listen to it before your demonstration.

## Verification and research
See docs/REPAIR_TEST_REPORT.md for the checks on this repair. Real-model checks were performed on Linux; native Windows execution and field accuracy are not claimed. Unit tests use a labelled synthetic test waveform and do not establish speech quality.
Run python -m pytest -q after installing requirements-dev.txt.
Run python scripts/doctor.py to load actual weights, or --quick for the plant and Tamil speech models.
Use scripts/smoke_models.py with your image/audio/text to exercise a full case.
Original reviewer, evaluation and notebook audit documents are retained as historical research material. They are not claims of new measured performance.
