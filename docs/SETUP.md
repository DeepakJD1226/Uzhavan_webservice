# Setup and update
Follow the Windows instructions in ../README.md.
Linux: Python 3.11 or 3.12, then bash setup.sh and bash start.sh.
The supported dependency set is pinned in requirements-models.txt. Setup checks each command and stops on failure.

If a model is missing:
    .venv\\Scripts\\python.exe scripts\\download_models.py --all
    .venv\\Scripts\\python.exe scripts\\doctor.py

Selective download switches: --vision (SigLIP), --plant (leaf classifier), --speech (Whisper), --retrieval (BGE-M3), --llm (Qwen), --tts (Tamil MMS).
The updater downloads --plant and --tts; it retains existing older model caches.
If doctor reports an older model missing, use --all as above.
Doctor loads actual weights; checking a config.json file alone is insufficient.
The default TTS requires the native Tamil tokenizer (language tam, no romanisation).
Legacy AIR_TTS_PROVIDER=espeak is migrated to mms. No eSpeak fallback is used.
Optional AIR_TTS_PROVIDER=edge sends Tamil narration to Microsoft's online speech service; only ta-IN voices are accepted and failures fall back to local MMS.
Keep AIR_LOW_MEMORY=true for ordinary CPU machines.
For shared hosting, set AIR_API_KEY and configure HTTPS. Reports expire after AIR_RETENTION_HOURS (default 24).
