# Free Hosting & Deployment Guide for UzhavanAIR 2.0

Because `UzhavanAIR 2.0` runs multiple neural models (`SigLIP`, `MobileNetV2`, `Whisper-Small`, `BGE-M3`, `Qwen2.5-0.5B`, and `MMS-TTS-Tamil`), RAM requirements differ significantly across free platforms:

| Platform | Free Tier Specs | Best Mode | Compatibility |
|---|---|---|---|
| **Hugging Face Spaces (Docker)** | **16 GB RAM, 2 vCPU, 50 GB disk (Free)** | **Full AI** (all 6 models) | **Best match** — fits full multimodal pipeline |
| **Render (Free Web Service)** | 512 MB RAM, 0.1 CPU | **Lite Mode** (`render.yaml`) | Runs BM25 + 22-condition bilingual KB + `edge-tts` Tamil audio (~120 MB RAM); full PyTorch models will OOM on 512 MB |
| **Railway** | One-time $5 trial credit (~30 days), then $5/mo Hobby | Full AI (with >=4–8 GB RAM) or Lite Mode | Works via `Dockerfile` (`$PORT` auto-detected) |

---

## Option 1: Full Multimodal AI for Free on Hugging Face Spaces (Recommended)
1. Go to https://huggingface.co/new-space and choose **Docker** (Blank) with **CPU basic · 2 vCPU · 16 GB · FREE**.
2. Push or link your GitHub repository (`https://github.com/DeepakJD1226/Uzhavan_webservice`).
3. In the Space **Settings → Variables and secrets**, set:
   - `PORT` = `7860`
   - `AIR_LOCAL_FILES_ONLY` = `false` (allows downloading the HuggingFace models on first startup)
   - `AIR_LOW_MEMORY` = `false` (keeps models warm in the 16 GB RAM Space for fast responses)
   - `AIR_LLM_PROVIDER` = `transformers`
   - `AIR_TTS_PROVIDER` = `mms`
   - `AIR_DENSE_ENABLED` = `true`
4. Wait for the Docker build & first startup model download; your live app will open on the Space URL.

---

## Option 2: Lightweight Mode for Free on Render (512 MB RAM)
`render.yaml` is already configured in the repo root for Render's 512 MB Free tier (`BM25` + bilingual symptom/crop gating + `edge-tts` Tamil voice, ~120 MB RAM):
1. Sign in at https://render.com and click **New → Blueprint** (or **New → Web Service**).
2. Connect `DeepakJD1226/Uzhavan_webservice` (`main` branch).
3. Render automatically reads `render.yaml` (`pip install -r requirements-lite.txt` and `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
4. Note: Leaf image classification and Whisper voice input require the heavier PyTorch models (use Option 1 on Hugging Face Spaces if you need photo + Whisper voice on a free tier).

---

## Option 3: Railway
1. Sign in at https://railway.app → **New Project → Deploy from GitHub repo** → select `DeepakJD1226/Uzhavan_webservice`.
2. Railway detects `Dockerfile` automatically and injects `$PORT`.
3. Set `AIR_LOCAL_FILES_ONLY=false` in Railway Variables (and use `AIR_LOW_MEMORY=true` if allocated < 8 GB RAM).

