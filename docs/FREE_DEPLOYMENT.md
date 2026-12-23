# Free Hosting & Deployment Guide for UzhavanAIR 2.0

| Platform | Free Tier Specs | What Runs | Setup |
|---|---|---|---|
| **Hugging Face Spaces (Gradio SDK — Free)** | **16 GB RAM, 2 vCPU, 50 GB disk ($0)** | **Full AI** (image + Whisper voice + BGE-M3 + Qwen + MMS-TTS) | Uses `hf_app.py` + `requirements.txt` (no Docker needed) |
| **Render (Free Web Service)** | 512 MB RAM, 0.1 CPU ($0) | **Lite Mode** (`BM25` + 22-condition bilingual KB + `edge-tts`) | Uses `render.yaml` + `requirements-lite.txt` (no Docker needed) |

---

## Option 1: Full Multimodal AI for Free on Hugging Face Spaces (Gradio SDK)
1. Go to https://huggingface.co/new-space.
2. Choose **Gradio** → **Blank** (Free **CPU basic · 2 vCPU · 16 GB**).
3. Push your GitHub repository (`https://github.com/DeepakJD1226/Uzhavan_webservice`) to the Space:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<SPACE_NAME>
   git push hf main
   ```
4. Hugging Face reads `README.md` (`sdk: gradio`, `app_file: hf_app.py`), installs `requirements.txt`, and launches the full PWA app on port `7860`.
5. Open `https://<YOUR_HF_USERNAME>-<SPACE_NAME>.hf.space` on mobile or laptop and tap **Add to Home Screen / Install App**.

---

## Option 2: Instant Free Web Demo on Render (512 MB RAM, Lite Mode)
1. Go to https://render.com → **New → Blueprint** → connect `DeepakJD1226/Uzhavan_webservice` (`main`).
2. Render uses `render.yaml` (`pip install -r requirements-lite.txt` and `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
3. Runs symptom text + 7-day plan + Tamil Edge-TTS audio within 512 MB RAM.
