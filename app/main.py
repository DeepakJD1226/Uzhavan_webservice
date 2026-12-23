import asyncio
import hmac
import importlib.util
import json
import os
import re
import shutil
import tempfile
import threading
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .config import Settings, ROOT
from .schemas import AnalyzeInput
from .service import Assistant
from .models import ModelUnavailable


class TooLarge(Exception):
    pass


class BodyLimit:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        total = 0
        async def limited():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > self.limit:
                raise TooLarge()
            return message
        try:
            await self.app(scope, limited, send)
        except TooLarge:
            await JSONResponse({"detail": "Upload too large / கோப்பு மிகப் பெரியது"}, 413)(scope, receive, send)


def create_app(settings=None):
    s = settings or Settings()
    assistant = Assistant(s)
    busy = threading.BoundedSemaphore(1)
    rate, rate_lock = {}, threading.Lock()
    case_root = s.data_dir / "cases"

    def purge():
        cutoff = time.time() - s.retention_hours*3600
        for item in case_root.iterdir():
            if item.is_dir() and re.fullmatch(r"[0-9a-f]{32}", item.name) and item.stat().st_mtime < cutoff:
                shutil.rmtree(item, ignore_errors=True)

    @asynccontextmanager
    async def lifespan(app):
        purge()
        async def cleanup_loop():
            while True:
                await asyncio.sleep(600)
                await run_in_threadpool(purge)
        task = asyncio.create_task(cleanup_loop())
        yield
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    app = FastAPI(title="Uzhavan AIR", version="2.0.0", lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None)
    app.state.assistant = assistant
    app.add_middleware(BodyLimit, limit=s.max_audio_bytes+s.max_image_bytes+20000)

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not os.getenv("SPACE_ID"):
            response.headers["X-Frame-Options"] = "DENY"
        if request.url.path == "/" or request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def authorize(request: Request):
        if s.api_key and not hmac.compare_digest(request.headers.get("X-API-Key", ""), s.api_key):
            raise HTTPException(401, "Enter the server access key in Settings / அணுகல் விசையை உள்ளிடுங்கள்")

    def throttle(request):
        now = time.monotonic()
        ip = request.client.host if request.client else "local"
        with rate_lock:
            for key in list(rate):
                rate[key] = [t for t in rate[key] if now-t < 60]
                if not rate[key]:
                    del rate[key]
            entries = rate.setdefault(ip, [])
            if len(entries) >= 12:
                raise HTTPException(429, "Please wait a minute before trying again.")
            entries.append(now)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "app/static/index.html")

    @app.get("/sw.js", include_in_schema=False)
    def service_worker():
        return FileResponse(ROOT / "app/static/sw.js", media_type="application/javascript")

    app.mount("/static", StaticFiles(directory=ROOT / "app/static"), name="static")

    @app.get("/api/catalog")
    def catalog():
        return {"crops": list(assistant.kb.crops.values()),
            "topics": len(assistant.kb.conditions), "version": assistant.kb.raw["version"],
            "retention_hours": s.retention_hours, "auth_required": bool(s.api_key)}

    @app.get("/api/health", dependencies=[Depends(authorize)])
    async def health():
        available = False
        model_present = False
        if s.llm_provider == "ollama":
            try:
                async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                    r = await client.get(s.ollama_url.rstrip("/")+"/api/tags")
                    r.raise_for_status()
                    available = True
                    names = {m.get("name", "") for m in r.json().get("models", [])}
                    model_present = s.ollama_model in names
            except Exception:
                pass
        llm_state = "ready" if available and model_present else "not_ready"
        if s.llm_provider == "transformers":
            llm_state = "ready" if assistant.planner.model is not None else "not_loaded"
        elif s.llm_provider == "none":
            llm_state = "disabled"
        return {"status": "ok", "vision": assistant.vision.state,
            "speech": assistant.asr.state, "retrieval": assistant.retriever.dense_state,
            "llm": llm_state,
            "llm_model": s.hf_llm_model if s.llm_provider == "transformers" else s.ollama_model,
            "tamil_tts": assistant.tts.state,
            "tamil_tts_model": s.tamil_tts_model,
            "plant_model": s.plant_model,
            "low_memory": s.low_memory,
            "local_files_only": s.local_files_only,
            "scope": f"{len(assistant.kb.conditions)} topics / {len(assistant.kb.crops)} crops",
            "trained_classifier_present": (s.models_dir/"classifier.npz").exists()}

    async def save_upload(file, directory, kind):
        limit = s.max_image_bytes if kind == "image" else s.max_audio_bytes
        suffix = Path(file.filename or "").suffix.lower()
        if kind == "audio" and suffix not in (".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".webm", ".flac"):
            raise HTTPException(422, "Use WAV, MP3, M4A, OGG, FLAC or WebM audio")
        path = directory / ("image.upload" if kind == "image" else "voice"+suffix)
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"{kind.title()} exceeds the upload limit")
                out.write(chunk)
        if size == 0:
            raise HTTPException(422, "The uploaded file is empty")
        if kind == "image":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as im:
                        if im.format not in ("JPEG", "PNG", "WEBP") or im.width*im.height > 20_000_000:
                            raise ValueError("Unsupported image format or size")
                        im.verify()
                    with Image.open(path) as im:
                        image = ImageOps.exif_transpose(im).convert("RGB")
                        image.thumbnail((2048, 2048))
                        image.save(directory/"image.jpg", quality=95)
                path.unlink()
                path = directory/"image.jpg"
            except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError,
                    Image.DecompressionBombWarning) as exc:
                raise HTTPException(422, "Upload a valid JPEG, PNG or WebP photo under 20 megapixels") from exc
        return path

    @app.post("/api/transcribe", dependencies=[Depends(authorize)])
    async def transcribe(request: Request):
        throttle(request)
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "A model is busy. Please try again shortly.")
        try:
            async with request.form() as form:
                audio = form.get("audio")
                language = form.get("language", "auto")
                if not hasattr(audio, "read") or language not in ("auto", "ta", "en"):
                    raise HTTPException(422, "Provide an audio file and a valid language")
                with tempfile.TemporaryDirectory(dir=s.data_dir/"tmp") as directory:
                    path = await save_upload(audio, Path(directory), "audio")
                    return await run_in_threadpool(assistant.asr.transcribe, path, language)
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            assistant.release_models()
            busy.release()

    @app.post("/api/analyze", dependencies=[Depends(authorize)])
    async def analyze(request: Request):
        throttle(request)
        if not busy.acquire(blocking=False):
            raise HTTPException(429, "A case is being analysed. Please try again shortly.")
        try:
            async with request.form() as form:
                fields = {k:form[k] for k in AnalyzeInput.model_fields if k in form and form[k] != ""}
                data = AnalyzeInput(**fields)
                image_file, audio_file = form.get("image"), form.get("audio")
                if not data.text.strip() and not hasattr(image_file, "read") and not hasattr(audio_file, "read"):
                    raise HTTPException(422, "Add a photo, symptom text or voice recording / உள்ளீடு தேவை")
                with tempfile.TemporaryDirectory(dir=s.data_dir/"tmp") as directory:
                    folder = Path(directory)
                    image_path = await save_upload(image_file, folder, "image") if hasattr(image_file, "read") else None
                    audio_path = await save_upload(audio_file, folder, "audio") if hasattr(audio_file, "read") else None
                    return await run_in_threadpool(assistant.analyze, data, image_path, audio_path)
        except ValidationError as exc:
            raise HTTPException(422, "Check input values: symptom text ≤2500 characters; days affected 0–365.") from exc
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        finally:
            assistant.release_models()
            busy.release()

    def case_dir(case_id):
        if not re.fullmatch(r"[0-9a-f]{32}", case_id):
            raise HTTPException(404, "Report not found")
        directory = case_root/case_id
        if not directory.is_dir() or directory.stat().st_mtime < time.time()-s.retention_hours*3600:
            raise HTTPException(404, "Report not found or expired")
        return directory

    @app.get("/api/cases/{case_id}/{filename}", dependencies=[Depends(authorize)])
    def get_file(case_id: str, filename: str):
        if filename not in ("tamil.wav", "tamil.mp3", "report.json", "narration_ta.txt"):
            raise HTTPException(404, "File not found")
        path = case_dir(case_id)/filename
        if not path.is_file():
            raise HTTPException(404, "File not found")
        types = {".wav":"audio/wav", ".mp3":"audio/mpeg", ".json":"application/json", ".txt":"text/plain; charset=utf-8"}
        return FileResponse(path, media_type=types[path.suffix], filename=filename)

    @app.delete("/api/cases/{case_id}", dependencies=[Depends(authorize)])
    def delete(case_id: str):
        shutil.rmtree(case_dir(case_id))
        return {"deleted": True}

    return app


app = create_app()
