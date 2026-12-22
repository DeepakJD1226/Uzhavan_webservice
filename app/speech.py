"""Native Tamil neural narration; no eSpeak or English voice fallback."""
import asyncio
import hashlib
import re
import threading
import unicodedata
import wave
from pathlib import Path

import numpy as np

DIGITS = ("பூஜ்ஜியம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது")


def prepare_tamil(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\d", lambda m: " " + DIGITS[int(m[0])] + " ", text)
    if re.search(r"[A-Za-z]", text) or len(re.findall(r"[\u0b80-\u0bff]", text)) < 10:
        raise ValueError("Tamil narration must contain Tamil script, without English prose.")
    return text.strip()


def split_tamil(text, limit=220):
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?;:])\s+|\n+", text):
        for word in sentence.split():
            if len(word) > limit:
                raise ValueError("An overlong Tamil token cannot be narrated safely")
            if current and len(current) + len(word) + 1 > limit:
                chunks.append(current)
                current = ""
            current = (current + " " + word).strip()
    if current:
        chunks.append(current)
    return chunks


class TamilSpeech:
    def __init__(self, settings):
        self.settings = settings
        self.model = self.tokenizer = None
        self.state = "not_loaded"
        self.lock = threading.RLock()

    def load(self):
        if self.model is not None:
            return
        with self.lock:
            if self.model is not None:
                return
            try:
                import torch
                from transformers import AutoTokenizer, VitsModel
                if self.settings.device == "cpu":
                    torch.set_num_threads(4)
                tokenizer = AutoTokenizer.from_pretrained(self.settings.tamil_tts_model,
                    local_files_only=self.settings.local_files_only, trust_remote_code=False)
                if tokenizer.language != "tam" or tokenizer.is_uroman:
                    raise ValueError("The configured tokenizer is not native Tamil MMS")
                model = VitsModel.from_pretrained(self.settings.tamil_tts_model,
                    local_files_only=self.settings.local_files_only, use_safetensors=True,
                    trust_remote_code=False).to(self.settings.device).eval()
                self.model, self.tokenizer = model, tokenizer
                self.state = "ready"
            except Exception as exc:
                self.state = "unavailable"
                raise RuntimeError("Tamil neural audio is unavailable. Run UPDATE_WINDOWS.bat, or python scripts/download_models.py --tts, then restart.") from exc

    def neural_wav(self, text, path):
        import torch
        self.load()
        chunks = split_tamil(text)
        audio = []
        rate = int(self.model.config.sampling_rate)
        devices = [torch.cuda.current_device()] if self.settings.device == "cuda" else []
        with self.lock, torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(2026)
            for chunk in chunks:
                inputs = self.tokenizer(chunk, return_tensors="pt").to(self.settings.device)
                values = self.model(**inputs).waveform[0].float().cpu().numpy()
                if values.size < rate // 10 or not np.isfinite(values).all() or np.max(np.abs(values)) < .001:
                    raise RuntimeError("Tamil narration produced an empty or invalid speech segment")
                audio.append((np.clip(values, -1, 1) * 32767).astype("<i2"))
                audio.append(np.zeros(int(rate * .22), dtype="<i2"))
        samples = np.concatenate(audio)
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(samples.tobytes())
        return len(samples) / rate, len(chunks)

    def make(self, text, directory):
        text = prepare_tamil(text)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "narration_ta.txt").write_text(text, encoding="utf-8")
        meta = {"language": "ta", "scope": "complete_advice_and_seven_days",
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        if self.settings.tts_provider == "edge":
            if not self.settings.edge_voice.startswith("ta-IN-"):
                raise ValueError("Edge speech must use a ta-IN Tamil voice")
            try:
                import edge_tts
                path = directory / "tamil.mp3"
                async def render():
                    await asyncio.wait_for(edge_tts.Communicate(text, self.settings.edge_voice).save(str(path)), timeout=60)
                asyncio.run(render())
                if not path.exists() or path.stat().st_size < 500:
                    raise RuntimeError("Empty Tamil neural audio")
                return {**meta, "filename": path.name, "engine": "edge-tts", "model": self.settings.edge_voice, "fallback": False}
            except Exception:
                pass  # Offline fallback is the Tamil neural model, never eSpeak.
        path = directory / "tamil.wav"
        duration, segments = self.neural_wav(text, path)
        return {**meta, "filename": path.name, "engine": "mms-tam", "model": self.settings.tamil_tts_model,
                "duration_seconds": round(duration, 2), "segments": segments,
                "fallback": self.settings.tts_provider == "edge"}
