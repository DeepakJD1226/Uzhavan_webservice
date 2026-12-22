"""Lazy real-model adapters. Missing weights are reported; predictions are never simulated."""
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


class ModelUnavailable(RuntimeError):
    pass


class Vision:
    def __init__(self, settings, knowledge):
        self.settings, self.kb = settings, knowledge
        self.model = self.processor = None
        self.lock = threading.RLock()
        self.state = "not_loaded"
        self.plant_adapter = None

    def load(self):
        if self.model is not None:
            return
        with self.lock:
            if self.model is not None:
                return
            try:
                from transformers import AutoProcessor, SiglipModel
                import torch
                if self.settings.device == "cpu":
                    torch.set_num_threads(4)
                self.processor = AutoProcessor.from_pretrained(self.settings.siglip_model,
                    local_files_only=self.settings.local_files_only, trust_remote_code=False, use_fast=False)
                self.model = SiglipModel.from_pretrained(self.settings.siglip_model,
                    local_files_only=self.settings.local_files_only, use_safetensors=True,
                    trust_remote_code=False).to(self.settings.device).eval()
                self.state = "ready"
            except Exception as exc:
                self.state = "unavailable"
                raise ModelUnavailable("SigLIP is not ready. Run python scripts/download_models.py --vision.") from exc

    def embedding(self, image):
        import torch
        self.load()
        with self.lock, torch.inference_mode():
            batch = self.processor(images=image, return_tensors="pt").to(self.settings.device)
            features = self.model.get_image_features(**batch)
            if not torch.is_tensor(features):
                features = getattr(features, "pooler_output", None)
            if features is None or features.ndim != 2:
                raise RuntimeError("Unexpected SigLIP feature shape; use the pinned dependencies")
            features = torch.nn.functional.normalize(features.float(), dim=-1)
        return features.cpu().numpy()[0]

    @staticmethod
    def quality(image):
        a = np.asarray(image.resize((128, 128)).convert("L"), dtype=np.float32)
        issues = []
        if min(image.size) < 160:
            issues.append("small_image")
        if a.std() < 8:
            issues.append("little_visible_detail")
        if a.mean() < 15 or a.mean() > 245:
            issues.append("poor_exposure")
        return issues

    def predict(self, path, crop="auto"):
        if (self.settings.models_dir / "classifier.npz").exists() and (self.settings.models_dir / "classifier.json").exists():
            return self.predict_siglip_head(path, crop)
        if self.plant_adapter is None:
            from .plant_vision import PlantVision
            self.plant_adapter = PlantVision(self)
        return self.plant_adapter.predict(path, crop)

    def predict_siglip_head(self, path, crop="auto"):
        import torch
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        issues = self.quality(image)
        if issues:
            return {"mode": "quality_gate", "state": "unclear", "quality_issues": issues,
                "candidates": [], "reliable": False, "top_condition": None}
        self.load()
        records = list(self.kb.conditions.values())
        prompts = [c["visual_prompt"] for c in records]
        prompts += [f"a photo of a healthy {c['name']['en']} plant leaf with no visible disease" for c in self.kb.crops.values()]
        prompts += ["a photograph of a person", "a photograph of machinery or a car",
                    "a photograph of a document with printed text", "a photograph of cooked food",
                    "a photograph of a room without any plants"]
        with self.lock, torch.inference_mode():
            batch = self.processor(images=image, text=prompts, return_tensors="pt",
                padding="max_length", truncation=True).to(self.settings.device)
            logits = self.model(**batch).logits_per_image[0].float().cpu().numpy()
        weights = np.exp(logits-logits.max())
        weights /= weights.sum()
        winner = int(weights.argmax())
        if winner >= len(records):
            return {"mode": "siglip_zero_shot", "state": "healthy_or_out_of_distribution",
                "quality_issues": [], "candidates": [], "reliable": False,
                "top_condition": None, "score_kind": "relative_prompt_weight_not_probability"}
        candidates = [{"condition_id": c["id"], "score": float(weights[i])} for i,c in enumerate(records)]
        candidates.sort(key=lambda c: c["score"], reverse=True)
        result = {"mode": "siglip_zero_shot", "state": "screening_only", "quality_issues": [],
            "candidates": candidates[:5], "reliable": False,
            "top_condition": candidates[0]["condition_id"],
            "score_kind": "relative_prompt_weight_not_probability"}
        head_path = self.settings.models_dir / "classifier.npz"
        metadata_path = self.settings.models_dir / "classifier.json"
        if head_path.exists() and metadata_path.exists():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if meta.get("backbone") != self.settings.siglip_model or not meta.get("l2_normalized"):
                raise ModelUnavailable("Classifier metadata does not match the SigLIP backbone")
            with np.load(head_path, allow_pickle=False) as head:
                coef, intercept, labels = head["coef"], head["intercept"], head["labels"].tolist()
            features = self.embedding(image)
            if coef.ndim != 2 or coef.shape[1] != len(features):
                raise ModelUnavailable("Classifier feature dimensions do not match")
            values = coef @ features + intercept
            if values.shape[0] == 1 and len(labels) == 2:
                values = np.array([0, values[0]])
            if len(values) != len(labels):
                raise ModelUnavailable("Classifier class map does not match its weights")
            temperature = float(meta.get("temperature", 1.0))
            if temperature <= 0:
                raise ModelUnavailable("Invalid classifier temperature")
            values = values / temperature
            p = np.exp(values-values.max()); p /= p.sum()
            order = p.argsort()[::-1]
            trained = [{"condition_id": labels[i], "score": float(p[i])} for i in order[:5]]
            top = trained[0]
            cid = top["condition_id"]
            known = cid in self.kb.conditions
            threshold = float(meta.get("accept_threshold", .8))
            agrees = result["top_condition"] == cid
            margin_ok = len(order) > 1 and top["score"] - float(p[order[1]]) >= .15
            eligible = top["score"] >= threshold and margin_ok
            allowed_crop = known and crop in ("auto", self.kb.conditions[cid]["crop"])
            state = "preliminary_classifier"
            detected_crop = self.kb.conditions[cid]["crop"] if known else (
                cid.removeprefix("healthy_") if cid.startswith("healthy_") else None)
            reliable = False
            if eligible:
                if cid.startswith("healthy_"):
                    state = "no_visible_disease"
                elif known and not allowed_crop:
                    state = "crop_conflict"
                elif known and allowed_crop and agrees:
                    state = "possible_match"
                    reliable = True
            result.update(mode="siglip_linear_head", state=state,
                candidates=[r for r in trained if r["condition_id"] in self.kb.conditions],
                top_condition=cid,
                detected_crop=detected_crop,
                reliable=reliable,
                score_kind="classifier_score_not_field_accuracy",
                calibration=meta.get("calibration", "not_calibrated"))
        return result


class SpeechRecognition:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.state = "not_loaded"
        self.lock = threading.RLock()

    def load(self):
        if self.model is not None:
            return
        with self.lock:
            if self.model is not None:
                return
            try:
                import onnxruntime
                onnxruntime.disable_telemetry_events()
                from faster_whisper import WhisperModel
                local = self.settings.models_dir / f"whisper-{self.settings.whisper_model}"
                self.model = WhisperModel(str(local) if local.is_dir() else self.settings.whisper_model,
                    device=self.settings.device, compute_type="float16" if self.settings.device == "cuda" else "int8",
                    local_files_only=self.settings.local_files_only, num_workers=1, cpu_threads=4)
                self.state = "ready"
            except Exception as exc:
                self.state = "unavailable"
                raise ModelUnavailable("Whisper is not ready. Run python scripts/download_models.py --speech.") from exc

    def transcribe(self, path, language="auto"):
        try:
            from faster_whisper.audio import decode_audio
        except ImportError as exc:
            raise ModelUnavailable("Install requirements-models.txt to enable voice input") from exc
        try:
            samples = decode_audio(str(path), sampling_rate=16000)
        except Exception as exc:
            raise ValueError("The audio could not be decoded. Upload WAV, MP3, M4A, OGG or WebM.") from exc
        duration = len(samples)/16000
        if duration > self.settings.max_audio_seconds:
            raise ValueError(f"Audio must be at most {self.settings.max_audio_seconds} seconds")
        if duration < .4 or not np.isfinite(samples).all() or np.sqrt(np.mean(samples**2)) < .002:
            raise ValueError("No clear speech detected. Please record closer to the microphone.")
        self.load()
        with self.lock:
            segments, info = self.model.transcribe(samples, language=None if language == "auto" else language,
                task="transcribe", beam_size=5, vad_filter=True, condition_on_previous_text=False,
                vad_parameters={"min_silence_duration_ms": 500})
            parts = [s.text.strip() for s in segments if s.no_speech_prob < .7 and s.avg_logprob > -1.5]
        text = " ".join(parts).strip()
        if not text:
            raise ValueError("No reliable speech transcript. Try a clearer recording or type the symptoms.")
        if info.language not in ("ta", "en"):
            raise ValueError("This app supports Tamil and English speech; choose the recording language and retry.")
        return {"text": text, "language": info.language,
            "language_score": float(info.language_probability), "duration_seconds": round(duration, 2),
            "review_required": True, "engine": "faster-whisper/"+self.settings.whisper_model}
