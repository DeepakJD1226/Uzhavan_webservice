import json
import time
import uuid
from datetime import datetime, timezone
from .models import Vision, SpeechRecognition, ModelUnavailable
from .retrieval import Knowledge, Retriever
from .llm import GroundedPlanner
from .planning import make_advice, narration
from .speech import TamilSpeech


class Assistant:
    def __init__(self, settings):
        self.settings = settings
        settings.prepare()
        self.kb = Knowledge(settings.knowledge_file)
        self.retriever = Retriever(self.kb, settings)
        self.vision = Vision(settings, self.kb)
        self.asr = SpeechRecognition(settings)
        self.planner = GroundedPlanner(settings, self.kb)
        self.tts = TamilSpeech(settings)

    @staticmethod
    def _available_ram_mb():
        import sys
        if sys.platform == "win32":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullAvailPhys / (1024 * 1024)
        elif sys.platform.startswith("linux"):
            try:
                for line in open("/proc/meminfo", encoding="utf-8"):
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024
            except OSError:
                pass
        return None

    def release_models(self):
        """Stage large models sequentially only when memory is constrained."""
        if not self.settings.low_memory:
            return
        avail = self._available_ram_mb()
        if avail is not None and avail >= 4096:
            return
        self.vision.model = self.vision.processor = None
        if self.vision.state == "ready":
            self.vision.state = "not_loaded"
        if self.vision.plant_adapter:
            self.vision.plant_adapter.model = self.vision.plant_adapter.processor = None
            self.vision.plant_adapter.state = "not_loaded"
        self.retriever.encoder = None
        if self.retriever.dense_state == "ready":
            self.retriever.dense_state = "not_loaded"
        self.planner.model = self.planner.tokenizer = None
        self.asr.model = None
        if self.asr.state == "ready":
            self.asr.state = "not_loaded"
        import gc
        gc.collect()
        import sys
        if sys.platform.startswith("linux"):
            import ctypes
            try:
                trim = ctypes.CDLL(None).malloc_trim
                trim.argtypes = [ctypes.c_size_t]
                trim.restype = ctypes.c_int
                trim(0)
            except AttributeError:
                pass
        if self.settings.device == "cuda":
            import torch
            torch.cuda.empty_cache()

    def analyze(self, request, image_path=None, audio_path=None):
        started = time.perf_counter()
        times, warnings = {}, []
        text = request.text.strip()
        transcript = None
        if audio_path:
            t = time.perf_counter()
            transcript = self.asr.transcribe(audio_path, request.language)
            text = (text + "\n" + transcript["text"]).strip()
            times["asr"] = time.perf_counter()-t
            self.release_models()
            warnings.append({"en": "Voice recognition may mishear crop names. Check the transcript and run again if necessary.",
                "ta": "குரல் பதிவில் பயிர்ப் பெயர்கள் தவறாகப் புரியலாம். உரையைச் சரிபார்த்து, தேவைப்பட்டால் திருத்தி மீண்டும் இயக்குங்கள்."})
        detected_crop = self.kb.detect_crop(text)
        crop = detected_crop if request.crop == "auto" else request.crop
        if crop != "auto" and crop not in self.kb.crops:
            raise ValueError("Unsupported crop selection")
        conflict = bool(request.crop != "auto" and detected_crop != "auto" and detected_crop != request.crop)
        vision = None
        if image_path:
            t = time.perf_counter()
            try:
                vision = self.vision.predict(image_path, crop)
            except (ModelUnavailable, ImportError) as exc:
                if not text:
                    raise ModelUnavailable(str(exc)) from exc
                vision = {"state": "unavailable", "candidates": [], "reliable": False, "message": str(exc)}
                warnings.append({"en": "The photo could not be analysed because the image model is unavailable. This result uses text only.",
                    "ta": "பட மாதிரி கிடைக்காததால் படத்தை ஆய்வு செய்ய முடியவில்லை. இந்த முடிவு உரையை மட்டும் பயன்படுத்துகிறது."})
            times["vision"] = time.perf_counter()-t
            self.release_models()
            top = self.kb.conditions.get(vision.get("top_condition"))
            visual_crop = vision.get("detected_crop") or (top or {}).get("crop")
            supported = vision.get("classification_supported") or vision.get("reliable")
            if crop == "auto" and supported and visual_crop in self.kb.crops:
                crop = visual_crop
            if supported and crop != "auto" and visual_crop and visual_crop != crop:
                conflict = True
            if vision.get("mode") == "siglip_scope_and_supervised_plant":
                warnings.append({"en": "This leaf classifier was trained on PlantVillage images. Its scores are not validated accuracy for Tamil Nadu fields; confirm distinguishing signs.",
                    "ta": "இந்த இலை மாதிரி ஆய்வுத் தொகுப்புப் படங்களில் பயிற்சி பெற்றது. அதன் மதிப்பெண் தமிழ்நாட்டு வயல்களில் சரிபார்த்த துல்லியம் அல்ல; முக்கிய அறிகுறிகளை உறுதி செய்யுங்கள்."})
                if crop == "chilli":
                    warnings.append({"en": "The photo model uses bell pepper training images; local chilli varieties need additional validation.",
                        "ta": "பட மாதிரி குடைமிளகாய் படங்களில் பயிற்சி பெற்றது; உள்ளூர் மிளகாய் வகைகளுக்குக் கூடுதல் சரிபார்ப்பு தேவை."})
            elif vision.get("mode") == "siglip_crop_vision":
                warnings.append({"en": "This photo was screened using SigLIP visual-symptom matching for this crop; confirm the distinguishing signs before acting.",
                    "ta": "இந்தப் படம் பயிர் அறிகுறி ஒப்பீட்டு மாதிரி மூலம் ஆய்வு செய்யப்பட்டது; நடவடிக்கை எடுக்கும் முன் முக்கிய அறிகுறிகளை உறுதி செய்யுங்கள்."})
            if vision.get("quality_issues"):
                warnings.append({"en": "The photo has too little detail. Retake a sharp, well-lit close-up.",
                    "ta": "படத்தில் போதிய விவரம் இல்லை. நல்ல வெளிச்சத்தில் தெளிவான நெருக்கப் படத்தை மீண்டும் எடுங்கள்."})
        t = time.perf_counter()
        retrieval = self.retriever.retrieve(text, crop, vision)
        if crop == "auto" and retrieval.get("resolved_crop", "auto") != "auto":
            crop = retrieval["resolved_crop"]
        times["retrieval"] = time.perf_counter()-t
        self.release_models()
        if conflict:
            retrieval["accepted"] = False
        if image_path and not text and not (vision or {}).get("reliable"):
            retrieval["accepted"] = False
        if retrieval["dense_state"] == "unavailable":
            warnings.append({"en": "Semantic retrieval is unavailable; this result uses bilingual keyword evidence matching.",
                "ta": "பொருள்சார் தேடல் கிடைக்காததால், இந்த முடிவு இருமொழிச் சொற்களின் பொருத்தத்தைப் பயன்படுத்துகிறது."})
        t = time.perf_counter()
        selected, generation_mode = self.planner.select(text, crop, retrieval,
            {"district": request.district, "growth_stage": request.growth_stage,
             "days_affected": request.days_affected, "rapid_spread": request.rapid_spread})
        times["llm"] = time.perf_counter()-t
        self.release_models()
        if generation_mode.startswith("source_template"):
            warnings.append({"en": "The language model is offline or disabled. The response uses the source-backed bilingual fallback.",
                "ta": "மொழி மாதிரி இணையாததால் அல்லது நிறுத்தப்பட்டதால், ஆதாரமுள்ள இருமொழி மாற்று பதில் பயன்படுத்தப்படுகிறது."})
        c = self.kb.conditions[selected.condition_id] if selected else None
        hits = self.kb.symptom_hits(text)
        urgent = request.rapid_spread or "rapid" in hits or bool(c and c["urgent"])
        reason = "crop_conflict" if conflict else (
            "image_text_conflict" if retrieval.get("decision_reason") == "image_text_conflict" else None)
        candidate_rows = [r for r in retrieval["candidates"] if r["symptom_hits"] or r["named"]]
        if not candidate_rows and image_path and (vision or {}).get("candidates"):
            candidate_rows = [
                {"condition_id": vc["condition_id"]}
                for vc in vision["candidates"]
                if vc.get("condition_id") in self.kb.conditions
            ]
        if not c and not reason and image_path:
            reason = (vision or {}).get("state")
            if reason == "no_visible_disease" and hits:
                reason = "image_text_conflict"
            elif reason == "low_evidence" and candidate_rows:
                reason = None
        advice = make_advice(self.kb, c, selected, uncertain=selected is None, urgent=urgent,
            out_of_scope=(crop == "auto" and not image_path), reason=reason, crop=crop,
            candidates=candidate_rows, vision=vision)
        alternatives = [] if c or reason else [
            self.kb.conditions[r["condition_id"]]["name"] for r in candidate_rows][:3]
        ids = c["source_ids"] if c else []
        sources = [self.kb.sources[i] for i in ids]
        case_id = uuid.uuid4().hex
        directory = self.settings.data_dir / "cases" / case_id
        directory.mkdir()
        spoken = narration(advice, warnings, alternatives, bool(sources))
        t = time.perf_counter()
        audio = None
        try:
            audio = self.tts.make(spoken, directory)
        except Exception:
            if self.settings.require_audio:
                import shutil
                shutil.rmtree(directory, ignore_errors=True)
                raise
            warnings.append({"en": "Tamil audio could not be generated. Ask the operator to run the audio health check.",
                "ta": "தமிழ் ஒலி உருவாக்க முடியவில்லை. ஒலி இயக்கச் சோதனையை நடத்தும்படி நிர்வாகியிடம் கூறுங்கள்."})
        times["tts"] = time.perf_counter()-t
        times["total"] = time.perf_counter()-started
        result = {"case_id": case_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "input": {**request.model_dump(), "text": text, "resolved_crop": crop, "transcript": transcript,
                "image_supplied": bool(image_path)},
            "advice": advice.model_dump(), "alternatives": alternatives, "warnings": warnings,
            "sources": sources, "audio": audio, "vision": vision, "retrieval": retrieval,
            "evidence_basis": ("combined_image_and_text" if c and (vision or {}).get("reliable") and hits else
                "trained_image" if c and (vision or {}).get("reliable") else "text_symptoms" if c else "additional_evidence_needed"),
            "decision_reason": reason or retrieval.get("decision_reason"),
            "generation_mode": generation_mode, "timing_seconds": {k:round(v,3) for k,v in times.items()},
            "research_status": "No field accuracy, human bilingual review or agronomic validation is claimed.",
            "schedule_basis": "Application monitoring protocol; not a published seven-day cure regimen."}
        temp = directory / "report.json.tmp"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(directory / "report.json")
        return result
