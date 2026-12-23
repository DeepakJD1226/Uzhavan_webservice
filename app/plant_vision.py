"""Supervised leaf classifier with a separate SigLIP scope screen.

Scores are uncalibrated model scores. PlantVillage performance is not field
accuracy; ambiguous, conflicting, unknown and unsupported cases abstain.
"""
import numpy as np
from PIL import Image, ImageOps
from .models import ModelUnavailable

# Exact labels from the pretrained model's config, never assumed numeric order.
LABELS = {
    "Tomato with Bacterial Spot": ("tomato_bacterial_spot", "tomato", "தக்காளி பாக்டீரியா இலைப்புள்ளி"),
    "Tomato with Early Blight": ("tomato_early_blight", "tomato", "தக்காளி முன்பருவ இலைக்கருகல்"),
    "Tomato with Late Blight": ("tomato_late_blight", "tomato", "தக்காளி பின்பருவ இலைக்கருகல்"),
    "Tomato with Leaf Mold": ("tomato_leaf_mold", "tomato", "தக்காளி இலைப் பூஞ்சை நோய்"),
    "Tomato with Septoria Leaf Spot": ("tomato_septoria", "tomato", "தக்காளி செப்டோரியா இலைப்புள்ளி"),
    "Tomato with Spider Mites or Two-spotted Spider Mite": ("tomato_spider_mites", "tomato", "தக்காளியில் சிலந்திப் பேன் தாக்குதல்"),
    "Tomato with Target Spot": ("tomato_target_spot", "tomato", "தக்காளி இலக்கு வடிவ இலைப்புள்ளி"),
    "Tomato Yellow Leaf Curl Virus": ("tomato_leaf_curl", "tomato", "தக்காளி இலைச்சுருட்டு நோய்"),
    "Tomato Mosaic Virus": ("tomato_mosaic", "tomato", "தக்காளி தேமல் நோய்"),
    "Healthy Tomato Plant": ("healthy_tomato", "tomato", "தக்காளி இலையில் தெளிவான நோய் அறிகுறி தெரியவில்லை"),
    "Potato with Early Blight": ("potato_early_blight", "potato", "உருளைக்கிழங்கு முன்பருவ இலைக்கருகல்"),
    "Potato with Late Blight": ("potato_late_blight", "potato", "உருளைக்கிழங்கு பின்பருவ இலைக்கருகல்"),
    "Healthy Potato Plant": ("healthy_potato", "potato", "உருளைக்கிழங்கு இலையில் தெளிவான நோய் அறிகுறி தெரியவில்லை"),
    "Bell Pepper with Bacterial Spot": ("chilli_bacterial_spot", "chilli", "குடைமிளகாய் பாக்டீரியா இலைப்புள்ளி"),
    "Healthy Bell Pepper Plant": ("healthy_chilli", "chilli", "குடைமிளகாய் இலையில் தெளிவான நோய் அறிகுறி தெரியவில்லை"),
    "Corn (Maize) with Common Rust": ("maize_common_rust", "maize", "மக்காச்சோளத் துருநோய்"),
    "Corn (Maize) with Northern Leaf Blight": ("maize_leaf_blight", "maize", "மக்காச்சோள இலைக்கருகல்"),
    "Corn (Maize) with Cercospora and Gray Leaf Spot": ("maize_gray_spot", "maize", "மக்காச்சோள சாம்பல் இலைப்புள்ளி"),
    "Healthy Corn (Maize) Plant": ("healthy_maize", "maize", "மக்காச்சோள இலையில் தெளிவான நோய் அறிகுறி தெரியவில்லை"),
}
IMAGE_CROPS = {"tomato", "potato", "chilli", "maize"}
SIGLIP_CROPS = {"banana", "rice", "groundnut"}
SCOPE_PROMPTS = [
    "a close-up photograph of a crop plant leaf with disease spots",
    "a close-up photograph of a healthy green plant leaf",
    "a photograph of crop leaves in a field",
    "a photograph of a printed document or screenshot with text",
    "a photograph of a person",
    "a photograph of a car or machinery",
    "a photograph of an indoor room without plants",
    "a close-up photograph of a flower and an insect",
]


class PlantVision:
    def __init__(self, parent):
        self.parent = parent
        self.settings, self.kb = parent.settings, parent.kb
        self.model = self.processor = None
        self.state = "not_loaded"
        self._scope_text_features = None

    def load(self):
        if self.model is not None:
            return
        with self.parent.lock:
            if self.model is not None:
                return
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                processor = AutoImageProcessor.from_pretrained(self.settings.plant_model,
                    local_files_only=self.settings.local_files_only, trust_remote_code=False, use_fast=False)
                model = AutoModelForImageClassification.from_pretrained(self.settings.plant_model,
                    local_files_only=self.settings.local_files_only, trust_remote_code=False,
                    weights_only=True).to(self.settings.device).eval()
                if len(model.config.id2label) != 38 or not set(LABELS) <= set(model.config.id2label.values()):
                    raise ValueError("Unexpected plant classifier label map")
                self.model, self.processor = model, processor
                self.state = "ready"
            except Exception as exc:
                self.state = "unavailable"
                raise ModelUnavailable("Plant image model is not ready. Run UPDATE_WINDOWS.bat or python scripts/download_models.py --plant --vision.") from exc

    def scope(self, image):
        import torch
        self.parent.load()
        with self.parent.lock, torch.inference_mode():
            if self._scope_text_features is None:
                text_inputs = self.parent.processor(text=SCOPE_PROMPTS, padding="max_length",
                    truncation=True, return_tensors="pt").to(self.settings.device)
                tf = self.parent.model.get_text_features(**text_inputs)
                if not torch.is_tensor(tf):
                    tf = getattr(tf, "pooler_output", tf)
                self._scope_text_features = torch.nn.functional.normalize(tf.float(), dim=-1)
            img_inputs = self.parent.processor(images=image, return_tensors="pt").to(self.settings.device)
            imf = self.parent.model.get_image_features(**img_inputs)
            if not torch.is_tensor(imf):
                imf = getattr(imf, "pooler_output", imf)
            imf = torch.nn.functional.normalize(imf.float(), dim=-1)
            scale = self.parent.model.logit_scale.exp()
            bias = getattr(self.parent.model, "logit_bias", 0.0)
            logits = (imf @ self._scope_text_features.T) * scale + bias
            scores = torch.softmax(logits[0].float(), dim=0).cpu().numpy()
        return {"leaf_like": bool(int(scores.argmax()) < 3 and float(scores[:3].sum()) >= .5),
                "relative_leaf_weight": round(float(scores[:3].sum()), 4),
                "best_prompt": SCOPE_PROMPTS[int(scores.argmax())],
                "score_kind": "relative_prompt_weight_not_probability"}

    def predict_crop_siglip(self, image, crop, screen):
        import torch
        self.parent.load()
        if crop in IMAGE_CROPS | SIGLIP_CROPS:
            crops_to_check = [crop]
        else:
            crops_to_check = sorted(IMAGE_CROPS | SIGLIP_CROPS)
        records = [c for c in self.kb.conditions.values() if c["crop"] in crops_to_check]
        prompts = [c["visual_prompt"] for c in records]
        healthy_prompts = [
            (cid, f"a close-up photograph of a healthy {self.kb.crops[cid]['name']['en'].split(' / ')[0]} plant leaf with no visible disease")
            for cid in crops_to_check
        ]
        all_prompts = prompts + [hp[1] for hp in healthy_prompts]
        with self.parent.lock, torch.inference_mode():
            batch = self.parent.processor(images=image, text=all_prompts, padding="max_length",
                truncation=True, return_tensors="pt").to(self.settings.device)
            logits = self.parent.model(**batch).logits_per_image[0].float()
            scores = torch.softmax(logits, dim=0).cpu().numpy()
        order = np.argsort(scores)[::-1]
        best_idx = int(order[0])
        best_score = float(scores[best_idx])
        margin = best_score - float(scores[order[1]]) if len(order) > 1 else best_score
        candidates = [
            {"condition_id": records[int(i)]["id"], "score": float(scores[int(i)])}
            for i in order if int(i) < len(records)
        ][:5]
        if best_idx >= len(records):
            h_crop = healthy_prompts[best_idx - len(records)][0]
            return {
                "mode": "siglip_crop_vision", "state": "no_visible_disease" if best_score >= 0.30 else "low_evidence",
                "quality_issues": [], "reliable": False, "classification_supported": best_score >= 0.30,
                "top_condition": None, "detected_crop": h_crop,
                "score": best_score, "margin": margin,
                "score_kind": "relative_prompt_weight_not_probability",
                "scope_screen": screen, "candidates": candidates,
            }
        winner = records[best_idx]
        min_score = 0.20 if len(all_prompts) > 8 else 0.32
        reliable = bool(best_score >= min_score and margin >= 0.015)
        return {
            "mode": "siglip_crop_vision",
            "state": "possible_match" if reliable else "low_evidence",
            "quality_issues": [], "reliable": reliable,
            "classification_supported": reliable or bool(candidates),
            "top_condition": winner["id"], "detected_crop": winner["crop"],
            "predicted_label": winner["name"],
            "score": best_score, "margin": margin,
            "score_kind": "relative_prompt_weight_not_probability",
            "calibration": "zero_shot_siglip_not_field_validated",
            "model": self.settings.siglip_model,
            "scope_screen": screen, "candidates": candidates,
        }

    def classify_scores(self, scores, crop, scope=None):
        scores = np.asarray(scores)
        order = np.argsort(scores)[::-1]
        label = self.model.config.id2label[int(order[0])]
        mapped = LABELS.get(label)
        score = float(scores[order[0]])
        margin = score - float(scores[order[1]])
        eligible = score >= self.settings.plant_min_score and margin >= self.settings.plant_min_margin
        condition, detected, tamil = mapped if mapped else (None, None, "படம் ஆதரிக்கப்படாத பயிர் வகையைச் சுட்டுகிறது")
        result = {
            "mode": "siglip_scope_and_supervised_plant", "state": "low_evidence",
            "quality_issues": [], "reliable": False, "classification_supported": bool(eligible),
            "top_condition": condition, "detected_crop": detected,
            "predicted_label": {"en": label, "ta": tamil},
            "score": score, "margin": margin,
            "score_kind": "classifier_score_not_field_accuracy",
            "calibration": "development_thresholds_not_field_calibrated",
            "model": self.settings.plant_model, "scope_screen": scope,
            "candidates": [], "raw_top": [
                {"label": self.model.config.id2label[int(i)], "score": float(scores[i])}
                for i in order[:3]],
        }
        result["candidates"] = [
            {"condition_id": LABELS[self.model.config.id2label[int(i)]][0], "score": float(scores[i])}
            for i in order[:5] if self.model.config.id2label[int(i)] in LABELS
            and LABELS[self.model.config.id2label[int(i)]][0] in self.kb.conditions]
        if not eligible:
            return result
        if not mapped:
            result["state"] = "unsupported_crop"
        elif crop != "auto" and crop != detected:
            result["state"] = "crop_conflict"
        elif condition.startswith("healthy_"):
            result["state"] = "no_visible_disease"
        elif condition not in self.kb.conditions:
            result["state"] = "outside_guidance"
        else:
            result.update(state="possible_match", reliable=True)
        return result

    def predict(self, path, crop="auto"):
        import torch
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        base = {"mode": "siglip_scope_and_supervised_plant", "candidates": [], "reliable": False, "top_condition": None}
        issues = self.parent.quality(image)
        if issues:
            return {**base, "state": "unclear", "quality_issues": issues}
        if crop not in IMAGE_CROPS | SIGLIP_CROPS | {"auto"}:
            return {**base, "state": "crop_not_in_image_model", "quality_issues": []}
        screen = self.scope(image)
        if not screen["leaf_like"]:
            return {**base, "state": "not_leaf", "scope_screen": screen, "quality_issues": []}
        if crop in SIGLIP_CROPS:
            return self.predict_crop_siglip(image, crop, screen)
        self.load()
        with self.parent.lock, torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt").to(self.settings.device)
            scores = torch.softmax(self.model(**inputs).logits[0].float(), dim=0).cpu().numpy()
        res = self.classify_scores(scores, crop, screen)
        if res["state"] in ("low_evidence", "unsupported_crop"):
            siglip_res = self.predict_crop_siglip(image, crop, screen)
            if siglip_res["state"] != "low_evidence" or siglip_res["candidates"]:
                return siglip_res
        return res
