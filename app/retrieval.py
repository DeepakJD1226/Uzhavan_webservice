"""Adaptive iterative retrieval; acceptance is always checked against original input.

Scores are heuristics, never probabilities. Reformulations cannot create new
symptom evidence. Crop filtering stays active through every retry.
"""
import hashlib
import json
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


def norm(text):
    return unicodedata.normalize("NFC", text).casefold()


def tokens(text):
    # Python's \w does not retain all Tamil vowel marks. Tokenise on whitespace
    # and punctuation instead, preserving complete Tamil grapheme sequences.
    return [t for t in re.split(r"[\s,.;:!?/()\[\]{}\"\-]+", norm(text)) if t]


def affirmative(text, phrase):
    text, phrase = norm(text), norm(phrase)
    for match in re.finditer(re.escape(phrase), text):
        # Do not let 'rice' match 'price', etc. Tamil aliases can take suffixes.
        if phrase.isascii():
            if match.start() and text[match.start()-1].isalnum():
                continue
            tail = re.match(r"[a-z]*", text[match.end():])[0]
            if tail not in ("", "s", "es", "ed", "ing"):
                continue
        before = text[max(0, match.start()-40):match.start()]
        after = text[match.end():match.end()+35]
        before = re.split(r"[.!?;\n]|\bbut\b|ஆனால்", before)[-1]
        after = re.split(r"[.!?;\n]|\bbut\b|ஆனால்", after)[0]
        if re.search(r"\b(no|not|without|never|isn't|isnt|don't|doesn't)\b", before):
            continue
        if any(x in after for x in ("இல்லை", "இல்லாமல்", "கிடையாது")):
            continue
        return True
    return False


class Knowledge:
    def __init__(self, path):
        self.raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.conditions = {c["id"]: c for c in self.raw["conditions"]}
        self.sources = {s["id"]: s for s in self.raw["sources"]}
        self.crops = {c["id"]: c for c in self.raw["crops"]}
        self.symptoms = self.raw["symptoms"]
        if len(self.conditions) != len(self.raw["conditions"]):
            raise ValueError("Duplicate knowledge record IDs")
        for c in self.conditions.values():
            assert c["crop"] in self.crops
            assert set(c["source_ids"]) <= self.sources.keys()
            assert set(c["symptom_ids"]) <= self.symptoms.keys()
            for a in c["actions"]:
                assert set(a["source_ids"]) <= set(c["source_ids"])
        for source in self.sources.values():
            assert source["url"].startswith("https://")

    def detect_crop(self, text):
        matches = [k for k, c in self.crops.items() if any(affirmative(text, a) for a in c["aliases"])]
        return matches[0] if len(matches) == 1 else "auto"

    def symptom_hits(self, text):
        return {k for k, aliases in self.symptoms.items() if any(affirmative(text, a) for a in aliases)}

    def document(self, c):
        parts = [c["name"]["en"], c["name"]["ta"], c["check"]["en"], c["check"]["ta"]]
        parts += [" ".join(self.symptoms[s]) for s in c["symptom_ids"]]
        parts += [a["text"][l] for a in c["actions"] for l in ("en", "ta")]
        return " ".join(parts)


class Retriever:
    def __init__(self, knowledge, settings):
        self.kb, self.settings = knowledge, settings
        self.records = list(knowledge.conditions.values())
        self.documents = [knowledge.document(c) for c in self.records]
        self.bm25 = BM25Okapi([tokens(d) for d in self.documents])
        self.encoder = None
        self.embeddings = None
        self.dense_state = "not_loaded" if settings.dense_enabled else "disabled"
        self.lock = threading.RLock()

    def load_dense(self):
        if self.encoder is not None or self.dense_state in ("disabled", "unavailable"):
            return
        with self.lock:
            if self.encoder is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer
                import torch
                if self.settings.device == "cpu":
                    torch.set_num_threads(4)
                encoder = SentenceTransformer(self.settings.embedding_model,
                    device=self.settings.device, local_files_only=self.settings.local_files_only,
                    trust_remote_code=False)
                fingerprint = hashlib.sha256((self.settings.embedding_model + "\n" +
                    "\n".join(self.documents)).encode()).hexdigest()[:24]
                cached = self.settings.data_dir / f"embeddings-{fingerprint}.npz"
                if cached.exists():
                    with np.load(cached, allow_pickle=False) as f:
                        embeddings = f["embeddings"]
                    if embeddings.shape[0] != len(self.documents):
                        raise ValueError("Invalid embedding cache")
                else:
                    embeddings = encoder.encode(self.documents, normalize_embeddings=True,
                        show_progress_bar=False, batch_size=2 if self.settings.low_memory else 8)
                    np.savez_compressed(cached, embeddings=embeddings)
                self.encoder, self.embeddings = encoder, embeddings
                self.dense_state = "ready"
            except Exception as exc:
                self.dense_state = "unavailable"
                self.dense_error = type(exc).__name__

    def search(self, query, crop, original, image_scores=None, dense=True):
        hits = self.kb.symptom_hits(original)
        eligible = [i for i, c in enumerate(self.records) if crop in ("auto", c["crop"])]
        if not eligible:
            return []
        bm = self.bm25.get_scores(tokens(query))
        bm_max = max(float(max(bm)), 1e-8)
        cos = np.zeros(len(self.records))
        if dense and self.settings.dense_enabled:
            self.load_dense()
            if self.encoder is not None:
                with self.lock:
                    q = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
                cos = self.embeddings @ q
        # RRF combines rank order without calling a distance a confidence.
        bm_order = sorted(eligible, key=lambda i: bm[i], reverse=True)
        dense_order = sorted(eligible, key=lambda i: cos[i], reverse=True)
        bm_rank = {i: rank+1 for rank, i in enumerate(bm_order)}
        de_rank = {i: rank+1 for rank, i in enumerate(dense_order)}
        rows = []
        for i in eligible:
            c = self.records[i]
            matched = sorted(hits & set(c["symptom_ids"]))
            aliases = list(c["aliases"])
            if crop == c["crop"]:
                # A selected crop supplies the crop prefix for a short disease name.
                prefix = self.kb.crops[crop]["name"]["en"].split(" / ")[0] + " "
                if c["name"]["en"].startswith(prefix):
                    aliases.append(c["name"]["en"][len(prefix):])
            named = any(affirmative(original, a) for a in aliases)
            coverage = min(len(matched) / 3.0, 1.0)
            lexical = max(0, float(bm[i]) / bm_max)
            semantic = max(0, float(cos[i]))
            image_score = float((image_scores or {}).get(c["id"], 0))
            score = .63 * coverage + .17 * lexical + .10 * semantic + .10 * image_score
            if image_score:
                score = max(score, .88)
            if named:
                score = max(score, .9)
            rrf = 1 / (60 + bm_rank[i])
            if self.encoder is not None and dense:
                rrf += 1 / (60 + de_rank[i])
            rows.append({"condition_id": c["id"], "score": round(score, 6),
                "symptom_hits": matched, "named": named, "image_score": image_score,
                "bm25": float(bm[i]), "cosine": float(cos[i]), "rrf": rrf})
        return sorted(rows, key=lambda r: (r["score"], r["rrf"]), reverse=True)

    def retrieve(self, text, crop="auto", vision=None, max_retries=None,
                 threshold=None, variant="full"):
        limit = self.settings.max_retries if max_retries is None else max_retries
        threshold = self.settings.retrieval_threshold if threshold is None else threshold
        if not 0 <= limit <= 3:
            raise ValueError("max_retries must be 0..3")
        original = text
        image_scores = ({vision["top_condition"]: next(
            (r["score"] for r in vision.get("candidates", []) if r["condition_id"] == vision.get("top_condition")), 0)}
            if vision and vision.get("reliable") else {})
        if variant == "no_vision":
            image_scores = {}
        hit_names = sorted(self.kb.symptom_hits(text))
        symptom_expansion = " ".join(alias for h in hit_names for alias in self.kb.symptoms[h])
        crop_info = self.kb.crops.get(crop, {})
        crop_name = crop_info.get("name", {}).get("en", "plant")
        crop_aliases = " ".join(crop_info.get("aliases", [])[:4])
        visual_names = " ".join(self.kb.conditions[k]["name"]["en"] for k in list(image_scores)[:2] if k in self.kb.conditions)
        queries = [text or f"{crop_name} {visual_names}",
                   f"{crop_name} {crop_aliases} {symptom_expansion} {text}",
                   f"{crop_name} {text} {visual_names} symptoms field identification",
                   f"{crop_name} {symptom_expansion} disease differential diagnosis"]
        if variant in ("single_pass", "no_retry"):
            limit = 0
        conflict = False
        if image_scores and variant != "no_vision":
            visual_id = vision["top_condition"]
            visual_signs = set(self.kb.conditions[visual_id]["symptom_ids"])
            # Original text must be able to contradict an otherwise confident photo.
            evidence_rows = self.search(text, crop, text, {}, dense=False)
            for row in evidence_rows:
                if row["condition_id"] == visual_id:
                    continue
                distinctive = set(row["symptom_hits"]) - visual_signs
                if row["named"] or (len(distinctive) >= 2 and row["score"] >= threshold):
                    conflict = True
        attempts, best, best_gate = [], [], False
        use_dense = variant != "bm25" and bool(original.strip())
        for attempt, q in enumerate(queries[:limit+1], 1):
            rows = self.search(q, crop, original, image_scores, dense=use_dense)
            top = rows[0] if rows else None
            margin = top["score"] - rows[1]["score"] if len(rows) > 1 else 0
            trusted_image = bool(vision and vision.get("reliable") and top and
                top["condition_id"] == vision.get("top_condition") and variant != "no_vision")
            input_support = bool(top and (top["named"] or
                (len(top["symptom_hits"]) >= 2 and margin >= .045) or trusted_image))
            accepted = bool(not conflict and top and crop != "auto" and input_support and
                (top["score"] >= threshold or trusted_image))
            attempts.append({"attempt": attempt, "query": q, "top_ids": [r["condition_id"] for r in rows[:3]],
                "relevance_score": top["score"] if top else 0,
                "margin": round(margin, 6), "accepted": accepted,
                "reason": "image_text_conflict" if conflict else "supported_candidate" if accepted else "insufficient_or_ambiguous_original_evidence"})
            if not best or (top and top["score"] > best[0]["score"]):
                best, best_gate = rows, accepted
            if accepted:
                best, best_gate = rows, True
                break
        return {"accepted": best_gate, "decision_reason": "image_text_conflict" if conflict else
                "supported_candidate" if best_gate else "insufficient_or_ambiguous_original_evidence",
                "candidates": best[:3], "attempts": attempts,
                "dense_state": self.dense_state, "score_kind": "uncalibrated_relevance_heuristic",
                "knowledge_version": self.kb.raw["version"]}
