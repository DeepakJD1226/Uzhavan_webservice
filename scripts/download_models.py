"""Explicit, resumable first-run downloads. Run from the project directory."""
import argparse
import json
import hashlib
from datetime import datetime, timezone
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import Settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vision", action="store_true")
    p.add_argument("--speech", action="store_true")
    p.add_argument("--retrieval", action="store_true")
    p.add_argument("--llm", action="store_true", help="Optional Transformers Qwen; Ollama is installed separately")
    p.add_argument("--plant", action="store_true")
    p.add_argument("--tts", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    s = Settings(); s.prepare()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    from huggingface_hub import snapshot_download
    manifest_path = s.models_dir / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    def record(model, folder, digest=None):
        manifest[model] = {"downloaded_at": datetime.now(timezone.utc).isoformat(),
            "revision": Path(folder).name if "/snapshots/" in str(folder).replace("\\", "/") else None,
            "weight_sha256": digest}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not any(vars(args).values()):
        p.error("Choose --all or --vision / --speech / --retrieval")
    if args.vision or args.all:
        print("Downloading SigLIP (~0.8 GB)...", flush=True)
        folder = snapshot_download(s.siglip_model, allow_patterns=["*.json", "*.model", "*.safetensors"], max_workers=3)
        if not list(Path(folder).glob("*.safetensors")):
            raise RuntimeError("SigLIP weights are missing; retry the download.")
        record(s.siglip_model, folder)
    if args.speech or args.all:
        from faster_whisper.utils import download_model
        print("Downloading multilingual Whisper (small: ~0.5 GB)...", flush=True)
        folder = download_model(s.whisper_model, output_dir=str(s.models_dir / f"whisper-{s.whisper_model}"))
        weight = Path(folder)/"model.bin"
        minimum = 450_000_000 if s.whisper_model == "small" else 10_000_000
        if not weight.exists() or weight.stat().st_size < minimum:
            # A previous interrupted local_dir download must not pass as success.
            from huggingface_hub import hf_hub_download
            if s.whisper_model == "small":
                for name in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin"):
                    hf_hub_download("Systran/faster-whisper-small", name,
                        local_dir=str(Path(folder)), force_download=True)
            if not weight.exists() or weight.stat().st_size < minimum:
                raise RuntimeError("Whisper weights are incomplete. Retry --speech.")
        with weight.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        record("faster-whisper/"+s.whisper_model, folder, digest)
    if args.retrieval or args.all:
        print("Downloading multilingual BGE-M3 (~2.3 GB)...", flush=True)
        folder = snapshot_download(s.embedding_model,
            allow_patterns=["config.json", "sentence_bert_config.json", "config_sentence_transformers.json",
                "modules.json", "1_Pooling/config.json", "tokenizer*", "sentencepiece*",
                "special_tokens_map.json", "model.safetensors", "pytorch_model.bin"], max_workers=3)
        if not any(Path(folder).glob("*.safetensors")) and not (Path(folder)/"pytorch_model.bin").exists():
            raise RuntimeError("BGE model weights are missing; retry --retrieval.")
        record(s.embedding_model, folder)
    if args.llm or args.all:
        print("Downloading local Qwen planner...", flush=True)
        folder = snapshot_download(s.hf_llm_model, allow_patterns=["*.json", "*.safetensors", "*.txt"], max_workers=3)
        record(s.hf_llm_model, folder)
    if args.plant or args.all:
        print("Downloading trained plant classifier (~14 MB)...", flush=True)
        folder = snapshot_download(s.plant_model,
            allow_patterns=["*.json", "pytorch_model.bin", "*.safetensors"], max_workers=2)
        if not (Path(folder)/"pytorch_model.bin").exists() and not list(Path(folder).glob("*.safetensors")):
            raise RuntimeError("Plant classifier weights are missing; retry --plant.")
        record(s.plant_model, folder)
    if args.tts or args.all:
        print("Downloading native Tamil MMS voice (~145 MB)...", flush=True)
        folder = snapshot_download(s.tamil_tts_model,
            allow_patterns=["*.json", "*.safetensors"], max_workers=2)
        if not list(Path(folder).glob("*.safetensors")):
            raise RuntimeError("Tamil voice weights are missing; retry --tts.")
        record(s.tamil_tts_model, folder)
    print("Downloads finished. Run python scripts/doctor.py, then restart the app.")


if __name__ == "__main__":
    main()
