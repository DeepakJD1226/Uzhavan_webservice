"""Load actual weights; metadata presence alone is not a health check."""
import argparse
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import Settings
from app.service import Assistant
from app.plant_vision import PlantVision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Check the new plant and Tamil speech models only")
    args = parser.parse_args()
    print("Python:", sys.version.split()[0], "(supported: 3.11 or 3.12)")
    if sys.version_info[:2] not in ((3,11),(3,12)):
        print("FAIL: create the environment using Python 3.11 or 3.12.")
        return 1
    a = Assistant(Settings())
    failures = []
    def check(name, operation):
        try:
            result = operation()
            print(name, "PASS", result if result is not None else "", flush=True)
        except Exception as exc:
            failures.append(name)
            print(name, "FAIL", str(exc), flush=True)
        finally:
            a.release_models()
    with tempfile.TemporaryDirectory() as folder:
        check("Tamil neural narration", lambda: a.tts.make(
            "வணக்கம். உங்கள் பயிரின் அறிகுறிகளைத் தெளிவாகக் கூறுங்கள்.", folder))
    a.vision.plant_adapter = PlantVision(a.vision)
    check("Trained plant weights", a.vision.plant_adapter.load)
    if not args.quick:
        check("SigLIP weights", a.vision.load)
        check("Whisper weights", a.asr.load)
        if a.settings.dense_enabled:
            def dense():
                a.retriever.load_dense()
                if a.retriever.dense_state != "ready":
                    raise RuntimeError("BGE retrieval weights could not be loaded")
            check("BGE-M3 embeddings", dense)
        if a.settings.llm_provider == "transformers":
            check("Qwen generation", lambda: a.planner.local_generate([{"role":"user","content":"Reply with OK."}]))
        elif a.settings.llm_provider == "ollama":
            def ollama():
                import httpx
                response = httpx.get(a.settings.ollama_url.rstrip("/") + "/api/tags", timeout=10, trust_env=False)
                response.raise_for_status()
                if a.settings.ollama_model not in {m["name"] for m in response.json().get("models",[])}:
                    raise RuntimeError("Configured Ollama model is not installed")
            check("Ollama model", ollama)
    if failures:
        print("Health check failed:", ", ".join(failures))
        return 1
    print("All requested checks passed. Start the app.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
