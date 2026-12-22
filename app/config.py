from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="AIR_", extra="ignore")
    data_dir: Path = ROOT / "runtime"
    knowledge_file: Path = ROOT / "app/data/knowledge.json"
    models_dir: Path = ROOT / "models"
    device: Literal["cpu", "cuda"] = "cpu"
    low_memory: bool = True
    # Downloads are a deliberate setup operation, never an implicit request side effect.
    local_files_only: bool = True
    siglip_model: str = "google/siglip-base-patch16-224"
    plant_model: str = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    plant_min_score: float = 0.65
    plant_min_margin: float = 0.20
    whisper_model: str = "small"
    embedding_model: str = "BAAI/bge-m3"
    dense_enabled: bool = True
    llm_provider: Literal["ollama", "transformers", "none"] = "transformers"
    hf_llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    llm_timeout: float = 90.0
    # Legacy espeak settings now use MMS; there is no robotic fallback.
    tts_provider: Literal["mms", "espeak", "edge"] = "mms"
    tamil_tts_model: str = "facebook/mms-tts-tam"
    edge_voice: str = "ta-IN-PallaviNeural"
    require_audio: bool = True
    max_retries: int = 2
    retrieval_threshold: float = 0.42
    max_image_bytes: int = 8 * 1024 * 1024
    max_audio_bytes: int = 15 * 1024 * 1024
    max_audio_seconds: int = 120
    retention_hours: int = 24
    api_key: str = ""

    def prepare(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "cases").mkdir(exist_ok=True)
        (self.data_dir / "tmp").mkdir(exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
