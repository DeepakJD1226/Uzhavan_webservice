"""Uzhavan AIR: bilingual, evidence-constrained crop assistance."""
__version__ = "1.0.0"
import os

# Set before ONNX Runtime / Hugging Face imports.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
