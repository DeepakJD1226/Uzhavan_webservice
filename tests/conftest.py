"""Unit tests use a labelled test waveform; never a speech-quality claim.
Real model checks are separate (scripts/doctor.py and scripts/verify_repair.py).
"""
import hashlib
import wave
import numpy as np
import pytest
from app.speech import TamilSpeech, prepare_tamil


@pytest.fixture(autouse=True)
def unit_audio(monkeypatch):
    def fixture_make(self, text, directory):
        text = prepare_tamil(text)
        directory.mkdir(parents=True, exist_ok=True)
        (directory/"narration_ta.txt").write_text(text, encoding="utf-8")
        rate = 8000
        tone = (np.sin(np.arange(rate*31)*2*np.pi*220/rate)*1000).astype("<i2")
        with wave.open(str(directory/"tamil.wav"),"wb") as out:
            out.setnchannels(1);out.setsampwidth(2);out.setframerate(rate)
            out.writeframes(tone.tobytes())
        return {"filename":"tamil.wav","engine":"UNIT_TEST_WAVEFORM_NOT_SPEECH",
                "language":"ta","scope":"complete_advice_and_seven_days",
                "text_sha256":hashlib.sha256(text.encode()).hexdigest()}
    monkeypatch.setattr(TamilSpeech, "make", fixture_make)
