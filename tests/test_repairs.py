import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from app.config import Settings
from app.service import Assistant
from app.models import ModelUnavailable
from app.schemas import AnalyzeInput, Selection
from app.planning import make_advice, narration
from app.plant_vision import PlantVision, LABELS
from app.speech import prepare_tamil, split_tamil, DIGITS
from app.retrieval import affirmative


@pytest.fixture
def assistant(tmp_path):
    return Assistant(Settings(data_dir=tmp_path, models_dir=tmp_path/"models",
        dense_enabled=False, llm_provider="none"))


def photo(cid="tomato_early_blight", crop="tomato"):
    return {"mode":"siglip_scope_and_supervised_plant","state":"possible_match",
        "classification_supported":True,"reliable":True,"top_condition":cid,
        "detected_crop":crop,"candidates":[{"condition_id":cid,"score":.96}]}


def test_photo_only_can_select_disease_and_crop(assistant,monkeypatch):
    monkeypatch.setattr(assistant.vision,"predict",lambda *args:photo())
    r=assistant.analyze(AnalyzeInput(),Path("leaf.jpg"))
    assert r["advice"]["status"]=="possible_match"
    assert r["input"]["resolved_crop"]=="tomato"
    assert r["evidence_basis"]=="trained_image"


def test_photo_text_conflict_abstains(assistant,monkeypatch):
    monkeypatch.setattr(assistant.vision,"predict",lambda *args:photo())
    r=assistant.analyze(AnalyzeInput(crop="tomato",text="White mould below leaves with water soaked patches spreading rapidly"),Path("leaf.jpg"))
    assert r["advice"]["status"]=="needs_more_information"
    assert r["decision_reason"]=="image_text_conflict"
    assert not r["sources"]


def test_missing_image_weights_is_error_for_photo_only(assistant,monkeypatch):
    def fail(*args):raise ModelUnavailable("download the plant model")
    monkeypatch.setattr(assistant.vision,"predict",fail)
    with pytest.raises(ModelUnavailable):
        assistant.analyze(AnalyzeInput(),Path("leaf.jpg"))


def test_unreliable_image_cannot_create_crop_conflict(assistant,monkeypatch):
    monkeypatch.setattr(assistant.vision,"predict",lambda *args:{
        "mode":"siglip_zero_shot","state":"screening_only","reliable":False,
        "top_condition":"rice_blast","candidates":[{"condition_id":"rice_blast","score":.99}]})
    r=assistant.analyze(AnalyzeInput(crop="tomato",text="Tomato early blight"),Path("leaf.jpg"))
    assert r["advice"]["status"]=="possible_match"


def test_known_crop_not_asked_again(assistant):
    r=assistant.analyze(AnalyzeInput(crop="tomato",text="yellow leaves"))
    assert all("Which crop" not in q["en"] for q in r["advice"]["questions"])


def test_two_cases_have_distinct_plans_narrations_and_audio_ids(assistant):
    results=[assistant.analyze(AnalyzeInput(crop=crop,text=text)) for crop,text in [
        ("tomato","Tomato early blight"),("maize","Maize common rust")]]
    assert results[0]["case_id"]!=results[1]["case_id"]
    assert results[0]["audio"]["text_sha256"]!=results[1]["audio"]["text_sha256"]
    for day in (0,2,3,4,5,6):
        assert results[0]["advice"]["plan"][day]["action"]!=results[1]["advice"]["plan"][day]["action"]


def test_all_conditions_have_distinct_complete_bilingual_plans(assistant):
    plans=set()
    for c in assistant.kb.conditions.values():
        selection=Selection(condition_id=c["id"],evidence_ids=c["source_ids"],
            day2_action_id=c["actions"][0]["id"],day5_action_id="review_progress")
        advice=make_advice(assistant.kb,c,selection)
        spoken=prepare_tamil(narration(advice,[]))
        for day in advice.plan:
            assert day.action.ta in spoken
            assert "நாள் "+DIGITS[day.day]+"." in spoken
        plans.add(json.dumps([d.model_dump() for d in advice.plan],ensure_ascii=False))
    assert len(plans)==len(assistant.kb.conditions)==22


def test_tamil_chunks_preserve_every_word():
    text=prepare_tamil(("இலைகளைத் தெளிவாகப் படம் எடுங்கள். பாதிப்பைப் பதிவு செய்யுங்கள்.\n"*30))
    chunks=split_tamil(text)
    assert " ".join(chunks).split()==text.split()
    assert all(len(c)<=220 for c in chunks)


@pytest.mark.parametrize("text",["Hello farmer, check the leaf.","வணக்கம் farmer please listen"])
def test_tamil_voice_rejects_english_prose(text):
    with pytest.raises(ValueError):prepare_tamil(text)


def test_boundaries_and_negation_clause():
    assert not affirmative("spotted", "spot")
    assert not affirmative("corners","corn")
    assert affirmative("no wilting but brown spots", "brown spot")
    assert affirmative("வாடல் இல்லை ஆனால் பழுப்பு புள்ளிகள் உள்ளன","பழுப்பு புள்ளி")


def test_short_disease_name_with_selected_crop(assistant):
    r=assistant.retriever.retrieve("early blight","tomato")
    assert r["accepted"] and r["candidates"][0]["condition_id"]=="tomato_early_blight"


def test_healthy_photo_not_disease_and_not_whole_plant_guarantee(assistant,monkeypatch):
    data=photo("healthy_tomato")
    data.update(state="no_visible_disease",reliable=False,candidates=[])
    monkeypatch.setattr(assistant.vision,"predict",lambda *args:data)
    r=assistant.analyze(AnalyzeInput(),Path("leaf.jpg"))
    assert r["advice"]["status"]=="no_visible_disease" and not r["sources"]
    assert "cannot establish" in r["advice"]["summary"]["en"]


def test_supervised_label_gates(assistant):
    adapter=PlantVision(assistant.vision)
    labels=list(LABELS)
    adapter.model=SimpleNamespace(config=SimpleNamespace(id2label=dict(enumerate(labels))))
    p=np.zeros(len(labels));p[labels.index("Tomato with Early Blight")]=.92
    p[labels.index("Tomato with Late Blight")]=.08
    assert adapter.classify_scores(p,"tomato")["reliable"]
    assert adapter.classify_scores(p,"potato")["state"]=="crop_conflict"
    p[:]=1/len(labels)
    assert adapter.classify_scores(p,"tomato")["state"]=="low_evidence"


def test_health_and_home_no_store(assistant):
    from app.main import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(assistant.settings)) as client:
        assert client.get("/").headers["cache-control"]=="no-store"
        assert client.get("/api/health").json()["tamil_tts_model"]=="facebook/mms-tts-tam"


def test_tamil_maize_inflected_name(assistant):
    assert assistant.kb.detect_crop("மக்காச்சோள இலைகளில் துரு உள்ளது") == "maize"
    assert assistant.kb.detect_crop("சோளத்தில் புள்ளிகள்") == "auto"


def test_settings_migration_preserves_unrelated_values(tmp_path):
    import subprocess
    import sys
    project=tmp_path/"copy";(project/"scripts").mkdir(parents=True)
    script=Path(__file__).resolve().parents[1]/"scripts/migrate_settings.py"
    (project/"scripts/migrate_settings.py").write_bytes(script.read_bytes())
    original=chr(10).join(["AIR_API_KEY=my-test-key","AIR_TTS_PROVIDER=espeak","AIR_DEVICE=cpu",""])
    (project/".env").write_text(original)
    subprocess.run([sys.executable,str(project/"scripts/migrate_settings.py")],check=True,capture_output=True)
    result=(project/".env").read_text()
    assert "AIR_TTS_PROVIDER=mms" in result and "AIR_LOW_MEMORY=true" in result
    assert "AIR_API_KEY=my-test-key" in result
    assert "AIR_TTS_PROVIDER=espeak" not in result
    backups=list(project.glob(".env.backup-*"))
    assert len(backups)==1 and backups[0].read_text()==original


def test_siglip_head_healthy_and_crop_conflict(assistant, monkeypatch, tmp_path):
    from PIL import Image
    img_path = tmp_path / "leaf.jpg"
    arr = np.random.default_rng(42).integers(20, 220, (200, 200, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)
    models_dir = assistant.settings.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    # 2-class head: healthy_tomato vs tomato_early_blight
    np.savez_compressed(models_dir / "classifier.npz",
        coef=np.array([[-5.0, 0.0, 0.0, 0.0]]), intercept=np.array([0.0]),
        labels=np.array(["healthy_tomato", "tomato_early_blight"]))
    (models_dir / "classifier.json").write_text(json.dumps({
        "backbone": assistant.settings.siglip_model, "l2_normalized": True,
        "temperature": 1.0, "accept_threshold": 0.8}), encoding="utf-8")
    n_prompts = len(assistant.kb.conditions) + len(assistant.kb.crops) + 5
    logits_arr = np.full((1, n_prompts), -10.0, dtype=np.float32)
    logits_arr[0, 0] = 5.0
    class FakeTensor:
        def __init__(self, arr): self.arr = arr
        def __getitem__(self, idx): return FakeTensor(self.arr[idx])
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.arr
    class FakeBatch(dict):
        def to(self, device): return self
    import sys, contextlib
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=contextlib.nullcontext))
    monkeypatch.setattr(assistant.vision, "load", lambda: None)
    monkeypatch.setattr(assistant.vision, "processor", lambda **kw: FakeBatch())
    monkeypatch.setattr(assistant.vision, "model", lambda **kw: SimpleNamespace(logits_per_image=FakeTensor(logits_arr)))
    # Healthy feature -> logit[0]=0, logit[1]=-5 -> healthy_tomato wins (>0.99)
    monkeypatch.setattr(assistant.vision, "embedding", lambda im: np.array([1.0, 0.0, 0.0, 0.0]))
    res_healthy = assistant.vision.predict(img_path, "auto")
    assert res_healthy["state"] == "no_visible_disease"
    assert res_healthy["detected_crop"] == "tomato"
    assert not res_healthy["reliable"]
    # Diseased feature -> logit[0]=0, logit[1]=+5 -> tomato_early_blight wins (>0.99), but crop="rice" -> crop_conflict
    monkeypatch.setattr(assistant.vision, "embedding", lambda im: np.array([-1.0, 0.0, 0.0, 0.0]))
    res_conflict = assistant.vision.predict(img_path, "rice")
    assert res_conflict["state"] == "crop_conflict"
    assert not res_conflict["reliable"]


def test_healthy_or_out_of_distribution_advice_message(assistant):
    advice = make_advice(assistant.kb, None, None, uncertain=True, reason="healthy_or_out_of_distribution")
    assert advice.status == "needs_more_information"
    assert "non-leaf" in advice.title.en


def test_pwa_assets_and_hf_space_iframe(assistant, monkeypatch):
    from app.main import create_app
    from fastapi.testclient import TestClient
    with TestClient(create_app(assistant.settings)) as client:
        assert client.get("/").headers["x-frame-options"] == "DENY"
        m = client.get("/static/manifest.json")
        assert m.status_code == 200 and m.json()["display"] == "standalone"
        sw = client.get("/sw.js")
        assert sw.status_code == 200 and "uzhavan-air-shell" in sw.text
        assert client.get("/static/icon-192.png").status_code == 200
        assert client.get("/static/icon-512.png").status_code == 200
    monkeypatch.setenv("SPACE_ID", "demo/uzhavan-air")
    with TestClient(create_app(assistant.settings)) as client:
        assert "x-frame-options" not in client.get("/").headers


def test_banana_rice_groundnut_photo_screening(assistant, monkeypatch, tmp_path):
    from PIL import Image
    import sys, contextlib
    img_path = tmp_path / "banana.jpg"
    arr = np.random.default_rng(7).integers(20, 220, (200, 200, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    adapter = PlantVision(assistant.vision)
    assistant.vision.plant_adapter = adapter

    class FakeTensor:
        def __init__(self, arr): self.arr = arr
        def __getitem__(self, idx): return FakeTensor(self.arr[idx])
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.arr
        def exp(self): return np.exp(self.arr)
        @property
        def T(self): return FakeTensor(self.arr.T)
    class FakeBatch(dict):
        def to(self, device): return self

    import torch
    assistant.settings.low_memory = False
    monkeypatch.setattr(assistant.vision, "load", lambda: None)
    monkeypatch.setattr(adapter, "scope", lambda im: {"leaf_like": True, "relative_leaf_weight": 0.92})
    # 3 prompts for banana: [banana_sigatoka, banana_fusarium_wilt, healthy_banana]
    logits = torch.tensor([[4.0, 1.0, 0.5]])
    monkeypatch.setattr(assistant.vision, "processor", lambda **kw: FakeBatch())
    monkeypatch.setattr(assistant.vision, "model", lambda **kw: SimpleNamespace(logits_per_image=logits))

    res = assistant.analyze(AnalyzeInput(crop="banana"), img_path)
    assert res["advice"]["status"] == "possible_match"
    assert res["vision"]["mode"] == "siglip_crop_vision"
    assert res["vision"]["top_condition"] == "banana_sigatoka"

    # Healthy banana wins
    logits_healthy = torch.tensor([[0.5, 0.5, 4.5]])
    monkeypatch.setattr(assistant.vision, "model", lambda **kw: SimpleNamespace(logits_per_image=logits_healthy))
    res_h = assistant.analyze(AnalyzeInput(crop="banana"), img_path)
    assert res_h["advice"]["status"] == "no_visible_disease"
