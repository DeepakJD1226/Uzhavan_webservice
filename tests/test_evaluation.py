import csv
from pathlib import Path
import pytest
from scripts.evaluate_retrieval import evidence_metrics, validate
from scripts.train_classifier import audit_manifest
from app.config import Settings
from app.retrieval import Knowledge


def test_recall_is_fraction_not_boolean_hit():
    r=evidence_metrics(['a','x','y'],{'a','b'})
    assert r['recall_at_k']==.5 and r['hit_at_k'] is True and r['mrr']==1


def test_benchmark_refuses_unverified_gold():
    kb=Knowledge(Settings().knowledge_file)
    rows=[dict(question='tomato?',split='test',human_verified='no',annotator='',in_scope='yes',gold_evidence_ids='tomato_early_blight')]
    with pytest.raises(ValueError,match='human_verified'):validate(rows,kb,'test')


def test_training_rejects_group_leakage(tmp_path):
    (tmp_path/'a').write_bytes(b'first');(tmp_path/'b').write_bytes(b'second')
    rows=[dict(path='a',split='train',group_id='plant1'),dict(path='b',split='test',group_id='plant1')]
    with pytest.raises(ValueError,match='Group leakage'):audit_manifest(rows,tmp_path)


def test_training_rejects_duplicate_images_across_splits(tmp_path):
    (tmp_path/'a').write_bytes(b'same');(tmp_path/'b').write_bytes(b'same')
    rows=[dict(path='a',split='train',group_id='plant1'),dict(path='b',split='test',group_id='plant2')]
    with pytest.raises(ValueError,match='Duplicate image'):audit_manifest(rows,tmp_path)
