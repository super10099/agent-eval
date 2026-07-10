import json

import pytest

from agent_eval.dataset import DatasetError, load_tasks


def test_load_real_dataset():
    tasks = load_tasks("dataset/tasks.jsonl")
    assert 30 <= len(tasks) <= 50
    tiers = {t.tier.value for t in tasks}
    assert {"single_hop", "multi_hop", "local_corpus", "web_search", "unanswerable"} <= tiers


def test_load_real_canaries():
    canaries = load_tasks("dataset/canaries.jsonl")
    assert len(canaries) > 0
    assert all(c.is_canary and c.canary_fake_output for c in canaries)


def test_duplicate_task_id_rejected(tmp_path):
    p = tmp_path / "dup.jsonl"
    row = {"task_id": "x", "prompt": "p", "tier": "single_hop", "reference": "r"}
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(DatasetError, match="duplicate"):
        load_tasks(p)


def test_ungradeable_task_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    row = {"task_id": "x", "prompt": "p", "tier": "single_hop"}  # no reference/rubric
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(DatasetError, match="ungradeable"):
        load_tasks(p)


def test_require_reviewed_flag(tmp_path):
    p = tmp_path / "unreviewed.jsonl"
    row = {"task_id": "x", "prompt": "p", "tier": "single_hop", "reference": "r", "reviewed": False}
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(DatasetError, match="not human-reviewed"):
        load_tasks(p, require_reviewed=True)
    assert len(load_tasks(p, require_reviewed=False)) == 1
