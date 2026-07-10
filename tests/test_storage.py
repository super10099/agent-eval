from agent_eval.schemas import (
    ConfigSnapshot,
    ProgrammaticScore,
    RunResult,
    ScoreResult,
    Task,
    Tier,
)
from agent_eval.storage.db import Store


def test_round_trip(tmp_path):
    db_path = tmp_path / "test.db"
    cfg = ConfigSnapshot(config_id="cfg1", adapter_name="fake", model="m", label="baseline")
    task = Task(task_id="t1", prompt="p", tier=Tier.SINGLE_HOP, reference="r")
    run = RunResult(run_id="run1", task_id="t1", config_id="cfg1", final_output="out")
    score = ScoreResult(run_id="run1", task_id="t1", config_id="cfg1",
                         programmatic=ProgrammaticScore(format_ok=True, citation_score=1.0))

    with Store(db_path) as store:
        store.save_config(cfg)
        store.save_task(task)
        store.save_run(run)
        store.save_score(score)

    with Store(db_path) as store:
        assert store.get_configs()[0].config_id == "cfg1"
        assert store.get_tasks()[0].task_id == "t1"
        runs = store.get_runs("cfg1")
        assert len(runs) == 1 and runs[0].final_output == "out"
        scores = store.get_scores("cfg1")
        assert len(scores) == 1 and scores[0].composite_score == score.composite_score


def test_save_run_overwrites_by_run_id(tmp_path):
    db_path = tmp_path / "test.db"
    with Store(db_path) as store:
        r1 = RunResult(run_id="run1", task_id="t1", config_id="cfg1", final_output="v1")
        store.save_run(r1)
        r2 = RunResult(run_id="run1", task_id="t1", config_id="cfg1", final_output="v2")
        store.save_run(r2)
        runs = store.get_runs("cfg1")
        assert len(runs) == 1
        assert runs[0].final_output == "v2"
