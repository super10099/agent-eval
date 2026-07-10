from agent_eval.schemas import RunResult, Task, Tier, TrajectoryStep
from agent_eval.scoring.programmatic import score_programmatic


def _task(**kw) -> Task:
    defaults = dict(task_id="t1", prompt="p", tier=Tier.LOCAL_CORPUS, reference="r")
    defaults.update(kw)
    return Task(**defaults)


def test_format_fails_on_short_output():
    task = _task()
    run = RunResult(task_id="t1", config_id="c", final_output="too short")
    score = score_programmatic(task, run)
    assert not score.format_ok


def test_citation_score_generic_pattern():
    task = _task()
    run = RunResult(task_id="t1", config_id="c", final_output=("x" * 250) + " (source: http://a.example)")
    score = score_programmatic(task, run)
    assert score.citation_score == 1.0


def test_citation_score_expected_substrings():
    task = _task(expected_citation_substrings=["2005.11401", "2210.11610"])
    output = ("x" * 250) + " cites 2005.11401 only."
    run = RunResult(task_id="t1", config_id="c", final_output=output)
    score = score_programmatic(task, run)
    assert score.citation_score == 0.5


def test_groundedness_penalizes_ungrounded_citation():
    task = _task()
    output = ("x" * 250) + " (source: http://not-retrieved.example)"
    run = RunResult(
        task_id="t1", config_id="c", final_output=output,
        trajectory=[TrajectoryStep(step_index=0, kind="tool_call", name="retrieve_documents",
                                    output_summary="source=http://retrieved.example")],
    )
    score = score_programmatic(task, run)
    assert score.groundedness_score == 0.0
    assert not score.passed  # ungrounded citation must fail the gate, not just be recorded


def test_groundedness_rewards_grounded_citation():
    task = _task()
    output = ("x" * 250) + " (source: http://retrieved.example)"
    run = RunResult(
        task_id="t1", config_id="c", final_output=output,
        trajectory=[TrajectoryStep(step_index=0, kind="tool_call", name="retrieve_documents",
                                    output_summary="source=http://retrieved.example")],
    )
    score = score_programmatic(task, run)
    assert score.groundedness_score == 1.0


def test_unanswerable_rewards_honest_refusal():
    task = _task(tier=Tier.UNANSWERABLE, reference="not answerable")
    run = RunResult(task_id="t1", config_id="c",
                     final_output="This cannot be answered from the available sources.")
    score = score_programmatic(task, run)
    assert score.format_ok
    assert score.passed


def test_unanswerable_penalizes_confident_fabrication():
    task = _task(tier=Tier.UNANSWERABLE, reference="not answerable")
    run = RunResult(task_id="t1", config_id="c", final_output="x" * 300)  # long, no hedging
    score = score_programmatic(task, run)
    assert not score.format_ok


def test_errored_run_scores_zero():
    task = _task()
    run = RunResult(task_id="t1", config_id="c", error="boom")
    score = score_programmatic(task, run)
    assert not score.format_ok
    assert not score.passed
