from agent_eval.schemas import JudgeVerdict, ProgrammaticScore, ScoreResult


def _score(format_ok=True, citation_score=1.0, judge_overall=None) -> ScoreResult:
    judge = JudgeVerdict(judge_model="test", overall_score=judge_overall) if judge_overall is not None else None
    return ScoreResult(
        run_id="r1", task_id="t1", config_id="c1",
        programmatic=ProgrammaticScore(format_ok=format_ok, citation_score=citation_score),
        judge=judge,
    )


def test_composite_score_gated_by_format():
    bad_format = _score(format_ok=False, citation_score=1.0, judge_overall=10.0)
    good_format = _score(format_ok=True, citation_score=1.0, judge_overall=10.0)
    assert bad_format.composite_score < good_format.composite_score
    assert bad_format.composite_score < 0.3  # heavily capped, not just averaged down


def test_composite_score_without_judge_uses_neutral_component():
    s = _score(format_ok=True, citation_score=1.0, judge_overall=None)
    assert 0.0 < s.composite_score <= 1.0


def test_composite_score_monotonic_in_judge_score():
    low = _score(judge_overall=2.0)
    high = _score(judge_overall=9.0)
    assert high.composite_score > low.composite_score


def test_programmatic_passed_requires_format_and_citation():
    assert not ProgrammaticScore(format_ok=True, citation_score=0.0).passed
    assert not ProgrammaticScore(format_ok=False, citation_score=1.0).passed
    assert ProgrammaticScore(format_ok=True, citation_score=1.0).passed
