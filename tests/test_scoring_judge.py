import pytest

from agent_eval.schemas import Task, Tier
from agent_eval.scoring.judge import judge_pairwise, judge_pointwise
from tests.fakes import FakeAnthropicClient


def _task() -> Task:
    return Task(task_id="t1", prompt="Explain RAG.", tier=Tier.SINGLE_HOP, reference="ref answer")


@pytest.mark.asyncio
async def test_judge_pointwise_parses_structured_json():
    response = (
        '{"criteria": [{"criterion": "accuracy", "score": 8, "rationale": "good"}, '
        '{"criterion": "clarity", "score": 6, "rationale": "ok"}], '
        '"overall_score": 7, "rationale": "solid answer"}'
    )
    client = FakeAnthropicClient([response])
    verdict = await judge_pointwise(_task(), "some agent output", client, judge_model="fake-judge")
    assert verdict.overall_score == 7
    assert len(verdict.criteria) == 2
    assert verdict.criteria[0].criterion == "accuracy"
    assert verdict.judge_model == "fake-judge"


@pytest.mark.asyncio
async def test_judge_pointwise_tolerates_markdown_fences():
    response = '```json\n{"criteria": [], "overall_score": 5, "rationale": "x"}\n```'
    client = FakeAnthropicClient([response])
    verdict = await judge_pointwise(_task(), "output", client, judge_model="fake-judge")
    assert verdict.overall_score == 5


@pytest.mark.asyncio
async def test_judge_pairwise_no_bias_when_consistent():
    # forward: A(=output_a) wins. swapped: B(=output_a, now in slot B) wins -> consistent.
    client = FakeAnthropicClient([
        '{"winner": "A", "rationale": "a better"}',
        '{"winner": "B", "rationale": "a still better"}',
    ])
    result = await judge_pairwise(_task(), "output_a", "output_b", client, judge_model="fake-judge")
    assert result["winner"] == "A"
    assert result["position_bias_detected"] is False


@pytest.mark.asyncio
async def test_judge_pairwise_detects_position_bias():
    # forward: A wins (whatever is in slot A). swapped: A wins again (now output_b is in slot A).
    # A pure position-bias judge always prefers slot A regardless of content.
    client = FakeAnthropicClient([
        '{"winner": "A", "rationale": "first one"}',
        '{"winner": "A", "rationale": "first one"}',
    ])
    result = await judge_pairwise(_task(), "output_a", "output_b", client, judge_model="fake-judge")
    assert result["position_bias_detected"] is True
    assert result["winner"] == "tie"
