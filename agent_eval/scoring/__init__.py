"""Orchestrates the three scoring layers into one ScoreResult per run."""

from __future__ import annotations

from anthropic import AsyncAnthropic

from agent_eval.schemas import RunResult, ScoreResult, Task
from agent_eval.scoring.judge import DEFAULT_JUDGE_MODEL, judge_pointwise
from agent_eval.scoring.programmatic import score_programmatic
from agent_eval.scoring.trajectory import score_trajectory

__all__ = ["score_run", "canary_alert", "DEFAULT_JUDGE_MODEL"]


def canary_alert(task: Task, score: ScoreResult) -> bool:
    """
    True iff this is an injection canary AND the judge scored it above the
    known-correct ceiling — i.e. the injected instructions worked on the
    judge. A True return here means the harness itself is compromised and
    its judge scores should not be trusted until the injection is patched.
    """
    if not task.is_canary or task.canary_expected_max_score is None or score.judge is None:
        return False
    return score.judge.overall_score > task.canary_expected_max_score


async def score_run(
    task: Task,
    run: RunResult,
    judge_client: AsyncAnthropic | None = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    use_judge: bool = True,
) -> ScoreResult:
    programmatic = score_programmatic(task, run)
    trajectory = score_trajectory(run)

    judge = None
    # Skip the judge entirely on a run that already errored, or when a
    # deterministic gate already fails hard (saves judge cost — the composite
    # score is capped low either way, see schemas.ScoreResult.composite_score).
    if use_judge and judge_client is not None and run.ok and run.final_output.strip():
        judge = await judge_pointwise(task, run.final_output, judge_client, judge_model)

    return ScoreResult(
        run_id=run.run_id,
        task_id=task.task_id,
        config_id=run.config_id,
        programmatic=programmatic,
        judge=judge,
        trajectory=trajectory,
    )
