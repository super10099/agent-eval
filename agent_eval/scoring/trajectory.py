"""
Layer 3: trajectory metrics. These say nothing about output quality — they
say something about how efficiently the agent got there, which is the other
half of "AI Agents That Matter"'s accuracy-vs-cost framing (schemas never
report accuracy without this).
"""

from __future__ import annotations

from agent_eval.schemas import RunResult, TrajectoryMetrics


def score_trajectory(run: RunResult) -> TrajectoryMetrics:
    tool_calls = [s for s in run.trajectory if s.kind == "tool_call"]

    seen: set[tuple[str, str]] = set()
    redundant = 0
    for step in tool_calls:
        key = (step.name, step.input_summary)
        if key in seen:
            redundant += 1
        else:
            seen.add(key)

    return TrajectoryMetrics(
        step_count=len(run.trajectory),
        tool_call_count=len(tool_calls),
        redundant_tool_calls=redundant,
        total_tokens=run.total_input_tokens + run.total_output_tokens,
    )
