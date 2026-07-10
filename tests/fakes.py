"""Fakes shared across tests. No network calls, no API keys required."""

from __future__ import annotations

import asyncio

from agent_eval.schemas import RunResult, Task, TrajectoryStep


class FakeAdapter:
    """
    A scriptable AgentAdapter. `outputs` maps task_id -> either a string
    (final_output), an Exception instance (raised), or a callable
    (task, run_index) -> RunResult for full control.
    """

    name = "fake_adapter"

    def __init__(self, outputs: dict | None = None, default_output: str = "default output", delay_s: float = 0.0):
        self.outputs = outputs or {}
        self.default_output = default_output
        self.delay_s = delay_s
        self.calls: list[tuple[str, int]] = []

    async def run(self, task: Task, run_index: int, **params: object) -> RunResult:
        self.calls.append((task.task_id, run_index))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)

        spec = self.outputs.get(task.task_id, self.default_output)

        if isinstance(spec, Exception):
            raise spec
        if callable(spec):
            return spec(task, run_index)

        trajectory = [
            TrajectoryStep(step_index=0, kind="llm_call", name="planner", input_tokens=100, output_tokens=50),
            TrajectoryStep(step_index=1, kind="tool_call", name="retrieve_documents",
                           input_summary="{'query': 'x'}",
                           output_summary=f"[Document 1] relevance=0.9 | source={task.task_id}-src.example\ntext"),
            TrajectoryStep(step_index=2, kind="llm_call", name="synthesizer", input_tokens=200, output_tokens=150),
        ]
        return RunResult(
            task_id=task.task_id,
            config_id="",
            run_index=run_index,
            final_output=spec,
            trajectory=trajectory,
            total_input_tokens=300,
            total_output_tokens=200,
            total_cost_usd=0.01,
            latency_s=0.01,
        )


class FakeAnthropicMessages:
    """Stand-in for `anthropic.AsyncAnthropic().messages` in judge tests."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self._responses.pop(0) if self._responses else "{}"
        return _FakeMessage(text)


class FakeAnthropicClient:
    def __init__(self, responses: list[str]):
        self.messages = FakeAnthropicMessages(responses)


class _FakeBlock:
    def __init__(self, text: str):
        self.text = text


class _FakeMessage:
    def __init__(self, text: str):
        self.content = [_FakeBlock(text)]
