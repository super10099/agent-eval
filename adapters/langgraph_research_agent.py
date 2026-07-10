"""
Concrete AgentAdapter for github.com/super10099/ai-research-agent (local path).

This is the only file in the repo that imports the target application's code.
Everything else in agent_eval/ is target-agnostic.

Instrumentation strategy
-------------------------
The target repo's nodes call `_client.messages.create()` / `.stream()`
directly (a raw `anthropic.AsyncAnthropic`, see src/tracing.py) and never
return token usage in AgentState. Rather than fork the target repo to thread
usage through every node's return dict, we monkeypatch the Anthropic SDK's
`AsyncMessages.create`/`.stream` methods at the class level, once, and record
usage into a contextvars.ContextVar-scoped list. Because each concurrent
`run()` call sets its own ContextVar binding inside its own asyncio Task,
concurrent runs launched by the harness's runner never cross-contaminate
each other's trajectory — this is the same isolation mechanism structured
logging libraries use for per-request context.

Tool calls are captured the same way, by wrapping
`src.tools.executor._run_one`.
"""

from __future__ import annotations

import contextvars
import os
import re
import sys
import time
import uuid
from pathlib import Path

from agent_eval.schemas import RunResult, Task, TrajectoryStep

# ── Locate and import the target repo ──────────────────────────────────────────

_DEFAULT_TARGET = Path(__file__).resolve().parent.parent.parent / "ai-research-agent"
TARGET_REPO = Path(os.environ.get("AGENT_EVAL_TARGET_REPO", str(_DEFAULT_TARGET))).resolve()

if not (TARGET_REPO / "src" / "graph" / "builder.py").exists():
    raise RuntimeError(
        f"Target repo not found at {TARGET_REPO}. Set AGENT_EVAL_TARGET_REPO to the "
        "ai-research-agent checkout, or run this adapter with that repo as a sibling directory."
    )

if str(TARGET_REPO) not in sys.path:
    sys.path.insert(0, str(TARGET_REPO))

# Disable LangSmith auto-tracing for eval runs: keeps eval traffic out of the
# target app's own LangSmith project and avoids a second, conflicting
# monkeypatch of the Anthropic client (make_traced_async_client wraps the
# client for LangSmith only when this env var is true).
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from anthropic.resources.messages.messages import AsyncMessages  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from src.graph.builder import build_graph, make_initial_state  # noqa: E402
from src.tools import executor as _executor_mod  # noqa: E402

# ── Per-run trajectory capture (contextvar-scoped) ──────────────────────────────

_trajectory_ctx: contextvars.ContextVar[list[TrajectoryStep] | None] = contextvars.ContextVar(
    "agent_eval_trajectory", default=None
)

_SYSTEM_PROMPT_TO_NODE = {
    "You are a research planning assistant": "planner",
    "You are a rigorous research assistant": "research_one",
    "You are a research critic": "critic",
    "You are a research synthesis expert": "synthesizer",
}


def _infer_node_name(system: object) -> str:
    text = system if isinstance(system, str) else "".join(
        b.get("text", "") for b in system if isinstance(b, dict)
    ) if isinstance(system, list) else ""
    for prefix, node in _SYSTEM_PROMPT_TO_NODE.items():
        if text.startswith(prefix):
            return node
    return "llm_call"


def _record(step: TrajectoryStep) -> None:
    buf = _trajectory_ctx.get()
    if buf is not None:
        buf.append(step)


_PATCHED = False


def _install_instrumentation() -> None:
    """Monkeypatch the Anthropic SDK + tool executor once, process-wide."""
    global _PATCHED
    if _PATCHED:
        return

    _orig_create = AsyncMessages.create
    _orig_stream = AsyncMessages.stream

    async def _traced_create(self, *args, **kwargs):
        t0 = time.monotonic()
        response = await _orig_create(self, *args, **kwargs)
        node = _infer_node_name(kwargs.get("system"))
        usage = getattr(response, "usage", None)
        _record(TrajectoryStep(
            step_index=0,
            kind="llm_call",
            name=node,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            latency_s=time.monotonic() - t0,
        ))
        return response

    class _TracedStreamManager:
        """Wraps AsyncMessageStreamManager to record usage on __aexit__."""

        def __init__(self, manager, node: str):
            self._manager = manager
            self._node = node
            self._stream = None
            self._t0 = 0.0

        async def __aenter__(self):
            self._t0 = time.monotonic()
            self._stream = await self._manager.__aenter__()
            return self._stream

        async def __aexit__(self, *exc):
            try:
                final = await self._stream.get_final_message()
                usage = getattr(final, "usage", None)
                _record(TrajectoryStep(
                    step_index=0,
                    kind="llm_call",
                    name=self._node,
                    input_tokens=getattr(usage, "input_tokens", 0) or 0,
                    output_tokens=getattr(usage, "output_tokens", 0) or 0,
                    latency_s=time.monotonic() - self._t0,
                ))
            finally:
                return await self._manager.__aexit__(*exc)

    def _traced_stream(self, *args, **kwargs):
        manager = _orig_stream(self, *args, **kwargs)
        return _TracedStreamManager(manager, _infer_node_name(kwargs.get("system")))

    AsyncMessages.create = _traced_create
    AsyncMessages.stream = _traced_stream

    _orig_run_one = _executor_mod._run_one

    async def _traced_run_one(tool_use):
        t0 = time.monotonic()
        result = await _orig_run_one(tool_use)
        content = str(result.get("content", ""))
        _record(TrajectoryStep(
            step_index=0,
            kind="tool_call",
            name=tool_use.name,
            input_summary=str(tool_use.input)[:300],
            output_summary=content[:800],
            latency_s=time.monotonic() - t0,
        ))
        return result

    _executor_mod._run_one = _traced_run_one

    _PATCHED = True


_install_instrumentation()

# ── Cost model ────────────────────────────────────────────────────────────────
# Per-million-token USD prices. Approximate — update to match actual billed
# rates for the model in use. Keyed by substring match against the model id
# so e.g. "claude-sonnet-4-6" and "claude-3-5-sonnet" both hit "sonnet".
_PRICE_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    "haiku": (0.80, 4.00),
    "sonnet": (3.00, 15.00),
    "opus": (15.00, 75.00),
}
_DEFAULT_PRICE = (3.00, 15.00)  # sonnet-tier fallback


def _price_for_model(model: str) -> tuple[float, float]:
    lowered = model.lower()
    for key, price in _PRICE_PER_M_TOKENS.items():
        if key in lowered:
            return price
    return _DEFAULT_PRICE


# ── Adapter ───────────────────────────────────────────────────────────────────


class LangGraphResearchAgentAdapter:
    """
    Adapter for the local ai-research-agent LangGraph app.

    params accepted by run():
      max_iterations: int  — ceiling on critic->researcher loops (default from
                              target repo's own settings; the harness's critic-
                              loop ablation drives this directly).
    """

    name = "langgraph_research_agent"

    def __init__(self, model: str | None = None):
        self._model = model  # currently informational only; target repo reads its own settings

    async def run(self, task: Task, run_index: int, **params: object) -> RunResult:
        token = _trajectory_ctx.set([])
        t0 = time.monotonic()
        error: str | None = None
        final_report = ""

        try:
            checkpointer = MemorySaver()
            graph = build_graph(checkpointer=checkpointer)
            thread_id = f"eval-{task.task_id}-{run_index}-{uuid.uuid4().hex[:8]}"
            config = {"configurable": {"thread_id": thread_id}}

            max_iterations = params.get("max_iterations")
            initial_state = make_initial_state(
                task.prompt, prior_context="", max_iterations=max_iterations
            )

            await graph.ainvoke(initial_state, config=config)
            final_state = await graph.ainvoke(None, config=config)  # resume past interrupt
            final_report = final_state.get("final_report", "")
        except Exception as exc:  # agent failure -> recorded, not raised
            error = f"{type(exc).__name__}: {exc}"
        finally:
            trajectory = _trajectory_ctx.get() or []
            _trajectory_ctx.reset(token)

        for i, step in enumerate(trajectory):
            step.step_index = i

        total_in = sum(s.input_tokens for s in trajectory)
        total_out = sum(s.output_tokens for s in trajectory)
        model_for_pricing = self._model or _guess_model_from_env()
        price_in, price_out = _price_for_model(model_for_pricing)
        cost = (total_in / 1_000_000) * price_in + (total_out / 1_000_000) * price_out

        return RunResult(
            task_id=task.task_id,
            config_id="",  # filled in by the runner, which owns the ConfigSnapshot
            run_index=run_index,
            final_output=final_report,
            trajectory=trajectory,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cost_usd=round(cost, 6),
            latency_s=time.monotonic() - t0,
            error=error,
        )


def _guess_model_from_env() -> str:
    try:
        from src.config import settings
        return settings.llm_model
    except Exception:
        return "claude-sonnet"


def extract_source_urls(text: str) -> set[str]:
    """Pull cited/retrieved source URLs out of tool output or report text."""
    urls = set(re.findall(r"source=(\S+)", text))
    urls |= set(re.findall(r"URL:\s*(\S+)", text))
    urls |= set(re.findall(r"\(source:\s*(\S+?)\)", text))
    return {u.rstrip(").,") for u in urls}
