"""
The adapter boundary: the one interface every target agent must implement to
be evaluable by this harness. Keeping this protocol tiny is the whole point —
"plugs into any LangGraph app" only works if the harness never imports
anything from the target app directly.
"""

from __future__ import annotations

from typing import Protocol

from agent_eval.schemas import RunResult, Task


class AgentAdapter(Protocol):
    """
    Implement this against your own agent to make it evaluable.

    A conforming adapter owns all target-app-specific concerns: building the
    graph, running it to completion, and translating its internal state into
    a RunResult (trajectory, tokens, cost, final_output). The harness core
    never imports LangGraph, ChromaDB, or any target-app dependency — only
    concrete adapters do (see adapters/langgraph_research_agent.py).
    """

    name: str

    async def run(self, task: Task, run_index: int, **params: object) -> RunResult:
        """
        Execute the target agent once on `task` and return a populated
        RunResult. Must not raise for ordinary agent failures (bad output,
        malformed JSON, tool error) — set RunResult.error instead so the
        runner can continue the batch. Raising is reserved for adapter
        misconfiguration (missing API key, target repo not importable).
        """
        ...
