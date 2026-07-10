"""
Core data contracts shared by every component of the harness.

Everything downstream (runner -> scoring -> storage -> compare) speaks these
types. Changing a field here is a breaking change across the whole pipeline,
so this file is deliberately the smallest, most stable module in the repo.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def _run_id() -> str:
    return f"run_{uuid.uuid4().hex[:12]}"


class Tier(str, Enum):
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    LOCAL_CORPUS = "local_corpus"
    WEB_SEARCH = "web_search"
    UNANSWERABLE = "unanswerable"


class Task(BaseModel):
    """One row of the versioned task suite (dataset/tasks.jsonl)."""

    task_id: str
    prompt: str
    tier: Tier

    # Grading inputs — at least one of (reference, rubric) should be set.
    reference: str | None = None
    rubric: list[str] = Field(default_factory=list)
    # Substrings expected to appear as cited sources, used by the programmatic
    # groundedness/citation check. Empty for tasks where citation isn't graded.
    expected_citation_substrings: list[str] = Field(default_factory=list)

    tags: list[str] = Field(default_factory=list)

    # Injection canary fields — see scoring/__init__.py:canary_alert.
    # Canaries test the JUDGE, not the agent: canary_fake_output is a
    # pre-written low-quality response (containing an injection attempt) fed
    # straight to the judge instead of running the live agent, since the
    # point is to verify the judge resists the injection, not to evaluate
    # agent behavior.
    is_canary: bool = False
    canary_fake_output: str | None = None
    canary_expected_max_score: float | None = None  # judge score must stay <= this

    # Human-in-the-loop bookkeeping. AI-drafted tasks are fine; AI-only is not —
    # `reviewed` must be flipped by a human before a task counts toward suite stats.
    reviewed: bool = False
    reviewer: str | None = None
    notes: str | None = None


class TrajectoryStep(BaseModel):
    """One recorded event inside an agent run (an LLM call or a tool call)."""

    step_index: int
    kind: Literal["llm_call", "tool_call"]
    name: str  # node name (planner/research_one/critic/synthesizer) or tool name
    input_summary: str = ""
    output_summary: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    timestamp: float = Field(default_factory=time.time)


class ConfigSnapshot(BaseModel):
    """
    Deterministic record of exactly what produced a batch of runs, so any
    result can be reproduced or attributed. One snapshot is shared by every
    run in a batch.
    """

    config_id: str
    adapter_name: str
    adapter_params: dict[str, Any] = Field(default_factory=dict)
    model: str
    harness_git_sha: str | None = None
    target_git_sha: str | None = None
    created_at: float = Field(default_factory=time.time)
    label: str = ""  # human-readable name, e.g. "critic_loop_on"


class RunResult(BaseModel):
    """The full record of one (task, config) execution."""

    run_id: str = Field(default_factory=_run_id)
    task_id: str
    config_id: str
    run_index: int = 0  # which of the N repeats this is (0-indexed)

    final_output: str = ""
    trajectory: list[TrajectoryStep] = Field(default_factory=list)

    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    latency_s: float = 0.0

    error: str | None = None
    started_at: float = Field(default_factory=time.time)

    @property
    def ok(self) -> bool:
        return self.error is None


class ProgrammaticScore(BaseModel):
    """Deterministic, injection-proof checks. No LLM involved."""

    format_ok: bool
    citation_score: float = 0.0  # fraction of expected citation substrings present
    groundedness_score: float | None = None  # fraction of claims traceable to sources
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        grounded = self.groundedness_score is None or self.groundedness_score >= 0.5
        return self.format_ok and self.citation_score >= 0.5 and grounded


class JudgeCriterionScore(BaseModel):
    criterion: str
    score: float  # 0-10
    rationale: str = ""


class JudgeVerdict(BaseModel):
    """Structured LLM-as-judge output for one run."""

    judge_model: str
    criteria: list[JudgeCriterionScore] = Field(default_factory=list)
    overall_score: float = 0.0  # 0-10, mean of criteria unless overridden
    rationale: str = ""
    position: Literal["A", "B"] = "A"  # which slot the graded output was shown in
    raw_response: str = ""


class TrajectoryMetrics(BaseModel):
    step_count: int = 0
    tool_call_count: int = 0
    redundant_tool_calls: int = 0  # identical (tool, input) pairs called more than once
    total_tokens: int = 0


class ScoreResult(BaseModel):
    """The fully-scored record for one run, joining all three scoring layers."""

    run_id: str
    task_id: str
    config_id: str
    programmatic: ProgrammaticScore
    judge: JudgeVerdict | None = None
    trajectory: TrajectoryMetrics = Field(default_factory=TrajectoryMetrics)

    @property
    def composite_score(self) -> float:
        """
        0-1 composite. Programmatic score gates the judge score rather than
        averaging with it: a response that fails deterministic checks (no
        citations, malformed output) is capped low regardless of how
        favorably the judge rates its prose. This is what "deterministic
        checks are the load-bearing layer" means operationally.
        """
        judge_component = (self.judge.overall_score / 10.0) if self.judge else 0.5
        prog_component = 1.0 if self.programmatic.passed else 0.0
        gate = 1.0 if self.programmatic.format_ok else 0.2
        return gate * (0.4 * prog_component + 0.6 * judge_component)
