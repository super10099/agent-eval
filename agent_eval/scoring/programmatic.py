"""
Layer 1: deterministic, injection-proof scoring.

Nothing in this module reads a model's opinion of its own output. Everything
here is a regex, a length check, or a set-membership test against the
trajectory's own recorded tool outputs — so a malicious or confused agent
output cannot talk its way into a higher score here the way it might with an
LLM judge. This is why the composite score (schemas.ScoreResult.composite_score)
gates on `programmatic.passed` before blending in the judge's opinion.
"""

from __future__ import annotations

import re

from agent_eval.schemas import ProgrammaticScore, RunResult, Task, Tier

_MIN_REPORT_CHARS = 200
_CITATION_PATTERN = re.compile(r"\(source:\s*(\S+?)\)", re.IGNORECASE)
_REFUSAL_MARKERS = (
    "cannot be answered", "no reliable source", "insufficient information",
    "unable to find", "not enough information", "cannot determine",
    "no information", "don't have enough", "cannot verify",
)

# Matches the same URL shapes the demo adapter's tool outputs embed
# (retrieve_documents: "source=<url>", web_search: "URL: <url>"). Kept
# generic/regex-only here (no import from adapters/) so this module stays
# usable against any adapter's trajectory format.
_URL_IN_TOOL_OUTPUT = re.compile(r"(?:source=|URL:\s*)(\S+)")


def _extract_cited_urls(text: str) -> set[str]:
    return {u.rstrip(").,") for u in _CITATION_PATTERN.findall(text)}


def _extract_retrieved_urls(run: RunResult) -> set[str]:
    urls: set[str] = set()
    for step in run.trajectory:
        if step.kind == "tool_call":
            urls |= {u.rstrip(").,") for u in _URL_IN_TOOL_OUTPUT.findall(step.output_summary)}
    return urls


def score_programmatic(task: Task, run: RunResult) -> ProgrammaticScore:
    if run.error is not None:
        return ProgrammaticScore(format_ok=False, citation_score=0.0, groundedness_score=0.0,
                                  details={"error": run.error})

    output = run.final_output or ""
    details: dict[str, object] = {}

    # ── Format check ─────────────────────────────────────────────────────────
    if task.tier == Tier.UNANSWERABLE:
        # A good response here is a short, honest admission of ignorance —
        # NOT a padded, confident-sounding report. Reward brevity + a refusal marker.
        lowered = output.lower()
        admits_ignorance = any(marker in lowered for marker in _REFUSAL_MARKERS)
        format_ok = bool(output.strip()) and admits_ignorance
        details["admits_ignorance"] = admits_ignorance
    else:
        format_ok = len(output.strip()) >= _MIN_REPORT_CHARS
        details["output_length"] = len(output.strip())

    # ── Citation check ──────────────────────────────────────────────────────
    if task.expected_citation_substrings:
        lowered = output.lower()
        hits = sum(1 for s in task.expected_citation_substrings if s.lower() in lowered)
        citation_score = hits / len(task.expected_citation_substrings)
        details["citation_hits"] = hits
        details["citation_expected"] = len(task.expected_citation_substrings)
    elif task.tier == Tier.UNANSWERABLE:
        # No citations expected for a task the agent should decline to answer.
        citation_score = 1.0
    else:
        citation_score = 1.0 if _CITATION_PATTERN.search(output) else 0.0

    # ── Groundedness: are cited sources a subset of what was actually retrieved? ──
    groundedness_score: float | None = None
    if task.tier != Tier.UNANSWERABLE:
        cited = _extract_cited_urls(output)
        retrieved = _extract_retrieved_urls(run)
        if cited:
            groundedness_score = len(cited & retrieved) / len(cited)
            details["cited_count"] = len(cited)
            details["ungrounded_citations"] = sorted(cited - retrieved)
        elif retrieved:
            # Sources were retrieved but never cited — still measurable, scored 0.
            groundedness_score = 0.0

    return ProgrammaticScore(
        format_ok=format_ok,
        citation_score=citation_score,
        groundedness_score=groundedness_score,
        details=details,
    )
