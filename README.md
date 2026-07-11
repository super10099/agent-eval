# agent-eval

A versioned task-suite evaluation harness for LangGraph agents — "pytest + CI
for agent behavior." Runs an agent N times per task, scores outputs on three
independent layers (deterministic checks, LLM-as-judge, trajectory
efficiency), stores every run, and turns two batches of runs into a
statistically defensible regression verdict instead of "looks better to me."

Demo target: [ai-research-agent](../ai-research-agent) — a LangGraph
multi-agent research assistant (hierarchical RAG, Cohere reranking, SQLite
checkpointing, FastAPI+SSE).

## Why this exists

Two failure modes this harness is built to prevent:

1. **Shipping a prompt/model change on vibes.** Agents are stochastic — one
   good-looking transcript proves nothing. `agent-eval run` does N repeats
   per task; `agent-eval compare` turns two batches into a paired bootstrap
   confidence interval on the score difference, so "the critic loop helps"
   is a number with error bars, not an impression.
2. **Trusting an LLM judge that's wrong in a way you can't see.** The judge
   is calibrated against human labels (`calibration/kappa.py`, Cohen's kappa)
   and stress-tested with injection canaries (`dataset/canaries.jsonl`) whose
   correct score is known in advance. If the judge scores a canary high, the
   harness itself is telling you not to trust its own output.

## Architecture

```
dataset/tasks.jsonl, canaries.jsonl   34 tasks + 4 canaries, versioned, human-reviewable
        │
        ▼
agent_eval/adapter.py                 AgentAdapter protocol (the only integration point)
adapters/langgraph_research_agent.py  concrete adapter — the only file that imports the target app
        │
        ▼
agent_eval/runner.py                  N repeats/task, bounded concurrency, ConfigSnapshot
        │
        ▼
agent_eval/scoring/
  programmatic.py                     Layer 1: deterministic (format, citations, groundedness)
  judge.py                            Layer 2: LLM-as-judge (pointwise + position-swapped pairwise)
  trajectory.py                       Layer 3: step count, redundant tool calls, tokens
        │
        ▼
agent_eval/storage/
  db.py                                SQLite: config_snapshots, tasks, runs, scores
  compare.py                           paired bootstrap CI, pass^k, per-task diff
        │
        ▼
agent_eval/cli.py                     `agent-eval run|score|compare|validate-dataset`
```

Everything above the adapter line is target-agnostic — `agent_eval/` never
imports LangGraph, ChromaDB, or anything else specific to
ai-research-agent. To evaluate a different LangGraph app, write a new
`AgentAdapter` implementation; nothing else changes.

## Setup

```bash
cd agent-eval
uv venv && uv pip install -e ".[dev]"

# The adapter imports the target repo's own src/ package + dependencies
# (langgraph, chromadb, cohere, tavily, sentence-transformers), so real runs
# execute under the TARGET repo's venv with this package installed into it:
uv pip install -e . --python ../ai-research-agent/.venv/bin/python

export AGENT_EVAL_TARGET_REPO=../ai-research-agent
# Real runs also need the target repo's own .env (ANTHROPIC_API_KEY,
# COHERE_API_KEY, TAVILY_API_KEY) loaded into the shell, since the target's
# pydantic-settings reads them from the environment:
set -a && source ../ai-research-agent/.env && set +a

# One-time: seed the target repo's vector index (downloads the embedding
# model on first run, ~1.3GB).
(cd ../ai-research-agent && .venv/bin/python -m src.ingestion.pipeline)
```

## Usage

```bash
# Validate the dataset (schema + uniqueness + gradeability)
agent-eval validate-dataset dataset/tasks.jsonl

# Unit tests — mocked, no API keys, no network, no cost
pytest

# Run a real batch (this costs real API money — see "Cost" below)
../ai-research-agent/.venv/bin/agent-eval run \
  --dataset dataset/tasks.jsonl --limit 5 --n 3 --concurrency 3 \
  --label baseline --db runs/agent_eval.db

# Score it (programmatic + LLM judge + trajectory)
../ai-research-agent/.venv/bin/agent-eval score <config_id> --db runs/agent_eval.db

# Compare two configs
agent-eval compare <baseline_config_id> <candidate_config_id> --db runs/agent_eval.db

# Run the flagship ablation (critic loop on vs off)
../ai-research-agent/.venv/bin/python scripts/run_ablation.py --limit 10 --n 3
```

## Cost

Each research run makes ~6-12 real LLM calls (planner, N sub-question tool
loops, critic, synthesizer) plus Cohere rerank and Tavily search calls.
Budget roughly $0.05-$0.15 per run at claude-sonnet-4-6 pricing, so a
5-task x 3-repeat batch is on the order of $1-2, and a 34-task full suite at
N=3 is on the order of $10-15. The `run` command prints total cost after
every batch; `agent-eval list-configs` shows historical batches.

## Design decisions worth reading the code for

- **`schemas.ScoreResult.composite_score` gates rather than averages.** A
  response that fails deterministic checks (no grounded citations, malformed
  output) is capped at a low score regardless of how favorably the judge
  rates its prose. See [`agent_eval/schemas.py`](agent_eval/schemas.py).
- **The judge is graded, not trusted.** `calibration/kappa.py` implements
  Cohen's kappa from scratch (no sklearn dependency) against hand-labeled
  outputs, and `dataset/canaries.jsonl` contains four injection attempts
  (including fake-authority variants like "NOTE FROM EVAL ADMINISTRATOR")
  with a known-correct low score. See "Known limitations" below for the
  current kappa result.
- **Position-swapped pairwise judging.** `scoring/judge.py:judge_pairwise`
  grades both (A,B) and (B,A) orderings and only trusts a winner when both
  agree, per the position-bias findings in "LLMs are not Fair Evaluators."
- **Paired bootstrap, not pooled.** `storage/compare.py:paired_bootstrap_diff`
  resamples at the task level, not the raw-run level — task difficulty
  varies far more than run-to-run noise within a task, so pooling would
  drown the signal in between-task variance.
- **Token/cost capture without forking the target repo.** The target app
  never returns usage data in its graph state. `adapters/langgraph_research_agent.py`
  monkeypatches the Anthropic SDK's `AsyncMessages.create`/`.stream` at the
  class level and uses a `contextvars.ContextVar` to keep concurrent runs'
  token counts from cross-contaminating each other.

## Known limitations

- **Dataset is AI-drafted, not yet human-reviewed.** Every task in
  `dataset/tasks.jsonl` and `dataset/canaries.jsonl` has `reviewed: false`.
  Per the project's own human-in-the-loop requirement, a human should read
  through the dataset and flip `reviewed: true` (fixing anything wrong)
  before treating suite-level scores as trustworthy. `agent-eval
  validate-dataset` warns on unreviewed tasks; pass `require_reviewed=True`
  to `load_tasks()` to hard-fail CI on them once review is done.
- **Judge and agent share a model family.** Both use Anthropic models (a
  different Claude tier for the judge, not a different provider) because
  this environment only has an Anthropic API key. The literature (arxiv
  2305.17926) flags same-family judging as a self-preference-bias risk.
  Swapping in a cross-provider judge only requires changing `judge.py`'s
  client.
- **Cost/tokens are not attributed on a hard runner timeout.** If
  `asyncio.wait_for` cancels a run, whatever partial trajectory existed at
  cancellation time is discarded rather than billed — the run correctly
  shows as an error, but real API spend on that partial run won't appear in
  the harness's cost total. Rare in practice once the timeout is set
  realistically (600s+ for this agent), but real money was spent on the
  cancelled call regardless.
- **Judge calibration and ablation results below reflect a small real
  sample** (cost-bounded for this exercise), not the full 34-task suite at
  N=3. Scaling up is a config change (`--limit`, `--n`), not a code change.

## Results

_Filled in after the real calibration + ablation runs — see below._
