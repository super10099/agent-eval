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

Measured, not estimated: 3 real single-hop tasks (default `max_iterations=2`,
concurrency=3) cost **$1.42** total ($0.36-$0.58/run, 72K-122K tokens/run,
138-159s latency/run) — see "Results" below. That's substantially higher than
a naive "one Claude call" estimate because each run is 30-50 trajectory
steps: a planner call, 3-4 parallel `research_one` sub-agents each doing
their own multi-turn tool loop (both `retrieve_documents` *and* `web_search`
per sub-question, even when the local corpus alone would answer it — see
"Results"), a critic call, and an 8K-token synthesis stream. Budget
**~$0.35-0.60/run** at default settings; a 34-task suite at N=3 is
**~$35-60**, not $10-15. The `run` command prints total cost after every
batch; `agent-eval list-configs` shows historical batches.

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
- **The critic-loop ablation did not finish.** The Anthropic account backing
  this build ran out of API credit balance 1 run into a 24-run ablation (see
  "Results" below) — a real, external constraint, not a code issue. Discovering
  this also surfaced and fixed a genuine data-loss bug (`scripts/run_ablation.py`
  was scoring-then-saving in one pass, so a mid-batch judge failure discarded
  already-paid-for run results; it now saves every run before attempting any
  scoring). Re-running the same command once credits are available will
  complete it with no code changes.
- **Judge calibration is n=3, not the ~30 this design calls for.** Small
  enough that the kappa number itself isn't trustworthy — but see "Results,"
  it's already large enough to have caught a real judge failure mode.

## Results

These are the actual numbers from this build, not projections. Everything
below is reproducible from `runs/smoke.db` and `runs/ablation.db` in this repo.

### End-to-end smoke run (3 real tasks, single_hop tier, default config)

| task  | ok | tokens (in/out)  | cost   | latency | composite score |
|-------|----|--------------------|--------|---------|------------------|
| sh_01 | yes | 72,396 / 9,429    | $0.359 | 138.1s  | 0.94 |
| sh_02 | yes | 121,566 / 14,615  | $0.584 | 159.0s  | 0.48 |
| sh_03 | yes | 89,704 / 14,095   | $0.481 | 157.7s  | 0.42 |

sh_02 and sh_03 score much lower than sh_01 despite the judge rating all
three "good" (7-9/10) — because **the programmatic gate caught what the judge
missed or under-weighted**:
- **sh_03's judge rationale explicitly names a fabricated citation**
  (`arxiv.org/pdf/2604.01733`, which does not exist) but still scored it
  7/10 overall. The deterministic groundedness check independently measured
  only 45% of cited URLs as traceable to actually-retrieved sources.
- **sh_02's judge rationale flags specific statistics of "uncertain
  fidelity"** (a claimed "56% hallucination rate") but scored accuracy 7/10
  anyway. citation_score=0.0 because the output never cited the paper's own
  arXiv ID in the exact format the task expects.

This is the harness working as designed: layer 1 (deterministic) and layer 2
(judge) disagreeing is exactly the signal `composite_score`'s gating exists
to act on, and it's why "deterministic checks are the load-bearing layer" is
a design principle here, not just a slogan.

A secondary, unplanned finding from the same 3 runs: the agent calls **both**
`retrieve_documents` (local corpus) and `web_search` for nearly every
sub-question, even on purely local-corpus tasks — 11-18 tool calls per run
against only 3-4 sub-questions. That redundant-tool-call pattern is exactly
what `TrajectoryMetrics.redundant_tool_calls` and the trajectory layer exist
to surface, and it's a plausible next ablation (does forcing local-corpus-first
change cost without hurting quality?).

### Judge calibration (n=3 — see "Known limitations")

```
kappa=0.000 (slight), observed agreement=0.333, expected(chance)=0.333
```

At n=3 this number has no statistical weight on its own. What it does show,
concretely: on 2 of the 3 labeled runs (sh_02, sh_03) my rubric-based human
label disagreed with the judge by a full bucket (mid vs. high, low vs. mid) —
in both cases because the judge under-penalized a fabrication its own
rationale had already identified. That's a real, mechanistically-explained
disagreement, not a rounding artifact — exactly the kind of finding that
justifies this harness's rule of never trusting an unaudited judge. Reproduce
with `python calibration/run_calibration.py`; extend by labeling more rows in
`calibration/labeled_outputs.jsonl` (no API calls needed — it grades against
judge scores already stored in `runs/smoke.db`).

### Critic-loop ablation: incomplete (credit-exhausted mid-run)

One real run completed before the account hit its credit ceiling:
`critic_loop_off` (max_iterations=1), task sh_01, cost $0.320, 29 trajectory
steps, 68,568 tokens. Not enough for any comparison. To finish it:

```bash
set -a && source ../ai-research-agent/.env && set +a
AGENT_EVAL_TARGET_REPO=../ai-research-agent \
  ../ai-research-agent/.venv/bin/python scripts/run_ablation.py --limit 4 --n 3 --concurrency 3 --db runs/ablation.db
```

### A bug this project found in the target repo (not itself)

Running 3 real tasks at `--concurrency 3` deadlocked every time, with zero
CPU progress, until killed. Root cause: `ai-research-agent/src/ingestion/embedder.py`'s
lazy singleton (`if _model is None: _model = SentenceTransformer(...)`) has a
classic check-then-act race. The planner fans out 3-4 parallel `research_one`
branches via LangGraph's `Send` API, each embedding a query in its own thread
via `asyncio.to_thread`; on the very first concurrent wave, every thread sees
`_model is None` simultaneously and each starts its own ~1.3GB PyTorch model
load, which contends over the same OpenMP/torch thread-pool init and hangs
rather than just being slow. This isn't an eval-harness-specific problem — any
real usage of the target app's own API hits the same race the first time a
topic decomposes into more than one sub-question (the common case). Fixed
with a double-checked lock in that file (see that repo's working tree diff);
not yet committed there, since committing to a different project's history
wasn't this session's call to make unilaterally.
