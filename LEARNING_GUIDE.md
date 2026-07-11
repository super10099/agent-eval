# How to digest this project

This maps every concept in the design doc to the exact code that implements
it, in the order I'd actually read it in. Budget ~2-3 hours for a first pass
that includes running things yourself, not just reading.

## 0. Run it before you read it (20 min)

Reading eval-harness code without seeing real output first is abstract in a
way that doesn't stick. Do this before anything else:

```bash
cd agent-eval
uv venv && uv pip install -e ".[dev]"
pytest -v                          # 46 tests, ~1s, no API keys needed
python calibration/run_calibration.py   # real kappa number, no API calls
sqlite3 runs/smoke.db "select task_id, composite_score from scores;"
```

Then read the "Results" section of [README.md](README.md) — it has three
real, explained numbers (a smoke run, a kappa calculation, and one honest
"this ran out of budget" status) that everything below exists to produce.

## 1. The contracts first (30 min) — [agent_eval/schemas.py](agent_eval/schemas.py)

Everything else in the repo is plumbing around these types. Read the whole
file; it's short. Two things worth slowing down on:

- **`Task` (line 31)**: notice `is_canary` / `canary_fake_output` /
  `canary_expected_max_score` live on the *same* model as ordinary graded
  tasks, not a separate schema. That's a deliberate choice — canaries flow
  through the exact same load/validate/score pipeline as real tasks, so
  there's no separate code path that could silently diverge or get skipped.
- **`ScoreResult.composite_score` (line 168)**: this is the one piece of
  business logic in an otherwise data-only file, and it's the single most
  important design decision in the project. Read the docstring, then read
  [agent_eval/scoring/programmatic.py:score_programmatic](agent_eval/scoring/programmatic.py#L45)
  to see what feeds `programmatic.passed`, then come back and trace through
  the gate math by hand for a case where `format_ok=True`,
  `groundedness_score=0.3`, `judge.overall_score=9`. (Answer: it scores low —
  ungrounded citations fail `passed` regardless of judge opinion. This is
  exactly what happened to real runs sh_02/sh_03 in the README results.)

**Why this ordering matters as a *design* lesson, not just a code-reading
one**: in most eval harnesses I've seen sketched, people start with "call
the judge, get a score." Here the judge is layer 2 of 3, and its output is
gated, not trusted. If you only remember one idea from this repo, make it
this one — see "The core idea" below.

## 2. The adapter boundary (20 min) — [agent_eval/adapter.py](agent_eval/adapter.py) then [adapters/langgraph_research_agent.py](adapters/langgraph_research_agent.py)

`adapter.py` is 36 lines — a `Protocol` with one method. That's the entire
integration surface between this harness and any agent it evaluates. Read it
first so you know what you're looking for in the real implementation.

Then read `langgraph_research_agent.py` top to bottom. It's the most
technically dense file in the repo because it's solving a real problem: the
target app never returns token usage or a structured trajectory from its
LangGraph state, so this file has to reconstruct both by monkeypatching the
Anthropic SDK. Three things to understand, in order:

1. **`_trajectory_ctx` (line ~64) + `contextvars`**: why a contextvar and not
   a plain module-level list. Run `python -c` mentally: if two concurrent
   `adapter.run()` calls both did `_buffer.append(step)` on a shared list,
   task A's trajectory would contain task B's tool calls. `ContextVar.set()`
   inside a coroutine only affects that coroutine's (and its children's)
   context — that's what makes concurrent runs safe without a lock.
2. **`_install_instrumentation` (line 95)**: patches `AsyncMessages.create`
   and `.stream` at the *class* level, once, process-wide — not per-instance.
   Notice the `_TracedStreamManager` wrapper class (~line 119): streaming
   responses don't return usage until `get_final_message()` is called after
   the stream closes, so capturing usage for a streamed call requires
   wrapping the whole async-context-manager protocol, not just the call.
3. **The real bug this surfaced**: read the README's "A bug this project
   found in the target repo" section, then read the diff in
   `../ai-research-agent/src/ingestion/embedder.py`. This is worth
   internalizing as a general lesson: running an agent under realistic
   concurrency (which an eval harness does, almost incidentally, by running
   N repeats in parallel) is a decent way to find concurrency bugs that
   single-request manual testing never triggers.

## 3. Scoring, in the order layers actually get less trustworthy (40 min)

Read these three in this order, not file order — the point is watching
"how much can go wrong" increase at each layer:

1. **[agent_eval/scoring/trajectory.py](agent_eval/scoring/trajectory.py)** (30
   lines). Purely arithmetic over the trajectory list. Nothing to distrust
   here — it's just counting.
2. **[agent_eval/scoring/programmatic.py](agent_eval/scoring/programmatic.py)**.
   Still deterministic, but now there's judgment in *what* to check:
   `_extract_cited_urls` vs `_extract_retrieved_urls` (lines 33-42) and the
   set-difference between them is the entire groundedness check. Notice this
   check can't be fooled by a persuasive-sounding fabrication — it doesn't
   read the text's meaning at all, it just asks "was this URL actually in a
   tool result." That's what "injection-proof" means concretely.
3. **[agent_eval/scoring/judge.py](agent_eval/scoring/judge.py)**. Now read
   the module docstring (lines 1-33) before any code — it explains three
   choices (pointwise vs pairwise, position-swapping, same-family judge risk)
   that the code alone won't make obvious. Then:
   - `_extract_json` (line 53): a hand-rolled brace-depth JSON extractor. I
     originally used a greedy regex (`\{.*\}`) here and it broke on real
     judge output — see the docstring for exactly how. This is a good
     concrete example of "the naive version works on your first test and
     breaks on real data."
   - `_pointwise_prompt` (line 92): read the "IMPORTANT" paragraph — this is
     the harness's prompt-level injection defense, tested against by the
     canaries in `dataset/canaries.jsonl`.
   - `judge_pairwise` (line 173): the position-swap logic. Trace through
     `test_judge_pairwise_detects_position_bias` in
     [tests/test_scoring_judge.py](tests/test_scoring_judge.py) with a pen —
     it's the clearest worked example of *why* swapping catches bias that a
     single ordering can't.

Then read [agent_eval/scoring/__init__.py](agent_eval/scoring/__init__.py) —
`score_run` (line 27) glues the three layers together, and `canary_alert`
(line 15) is the payoff: one boolean, computed from data you already have,
that tells you whether to trust anything the judge said.

## 4. Judge calibration (20 min) — [calibration/kappa.py](calibration/kappa.py)

Read `cohen_kappa` (line 53) and actually compute one example by hand — 4
items, 2 categories, work out observed vs. expected agreement yourself. The
"why not just % agreement" argument in the module docstring (lines 1-14)
only really lands once you've done this once. Then read
`calibration/labeled_outputs.jsonl` — those are real labels I wrote against
real judge output, with reasoning for each disagreement in the `notes`
field. The kappa=0.0 result at n=3 is too small to trust as a *number*, but
the two disagreements it's built from are real and worth reading closely:
both are cases of the judge's own stated rationale contradicting its own
numeric score (see README "Results").

## 5. Statistics that don't lie to you (30 min) — [agent_eval/storage/compare.py](agent_eval/storage/compare.py)

This is the file to read most carefully if you're rusty on the stats. Read
the module docstring first, then:

- `bootstrap_ci` (line 46): plain bootstrap, included mostly as a stepping
  stone to...
- `paired_bootstrap_diff` (line 80): this is the one that matters. The key
  line is resampling `shared` **task IDs**, not individual runs — read the
  comment above it, then look at `test_compare_no_significant_difference_on_noise`
  in [tests/test_compare.py](tests/test_compare.py) and
  `test_compare_detects_significant_improvement` right above it. Run both
  mentally: same task-level structure, different magnitude of difference,
  different `.significant` outcome. That's the whole mechanism.
- `pass_at_k` (line 124): the combinatorial formula
  `1 - C(n-c,k)/C(n,k)`. Don't just trust the docstring — verify
  `test_pass_at_k_known_values` by hand for the n=4,c=2,k=1 case. The
  intuition worth having afterward: a task that's right 3/5 times has mean
  accuracy 0.6 but pass@1 with only 1 sample averages to the same 0.6 — the
  metric only diverges from raw accuracy when you ask about *k>1* trials all
  succeeding, which is the reliability question raw accuracy can't answer.

## 6. How it all gets driven (20 min) — [agent_eval/runner.py](agent_eval/runner.py) then [agent_eval/cli.py](agent_eval/cli.py)

By this point runner.py should read as mostly unsurprising — semaphore-bounded
`asyncio.gather`, a retry loop (lines added after real runs hit transient
`APITimeoutError`s from Anthropic — see git history for why `max_retries`
exists), timeout handling. The one thing worth noting: `RunnerConfig` and
`ConfigSnapshot` are different types on purpose — one is "how to run" (not
persisted as part of a result's identity), the other is "what produced this
result" (persisted, hashed into every run). CLI is thin by design; skim it
last, mainly to see how the pieces above compose into `run` / `score` /
`compare`.

## 7. Where the story is still open

- **`scripts/run_ablation.py`** ran out of API credits 1 run into 24. The
  script itself is finished and tested (a real data-loss bug was found and
  fixed while debugging this — see git log), but the actual "critic loop
  costs X% more for Y% score" number the project brief asks for doesn't
  exist yet. Re-running it is one command (README "Results").
- **The dataset is unreviewed.** Every task has `reviewed: false`. Reading
  through `dataset/tasks.jsonl` yourself and flipping that flag (fixing
  anything wrong as you go) is real, valuable work that specifically can't
  be delegated back to AI — that's the point of the flag.
- **The judge and the agent share a model family.** If you want to see how
  much that matters, the honest experiment is swapping `judge.py`'s client
  for a different provider and re-running calibration — the code changes
  needed are contained to `judge.py`.

## The core idea, if you only take one thing from this project

Don't ask an LLM "was this good?" and record the answer. Ask three
differently-fallible questions (a regex, a rubric-following LLM, a step
counter), make the one that can't be talked into a wrong answer the veto
power over the ones that can, and keep a running receipt (kappa, canaries)
of how often the fallible one is actually wrong. That receipt is what turns
"the eval says 8/10" into a number you can defend in a design review.
