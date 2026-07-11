"""
Runs the harness's flagship ablation: does the critic->researcher loop
(max_iterations=2, the target repo's default) actually earn its keep over
skipping it (max_iterations=1, single research pass -> straight to synthesis)?

Usage (from agent-eval/, using the TARGET REPO's venv so langgraph/chromadb/
etc. are importable):

    AGENT_EVAL_TARGET_REPO=../ai-research-agent \
    ../ai-research-agent/.venv/bin/python scripts/run_ablation.py \
        --n 3 --limit 10 --db runs/ablation.db

This is a real, API-metered run (both conditions call the live Anthropic /
Cohere / Tavily APIs). --limit bounds task count and therefore cost.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anthropic import AsyncAnthropic
from rich.console import Console
from rich.table import Table

from agent_eval.dataset import load_tasks
from agent_eval.runner import RunnerConfig, make_config_snapshot, run_suite
from agent_eval.scoring import score_run
from agent_eval.storage.compare import compare
from agent_eval.storage.db import Store

console = Console()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/tasks.jsonl")
    parser.add_argument("--n", type=int, default=3, help="repeats per task per condition")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=10, help="task count cap (cost control)")
    parser.add_argument("--db", default="runs/ablation.db")
    parser.add_argument("--tiers", nargs="*", default=["single_hop", "local_corpus", "multi_hop"],
                         help="only ablate on tiers where the critic loop can plausibly matter")
    args = parser.parse_args()

    from adapters.langgraph_research_agent import LangGraphResearchAgentAdapter

    all_tasks = load_tasks(args.dataset)
    by_tier: dict[str, list] = {}
    for t in all_tasks:
        if t.tier.value in args.tiers:
            by_tier.setdefault(t.tier.value, []).append(t)
    # Round-robin across tiers instead of filter+slice, so a small --limit still
    # gets tier diversity rather than just the first N rows of the dataset file
    # (which happen to all be single_hop, since the file groups tasks by tier).
    tasks = []
    for group in zip(*(by_tier[t] for t in args.tiers if t in by_tier)):
        tasks.extend(group)
        if len(tasks) >= args.limit:
            break
    tasks = tasks[: args.limit]
    console.print(f"Ablating over {len(tasks)} tasks x {args.n} repeats x 2 conditions "
                  f"= {len(tasks) * args.n * 2} total agent runs.")

    store = Store(args.db)
    judge_client = AsyncAnthropic()

    async def run_condition(label: str, max_iterations: int):
        adapter = LangGraphResearchAgentAdapter()
        config = make_config_snapshot(
            adapter, model="claude-sonnet-4-6",
            adapter_params={"max_iterations": max_iterations}, label=label,
            target_repo_path="../ai-research-agent",
        )
        console.print(f"\n[bold]{label}[/] config_id={config.config_id}")
        results = await run_suite(
            tasks, adapter, config,
            RunnerConfig(n_repeats=args.n, concurrency=args.concurrency, task_timeout_s=600),
            adapter_params={"max_iterations": max_iterations},
            progress_cb=lambda d, t: console.print(f"  {d}/{t}", end="\r"),
        )
        console.print()

        # Persist every real (paid-for) agent run BEFORE attempting any judge
        # scoring. Scoring is a separate, independently-failable pass — a judge
        # API error (rate limit, exhausted credits, malformed JSON) must never
        # cost us the underlying run data we already paid Anthropic/Cohere/
        # Tavily for. run_suite() itself can take many minutes of real API
        # spend; losing that to an unrelated downstream failure is the kind of
        # bug an eval harness exists to not have.
        store.save_config(config)
        for t in tasks:
            store.save_task(t)
        for r in results:
            store.save_run(r)

        scores = []
        for r in results:
            task = next(t for t in tasks if t.task_id == r.task_id)
            try:
                s = await score_run(task, r, judge_client=judge_client)
            except Exception as exc:
                console.print(f"  [yellow]judge scoring failed for {r.run_id} ({r.task_id}): "
                               f"{type(exc).__name__}: {exc}[/]")
                continue
            store.save_score(s)
            scores.append(s)
        if len(scores) < len(results):
            console.print(f"  [yellow]{len(results) - len(scores)}/{len(results)} runs could not be "
                           f"judge-scored — re-run `agent-eval score {config.config_id} --db {args.db}` "
                           "once the judge is available again.[/]")
        n_ok = sum(1 for r in results if r.ok)
        cost = sum(r.total_cost_usd for r in results)
        tokens = sum(r.total_input_tokens + r.total_output_tokens for r in results)
        console.print(f"  ok={n_ok}/{len(results)} cost=${cost:.4f} tokens={tokens}")
        return config, results, scores

    off_config, off_results, off_scores = await run_condition("critic_loop_off", max_iterations=1)
    on_config, on_results, on_scores = await run_condition("critic_loop_on", max_iterations=2)

    report = compare(off_scores, on_scores, off_config.config_id, on_config.config_id, k=1)

    off_cost = sum(r.total_cost_usd for r in off_results)
    on_cost = sum(r.total_cost_usd for r in on_results)
    off_tokens = sum(r.total_input_tokens + r.total_output_tokens for r in off_results)
    on_tokens = sum(r.total_input_tokens + r.total_output_tokens for r in on_results)
    token_delta_pct = ((on_tokens - off_tokens) / off_tokens * 100) if off_tokens else 0.0

    console.print("\n[bold underline]Ablation result: critic loop on vs off[/]")
    console.print(f"Tokens: off={off_tokens} on={on_tokens} ({token_delta_pct:+.1f}%)")
    console.print(f"Cost:   off=${off_cost:.4f} on=${on_cost:.4f}")
    console.print(
        f"Score:  {report.overall.mean_diff:+.3f} composite "
        f"[{report.overall.ci_low:+.3f}, {report.overall.ci_high:+.3f}] "
        f"({report.overall.direction})"
    )

    table = Table(title="Per-task composite score: off -> on")
    table.add_column("task_id")
    table.add_column("off")
    table.add_column("on")
    table.add_column("diff")
    for row in report.per_task:
        table.add_row(row.task_id, f"{row.baseline_mean:.3f}", f"{row.candidate_mean:.3f}", f"{row.diff:+.3f}")
    console.print(table)

    store.close()
    console.print(f"\nconfig_ids for later: off={off_config.config_id} on={on_config.config_id}")
    console.print(f"Re-run comparison anytime: agent-eval compare {off_config.config_id} {on_config.config_id} --db {args.db}")


if __name__ == "__main__":
    asyncio.run(main())
