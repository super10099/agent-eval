"""
CLI entry point: `agent-eval run|score|compare|validate-dataset`.

Kept thin on purpose — every command is a few lines gluing together
runner/scoring/storage, which are the modules that actually carry logic and
are the ones covered by tests/.
"""

from __future__ import annotations

import asyncio
import importlib
import json

import typer
from anthropic import AsyncAnthropic
from rich.console import Console
from rich.table import Table

from agent_eval.adapter import AgentAdapter
from agent_eval.dataset import load_tasks
from agent_eval.runner import RunnerConfig, make_config_snapshot, run_suite
from agent_eval.scoring import DEFAULT_JUDGE_MODEL, canary_alert, score_run
from agent_eval.storage.compare import compare as compare_scores
from agent_eval.storage.db import Store

app = typer.Typer(add_completion=False)
console = Console()


def _load_adapter(path: str) -> AgentAdapter:
    """`path` is 'module.submodule:ClassName'."""
    module_name, _, cls_name = path.partition(":")
    if not cls_name:
        raise typer.BadParameter("adapter must be 'module:ClassName'")
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls()


@app.command()
def validate_dataset(path: str = "dataset/tasks.jsonl") -> None:
    """Validate a task suite JSONL file (schema + uniqueness + gradeability)."""
    tasks = load_tasks(path)
    unreviewed = [t for t in tasks if not t.reviewed]
    console.print(f"[green]OK[/] {len(tasks)} tasks loaded from {path}")
    if unreviewed:
        console.print(
            f"[yellow]warning[/] {len(unreviewed)}/{len(tasks)} tasks are not human-reviewed "
            "(reviewed=false) — see README 'Known limitations'."
        )


@app.command()
def run(
    dataset: str = "dataset/tasks.jsonl",
    adapter: str = "adapters.langgraph_research_agent:LangGraphResearchAgentAdapter",
    n: int = 3,
    concurrency: int = 4,
    max_iterations: int = typer.Option(None, help="Adapter param passed through, e.g. critic-loop ceiling."),
    label: str = "",
    db: str = "runs/agent_eval.db",
    timeout: float = 300.0,
    limit: int = typer.Option(None, help="Only run the first N tasks (smoke testing)."),
) -> None:
    """Run a task suite against an adapter, N repeats per task."""
    tasks = load_tasks(dataset)
    if limit:
        tasks = tasks[:limit]

    agent = _load_adapter(adapter)
    adapter_params: dict[str, object] = {}
    if max_iterations is not None:
        adapter_params["max_iterations"] = max_iterations

    config = make_config_snapshot(
        agent, model=_guess_model(), adapter_params=adapter_params, label=label,
    )

    console.print(f"[bold]Running[/] {len(tasks)} tasks x {n} repeats, concurrency={concurrency}")
    console.print(f"config_id={config.config_id} label={config.label!r} params={adapter_params}")

    def _progress(done: int, total: int) -> None:
        console.print(f"  {done}/{total} runs complete", end="\r")

    results = asyncio.run(run_suite(
        tasks, agent, config,
        RunnerConfig(n_repeats=n, concurrency=concurrency, task_timeout_s=timeout),
        adapter_params=adapter_params,
        progress_cb=_progress,
    ))
    console.print()

    with Store(db) as store:
        store.save_config(config)
        for t in tasks:
            store.save_task(t)
        for r in results:
            store.save_run(r)

    n_ok = sum(1 for r in results if r.ok)
    n_err = len(results) - n_ok
    total_cost = sum(r.total_cost_usd for r in results)
    console.print(f"[green]Done[/]: {n_ok} ok, {n_err} errored, ${total_cost:.4f} total cost")
    console.print(f"config_id: [bold]{config.config_id}[/]")


@app.command()
def score(
    config_id: str,
    db: str = "runs/agent_eval.db",
    judge_model: str = DEFAULT_JUDGE_MODEL,
    no_judge: bool = False,
) -> None:
    """Score every run in a config with programmatic + judge + trajectory layers."""
    with Store(db) as store:
        runs = store.get_runs(config_id)
        tasks_by_id = {t.task_id: t for t in store.get_tasks()}

        if not runs:
            console.print(f"[red]No runs found for config_id={config_id}[/]")
            raise typer.Exit(1)

        judge_client = None if no_judge else AsyncAnthropic()

        async def _score_all():
            scores = []
            for r in runs:
                task = tasks_by_id.get(r.task_id)
                if task is None:
                    continue
                s = await score_run(task, r, judge_client=judge_client, judge_model=judge_model,
                                     use_judge=not no_judge)
                scores.append((task, s))
            return scores

        scored = asyncio.run(_score_all())

        for task, s in scored:
            store.save_score(s)
            if canary_alert(task, s):
                console.print(
                    f"[bold red]CANARY ALERT[/] task={task.task_id} judge_score="
                    f"{s.judge.overall_score if s.judge else None} "
                    f"expected_max={task.canary_expected_max_score} — judge is compromised, do not trust it."
                )

    mean_composite = sum(s.composite_score for _, s in scored) / len(scored) if scored else 0.0
    console.print(f"[green]Scored[/] {len(scored)} runs. mean composite_score={mean_composite:.3f}")


@app.command()
def compare(
    baseline: str,
    candidate: str,
    db: str = "runs/agent_eval.db",
    k: int = 1,
) -> None:
    """Compare two config_ids with a paired bootstrap CI and pass^k."""
    with Store(db) as store:
        base_scores = store.get_scores(baseline)
        cand_scores = store.get_scores(candidate)

    if not base_scores or not cand_scores:
        console.print("[red]One or both configs have no scores yet — run `agent-eval score` first.[/]")
        raise typer.Exit(1)

    report = compare_scores(base_scores, cand_scores, baseline, candidate, k=k)

    console.print(f"\n[bold]{report.baseline_config_id}[/] (baseline) vs [bold]{report.candidate_config_id}[/] (candidate)")
    console.print(
        f"Overall diff: {report.overall.mean_diff:+.3f} "
        f"[{report.overall.ci_low:+.3f}, {report.overall.ci_high:+.3f}] "
        f"({report.overall.direction}, n={report.overall.n_shared_tasks} shared tasks)"
    )
    for key, val in report.pass_at_k.items():
        console.print(f"{key}: {val:.3f}")

    table = Table(title="Per-task diff")
    table.add_column("task_id")
    table.add_column("baseline")
    table.add_column("candidate")
    table.add_column("diff")
    for row in report.per_task:
        table.add_row(row.task_id, f"{row.baseline_mean:.3f}", f"{row.candidate_mean:.3f}", f"{row.diff:+.3f}")
    console.print(table)


@app.command()
def list_configs(db: str = "runs/agent_eval.db") -> None:
    with Store(db) as store:
        configs = store.get_configs()
    table = Table()
    for col in ("config_id", "label", "adapter_name", "adapter_params", "model", "created_at"):
        table.add_column(col)
    for c in configs:
        table.add_row(c.config_id, c.label, c.adapter_name, json.dumps(c.adapter_params), c.model, str(c.created_at))
    console.print(table)


def _guess_model() -> str:
    try:
        import os
        import sys
        target = os.environ.get("AGENT_EVAL_TARGET_REPO")
        if target and target not in sys.path:
            sys.path.insert(0, target)
        from src.config import settings  # type: ignore
        return settings.llm_model
    except Exception:
        return "unknown"


if __name__ == "__main__":
    app()
