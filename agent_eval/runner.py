"""
The runner: executes N repeats of every task against one adapter/config,
bounded by a concurrency limit, and returns RunResults tagged with a
ConfigSnapshot so every batch is attributable and reproducible.

Agents are stochastic. A single run per task tells you almost nothing about
whether a prompt/model change helped or hurt — it's within the noise band.
N>=3 is the practical minimum; the regression comparison layer (storage/compare.py)
is what turns N repeats into a real statistical claim.
"""

from __future__ import annotations

import asyncio
import subprocess
import uuid
from dataclasses import dataclass

from agent_eval.adapter import AgentAdapter
from agent_eval.schemas import ConfigSnapshot, RunResult, Task


def _git_sha(cwd: str | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def make_config_snapshot(
    adapter: AgentAdapter,
    model: str,
    adapter_params: dict[str, object] | None = None,
    label: str = "",
    harness_repo_path: str | None = None,
    target_repo_path: str | None = None,
) -> ConfigSnapshot:
    return ConfigSnapshot(
        config_id=f"cfg_{uuid.uuid4().hex[:10]}",
        adapter_name=adapter.name,
        adapter_params=adapter_params or {},
        model=model,
        harness_git_sha=_git_sha(harness_repo_path),
        target_git_sha=_git_sha(target_repo_path),
        label=label or adapter.name,
    )


@dataclass
class RunnerConfig:
    n_repeats: int = 3
    concurrency: int = 4
    task_timeout_s: float = 300.0
    # Real agent infra (LLM APIs, Cohere, Tavily, a stalled embedding-model
    # download, ...) is flaky in ways that have nothing to do with the agent
    # under test being good or bad. One retry on timeout/exception absorbs
    # that noise instead of recording a transient network hiccup as an agent
    # failure and polluting the score distribution.
    max_retries: int = 1


async def _run_one(
    adapter: AgentAdapter,
    task: Task,
    run_index: int,
    config: ConfigSnapshot,
    params: dict[str, object],
    semaphore: asyncio.Semaphore,
    timeout_s: float,
    max_retries: int = 1,
) -> RunResult:
    async with semaphore:
        result: RunResult | None = None
        for attempt in range(max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    adapter.run(task, run_index, **params), timeout=timeout_s
                )
                break
            except asyncio.TimeoutError:
                result = RunResult(
                    task_id=task.task_id,
                    config_id=config.config_id,
                    run_index=run_index,
                    error=f"TimeoutError: exceeded {timeout_s}s (attempt {attempt + 1}/{max_retries + 1})",
                )
            except Exception as exc:  # adapter misconfiguration or unhandled crash
                result = RunResult(
                    task_id=task.task_id,
                    config_id=config.config_id,
                    run_index=run_index,
                    error=f"{type(exc).__name__}: {exc} (attempt {attempt + 1}/{max_retries + 1})",
                )
        result.config_id = config.config_id
        return result


async def run_suite(
    tasks: list[Task],
    adapter: AgentAdapter,
    config: ConfigSnapshot,
    runner_config: RunnerConfig = RunnerConfig(),
    adapter_params: dict[str, object] | None = None,
    progress_cb=None,
) -> list[RunResult]:
    """
    Run every task in `tasks` `runner_config.n_repeats` times against `adapter`,
    with at most `runner_config.concurrency` runs in flight at once.

    progress_cb(done, total), if given, is called after each run completes —
    useful for a CLI progress bar without coupling the runner to any UI.
    """
    params = adapter_params or {}
    semaphore = asyncio.Semaphore(runner_config.concurrency)
    total = len(tasks) * runner_config.n_repeats
    done = 0
    done_lock = asyncio.Lock()

    async def _wrapped(task: Task, run_index: int) -> RunResult:
        nonlocal done
        result = await _run_one(
            adapter, task, run_index, config, params, semaphore,
            runner_config.task_timeout_s, runner_config.max_retries,
        )
        if progress_cb:
            async with done_lock:
                done += 1
                progress_cb(done, total)
        return result

    coros = [
        _wrapped(task, run_index)
        for task in tasks
        for run_index in range(runner_config.n_repeats)
    ]
    return list(await asyncio.gather(*coros))
