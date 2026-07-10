"""
Regression comparison: turn two batches of runs (a baseline config and a
candidate config) into a statistically defensible verdict instead of "0.71
vs 0.68, ship it."

Two techniques, both standard in the agent-eval literature this project
cites:

1. Paired bootstrap CI on the score difference (arxiv 2411.00640, "Adding
   Error Bars to Evals"). Pairing by task_id matters — task difficulty
   varies a lot more than run-to-run noise within a task, so comparing
   unpaired distributions would drown the signal you actually care about
   in between-task variance you don't.

2. pass^k (arxiv 2406.12045, tau-bench): the probability that k independently
   sampled runs of the SAME task all succeed. A high mean score with low
   pass^k means the agent is right on average but not reliably right on any
   given call — a distinction plain accuracy hides completely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from agent_eval.schemas import ScoreResult


def _scores_by_task(scores: list[ScoreResult]) -> dict[str, list[float]]:
    by_task: dict[str, list[float]] = {}
    for s in scores:
        by_task.setdefault(s.task_id, []).append(s.composite_score)
    return by_task


@dataclass
class BootstrapResult:
    mean: float
    ci_low: float
    ci_high: float
    n_boot: int


def bootstrap_ci(values: list[float], n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> BootstrapResult:
    """Simple (unpaired) bootstrap CI over a flat list of scores."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return BootstrapResult(mean=0.0, ci_low=0.0, ci_high=0.0, n_boot=n_boot)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)
    ])
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    return BootstrapResult(
        mean=float(arr.mean()),
        ci_low=float(np.quantile(boot_means, lo_q)),
        ci_high=float(np.quantile(boot_means, hi_q)),
        n_boot=n_boot,
    )


@dataclass
class PairedDiffResult:
    mean_diff: float          # mean(candidate) - mean(baseline), per-task-paired
    ci_low: float
    ci_high: float
    n_boot: int
    n_shared_tasks: int
    significant: bool         # True iff the CI excludes 0

    @property
    def direction(self) -> str:
        if not self.significant:
            return "no significant difference"
        return "candidate better" if self.mean_diff > 0 else "candidate worse"


def paired_bootstrap_diff(
    baseline: list[ScoreResult],
    candidate: list[ScoreResult],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> PairedDiffResult:
    """
    Paired-by-task bootstrap over the *difference* in mean composite score.

    Each bootstrap iteration resamples tasks (with replacement) from the set
    of tasks present in BOTH batches; for each resampled task we take the
    per-task mean composite score in each batch, then average the per-task
    differences over the resample. This respects task-level pairing rather
    than pooling all runs into one undifferentiated distribution.
    """
    base_by_task = _scores_by_task(baseline)
    cand_by_task = _scores_by_task(candidate)
    shared = sorted(set(base_by_task) & set(cand_by_task))

    if not shared:
        return PairedDiffResult(0.0, 0.0, 0.0, n_boot, 0, False)

    base_task_means = np.array([np.mean(base_by_task[t]) for t in shared])
    cand_task_means = np.array([np.mean(cand_by_task[t]) for t in shared])
    per_task_diff = cand_task_means - base_task_means

    rng = np.random.default_rng(seed)
    n = len(shared)
    boot_diffs = np.array([
        rng.choice(per_task_diff, size=n, replace=True).mean() for _ in range(n_boot)
    ])

    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    ci_low, ci_high = float(np.quantile(boot_diffs, lo_q)), float(np.quantile(boot_diffs, hi_q))

    return PairedDiffResult(
        mean_diff=float(per_task_diff.mean()),
        ci_low=ci_low, ci_high=ci_high, n_boot=n_boot,
        n_shared_tasks=n,
        significant=(ci_low > 0) or (ci_high < 0),
    )


def pass_at_k(successes: list[bool], k: int) -> float:
    """
    Unbiased pass^k estimator (Chen et al. / Codex, adopted by tau-bench for
    agent reliability): probability that k independently sampled trials from
    this task's N total trials are ALL successes.

        pass^k = 1 - C(n-c, k) / C(n, k)

    where n = total trials, c = number of successful trials. Averaging this
    per-task (not just taking raw mean success rate) is what distinguishes
    "usually right" from "reliably right."
    """
    n = len(successes)
    c = sum(successes)
    if n == 0 or k > n:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (comb(n - c, k) / comb(n, k))


@dataclass
class TaskDiffRow:
    task_id: str
    baseline_mean: float
    candidate_mean: float
    diff: float
    baseline_n: int
    candidate_n: int


@dataclass
class ComparisonReport:
    baseline_config_id: str
    candidate_config_id: str
    overall: PairedDiffResult
    per_task: list[TaskDiffRow]
    pass_at_k: dict[str, float] = field(default_factory=dict)  # {"baseline@k=1": ..., "candidate@k=1": ...}


def compare(
    baseline: list[ScoreResult],
    candidate: list[ScoreResult],
    baseline_config_id: str,
    candidate_config_id: str,
    k: int = 1,
    success_threshold: float = 0.5,
    n_boot: int = 2000,
) -> ComparisonReport:
    overall = paired_bootstrap_diff(baseline, candidate, n_boot=n_boot)

    base_by_task = _scores_by_task(baseline)
    cand_by_task = _scores_by_task(candidate)
    shared = sorted(set(base_by_task) & set(cand_by_task))
    per_task = [
        TaskDiffRow(
            task_id=t,
            baseline_mean=float(np.mean(base_by_task[t])),
            candidate_mean=float(np.mean(cand_by_task[t])),
            diff=float(np.mean(cand_by_task[t]) - np.mean(base_by_task[t])),
            baseline_n=len(base_by_task[t]),
            candidate_n=len(cand_by_task[t]),
        )
        for t in shared
    ]

    def _pass_k(by_task: dict[str, list[float]]) -> float:
        per_task_pk = [
            pass_at_k([v >= success_threshold for v in vals], k=min(k, len(vals)))
            for vals in by_task.values() if vals
        ]
        return float(np.mean(per_task_pk)) if per_task_pk else 0.0

    pass_k = {
        f"baseline@k={k}": _pass_k(base_by_task),
        f"candidate@k={k}": _pass_k(cand_by_task),
    }

    return ComparisonReport(
        baseline_config_id=baseline_config_id,
        candidate_config_id=candidate_config_id,
        overall=overall,
        per_task=per_task,
        pass_at_k=pass_k,
    )
