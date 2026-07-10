"""
SQLite persistence for config snapshots, runs, and scores.

SQLite (not a heavier store) is the right choice here: this harness is a
single-machine CLI tool, result volumes are thousands-not-millions of rows,
and a single file gives you a zero-setup, git-diffable-by-export artifact
that's trivial to inspect with any SQLite browser. Flat columns hold every
field the comparison layer queries by; full pydantic objects are also stored
as JSON so nothing is lossy.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent_eval.schemas import (
    ConfigSnapshot,
    RunResult,
    ScoreResult,
    Task,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS config_snapshots (
    config_id TEXT PRIMARY KEY,
    adapter_name TEXT NOT NULL,
    adapter_params TEXT NOT NULL,
    model TEXT NOT NULL,
    harness_git_sha TEXT,
    target_git_sha TEXT,
    created_at REAL NOT NULL,
    label TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    config_id TEXT NOT NULL,
    run_index INTEGER NOT NULL,
    final_output TEXT NOT NULL,
    total_input_tokens INTEGER NOT NULL,
    total_output_tokens INTEGER NOT NULL,
    total_cost_usd REAL NOT NULL,
    latency_s REAL NOT NULL,
    error TEXT,
    started_at REAL NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_config ON runs(config_id);
CREATE INDEX IF NOT EXISTS idx_runs_task ON runs(task_id);

CREATE TABLE IF NOT EXISTS scores (
    run_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    config_id TEXT NOT NULL,
    format_ok INTEGER NOT NULL,
    citation_score REAL NOT NULL,
    groundedness_score REAL,
    judge_overall REAL,
    judge_model TEXT,
    composite_score REAL NOT NULL,
    step_count INTEGER NOT NULL,
    tool_call_count INTEGER NOT NULL,
    redundant_tool_calls INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scores_config ON scores(config_id);
CREATE INDEX IF NOT EXISTS idx_scores_task ON scores(task_id);
"""


class Store:
    def __init__(self, path: str | Path = "runs/agent_eval.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ── writes ───────────────────────────────────────────────────────────────

    def save_config(self, cfg: ConfigSnapshot) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO config_snapshots VALUES (?,?,?,?,?,?,?,?)",
            (cfg.config_id, cfg.adapter_name, json.dumps(cfg.adapter_params), cfg.model,
             cfg.harness_git_sha, cfg.target_git_sha, cfg.created_at, cfg.label),
        )
        self.conn.commit()

    def save_task(self, task: Task) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO tasks VALUES (?,?)",
            (task.task_id, task.model_dump_json()),
        )
        self.conn.commit()

    def save_run(self, run: RunResult) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run.run_id, run.task_id, run.config_id, run.run_index, run.final_output,
             run.total_input_tokens, run.total_output_tokens, run.total_cost_usd,
             run.latency_s, run.error, run.started_at, run.model_dump_json()),
        )
        self.conn.commit()

    def save_score(self, score: ScoreResult) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (score.run_id, score.task_id, score.config_id,
             int(score.programmatic.format_ok), score.programmatic.citation_score,
             score.programmatic.groundedness_score,
             score.judge.overall_score if score.judge else None,
             score.judge.judge_model if score.judge else None,
             score.composite_score,
             score.trajectory.step_count, score.trajectory.tool_call_count,
             score.trajectory.redundant_tool_calls, score.trajectory.total_tokens,
             score.model_dump_json()),
        )
        self.conn.commit()

    # ── reads ────────────────────────────────────────────────────────────────

    def get_configs(self) -> list[ConfigSnapshot]:
        rows = self.conn.execute("SELECT * FROM config_snapshots ORDER BY created_at").fetchall()
        return [
            ConfigSnapshot(
                config_id=r["config_id"], adapter_name=r["adapter_name"],
                adapter_params=json.loads(r["adapter_params"]), model=r["model"],
                harness_git_sha=r["harness_git_sha"], target_git_sha=r["target_git_sha"],
                created_at=r["created_at"], label=r["label"],
            ) for r in rows
        ]

    def get_runs(self, config_id: str) -> list[RunResult]:
        rows = self.conn.execute("SELECT raw_json FROM runs WHERE config_id=?", (config_id,)).fetchall()
        return [RunResult.model_validate_json(r["raw_json"]) for r in rows]

    def get_scores(self, config_id: str) -> list[ScoreResult]:
        rows = self.conn.execute("SELECT raw_json FROM scores WHERE config_id=?", (config_id,)).fetchall()
        return [ScoreResult.model_validate_json(r["raw_json"]) for r in rows]

    def get_tasks(self) -> list[Task]:
        rows = self.conn.execute("SELECT raw_json FROM tasks").fetchall()
        return [Task.model_validate_json(r["raw_json"]) for r in rows]
