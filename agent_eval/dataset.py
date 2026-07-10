"""Load and validate the versioned task suite (JSONL, one Task per line)."""

from __future__ import annotations

import json
from pathlib import Path

from agent_eval.schemas import Task


class DatasetError(ValueError):
    pass


def load_tasks(path: str | Path, require_reviewed: bool = False) -> list[Task]:
    path = Path(path)
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    with path.open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                task = Task.model_validate(raw)
            except Exception as exc:
                raise DatasetError(f"{path}:{line_no}: invalid task — {exc}") from exc

            if task.task_id in seen_ids:
                raise DatasetError(f"{path}:{line_no}: duplicate task_id '{task.task_id}'")
            seen_ids.add(task.task_id)

            if not task.is_canary and not task.reference and not task.rubric:
                raise DatasetError(
                    f"{path}:{line_no}: task '{task.task_id}' has neither reference nor "
                    "rubric — ungradeable"
                )

            if require_reviewed and not task.reviewed:
                raise DatasetError(
                    f"{path}:{line_no}: task '{task.task_id}' is not human-reviewed "
                    "(reviewed=false) — refusing to run with --require-reviewed"
                )

            tasks.append(task)

    return tasks
