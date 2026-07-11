import pytest

from agent_eval.runner import RunnerConfig, make_config_snapshot, run_suite
from agent_eval.schemas import RunResult, Task, Tier


def _task() -> Task:
    return Task(task_id="t1", prompt="p", tier=Tier.SINGLE_HOP, reference="r")


@pytest.mark.asyncio
async def test_retry_recovers_from_transient_failure():
    attempts = {"n": 0}

    class FlakyAdapter:
        name = "flaky"

        async def run(self, task, run_index, **params):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionError("transient network blip")
            return RunResult(task_id=task.task_id, config_id="", run_index=run_index, final_output="ok")

    adapter = FlakyAdapter()
    config = make_config_snapshot(adapter, model="fake-model")
    results = await run_suite([_task()], adapter, config, RunnerConfig(n_repeats=1, max_retries=1))

    assert attempts["n"] == 2
    assert results[0].ok
    assert results[0].final_output == "ok"


@pytest.mark.asyncio
async def test_retry_exhausted_still_reports_error():
    class AlwaysFailsAdapter:
        name = "always_fails"

        async def run(self, task, run_index, **params):
            raise ConnectionError("still down")

    adapter = AlwaysFailsAdapter()
    config = make_config_snapshot(adapter, model="fake-model")
    results = await run_suite([_task()], adapter, config, RunnerConfig(n_repeats=1, max_retries=2))

    assert not results[0].ok
    assert "attempt 3/3" in results[0].error


@pytest.mark.asyncio
async def test_no_retries_by_default_config_value_is_one():
    assert RunnerConfig().max_retries == 1
