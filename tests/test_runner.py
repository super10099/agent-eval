import asyncio

import pytest

from agent_eval.runner import RunnerConfig, make_config_snapshot, run_suite
from agent_eval.schemas import Task, Tier
from tests.fakes import FakeAdapter


def _tasks(n: int) -> list[Task]:
    return [Task(task_id=f"t{i}", prompt="p", tier=Tier.SINGLE_HOP, reference="r") for i in range(n)]


@pytest.mark.asyncio
async def test_run_suite_n_repeats():
    adapter = FakeAdapter()
    tasks = _tasks(3)
    config = make_config_snapshot(adapter, model="fake-model")
    results = await run_suite(tasks, adapter, config, RunnerConfig(n_repeats=4, concurrency=2))
    assert len(results) == 12
    assert all(r.config_id == config.config_id for r in results)
    # every task got exactly 4 repeats, run_index 0..3
    for i in range(3):
        indices = sorted(r.run_index for r in results if r.task_id == f"t{i}")
        assert indices == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_run_suite_respects_concurrency_limit():
    concurrency = 2
    in_flight = 0
    max_in_flight = 0
    lock = asyncio.Lock()

    async def slow_run(task, run_index, **params):
        nonlocal in_flight, max_in_flight
        async with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        async with lock:
            in_flight -= 1
        from agent_eval.schemas import RunResult
        return RunResult(task_id=task.task_id, config_id="", run_index=run_index, final_output="ok")

    class SlowAdapter:
        name = "slow"
        run = staticmethod(slow_run)

    adapter = SlowAdapter()
    tasks = _tasks(6)
    config = make_config_snapshot(adapter, model="fake-model")
    await run_suite(tasks, adapter, config, RunnerConfig(n_repeats=1, concurrency=concurrency))
    assert max_in_flight <= concurrency


@pytest.mark.asyncio
async def test_run_suite_isolates_errors():
    tasks = _tasks(3)
    outputs = {"t1": RuntimeError("boom")}
    adapter = FakeAdapter(outputs=outputs)
    config = make_config_snapshot(adapter, model="fake-model")
    results = await run_suite(tasks, adapter, config, RunnerConfig(n_repeats=1, concurrency=4))

    by_task = {r.task_id: r for r in results}
    assert by_task["t0"].ok
    assert not by_task["t1"].ok
    assert "boom" in by_task["t1"].error
    assert by_task["t2"].ok


@pytest.mark.asyncio
async def test_run_suite_timeout():
    adapter = FakeAdapter(delay_s=0.2)
    tasks = _tasks(1)
    config = make_config_snapshot(adapter, model="fake-model")
    results = await run_suite(
        tasks, adapter, config, RunnerConfig(n_repeats=1, concurrency=1, task_timeout_s=0.05)
    )
    assert not results[0].ok
    assert "Timeout" in results[0].error
