"""Tests for the scheduler.

No process is ever launched here.  The queue takes a "spawner", and these
tests inject a fake one that records what the queue asked for instead of
running anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

import pytest

from orthobinder.engines.base import Job
from orthobinder.scheduler.gpus import (
    GpuStatus,
    NvidiaSmiNotFound,
    detect_free_gpus,
    free_gpu_indices,
    parse_gpu_status,
    query_gpus,
)
from orthobinder.scheduler.queue import JobQueue


class FakeProcess:
    """A process-like object that records what the queue did to it."""

    def __init__(self, returncode: int = 0, polls: int = 1) -> None:
        self.returncode = returncode
        self._remaining = polls
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self._remaining > 0:
            self._remaining -= 1
            return None
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self._remaining = 0
        self.returncode = -15

    def kill(self) -> None:  # pragma: no cover - the queue must never call this
        self.killed = True


class Spawner:
    """Records the jobs the queue started."""

    def __init__(self, returncode: int = 0, polls: int = 1) -> None:
        self.returncode = returncode
        self.polls = polls
        self.processes: list[FakeProcess] = []
        self.calls: list[tuple[Job, dict[str, str]]] = []
        self.alive = 0
        self.max_alive = 0

    def __call__(
        self, job: Job, env: Mapping[str, str], log: TextIO
    ) -> FakeProcess:
        self.calls.append((job, dict(env)))
        process = FakeProcess(returncode=self.returncode, polls=self.polls)
        original_poll = process.poll

        def poll() -> int | None:
            value = original_poll()
            if value is not None and not getattr(process, "_counted", False):
                process._counted = True  # type: ignore[attr-defined]
                self.alive -= 1
            return value

        process.poll = poll  # type: ignore[method-assign]
        self.processes.append(process)
        self.alive += 1
        self.max_alive = max(self.max_alive, self.alive)
        return process


def _job(tmp_path: Path, name: str, gpu: str | None = "0", workdir: str | None = None) -> Job:
    return Job(
        engine="test-engine",
        workdir=tmp_path / (workdir or name),
        argv=("true",),
        env={},
        gpu=gpu,
        name=name,
        shard=name,
    )


# --------------------------------------------------------------------------
# GPU detection
# --------------------------------------------------------------------------


def test_the_free_rule_is_the_strict_one():
    """Less than 2048 MiB used AND no utilisation at all."""
    assert GpuStatus(0, "card", 0, 40960, 0).is_free()
    assert GpuStatus(0, "card", 2047, 40960, 0).is_free()
    # Exactly at the limit is not free.
    assert not GpuStatus(0, "card", 2048, 40960, 0).is_free()
    # Any utilisation means the card is busy, even a tiny amount.
    assert not GpuStatus(0, "card", 100, 40960, 1).is_free()
    assert not GpuStatus(0, "card", 40000, 40960, 0).is_free()


def test_free_gpu_indices_keeps_the_device_order():
    statuses = [
        GpuStatus(0, "card", 100, 40960, 0),
        GpuStatus(1, "card", 100, 40960, 7),
        GpuStatus(2, "card", 40960, 40960, 0),
        GpuStatus(3, "card", 0, 40960, 0),
    ]
    assert free_gpu_indices(statuses) == [0, 3]


def test_parse_gpu_status_reads_the_nvidia_smi_csv():
    text = (
        "0, NVIDIA A100-SXM4-40GB, 1024, 40960, 0\n"
        "1, NVIDIA A100-SXM4-40GB, 0, 40960, 15\n"
    )
    statuses = parse_gpu_status(text)
    assert [s.index for s in statuses] == [0, 1]
    assert statuses[0].memory_used_mib == 1024
    assert statuses[0].memory_total_mib == 40960
    assert statuses[0].utilization_percent == 0
    assert statuses[1].utilization_percent == 15


def test_query_gpus_says_so_when_nvidia_smi_is_missing():
    """A machine without nvidia-smi has no free cards, not "all busy"."""
    with pytest.raises(NvidiaSmiNotFound) as excinfo:
        query_gpus(nvidia_smi="definitely-not-a-real-command")
    assert "nvidia-smi" in str(excinfo.value) or "definitely-not" in str(excinfo.value)


def test_detect_free_gpus_uses_the_query():
    class Result:
        returncode = 0
        stdout = "0, CARD, 100, 40960, 0\n1, CARD, 100, 40960, 3\n"
        stderr = ""

    def runner(argv, **kwargs):
        return Result()

    assert detect_free_gpus(runner=runner, finder=lambda name: "/usr/bin/nvidia-smi") == ["0"]


def test_detect_free_gpus_override_skips_detection():
    """An explicit list says "use these cards", whatever nvidia-smi says."""

    def runner(argv, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("detection must be skipped")

    assert detect_free_gpus(override=["3", "4"], runner=runner) == ["3", "4"]


# --------------------------------------------------------------------------
# The job queue
# --------------------------------------------------------------------------


def test_queue_runs_one_process_per_gpu(tmp_path: Path):
    spawner = Spawner(polls=2)
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0", "1"], spawn=spawner, poll_interval=0
    )
    jobs = [_job(tmp_path, f"j{i}", gpu="0" if i % 2 == 0 else "1") for i in range(4)]
    outcomes = queue.run(jobs)

    assert len(outcomes) == 4
    assert all(outcome.ok for outcome in outcomes)
    # Never more than two processes at a time: two cards.
    assert spawner.max_alive <= 2
    assert len(spawner.calls) == 4


def test_queue_keeps_one_log_per_job(tmp_path: Path):
    spawner = Spawner()
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0"], spawn=spawner, poll_interval=0
    )
    jobs = [_job(tmp_path, "j0"), _job(tmp_path, "j1")]
    outcomes = queue.run(jobs)

    logs = {outcome.log_path for outcome in outcomes}
    assert len(logs) == 2
    for path in logs:
        assert path.exists()


def test_queue_creates_the_shard_output_directory(tmp_path: Path):
    spawner = Spawner()
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0"], spawn=spawner, poll_interval=0
    )
    job = _job(tmp_path, "shard0")
    queue.run([job])
    assert job.workdir.is_dir()


def test_queue_refuses_two_jobs_sharing_one_directory(tmp_path: Path):
    """Two cards writing one directory is how half the designs disappear."""
    spawner = Spawner(polls=5)
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0", "1"], spawn=spawner, poll_interval=0
    )
    jobs = [
        _job(tmp_path, "a", gpu="0", workdir="shared"),
        _job(tmp_path, "b", gpu="1", workdir="shared"),
    ]
    with pytest.raises(ValueError, match="output directory"):
        queue.run(jobs)


def test_queue_stops_with_sigterm_and_never_sigkill(tmp_path: Path):
    """SIGKILL cannot be caught, so the engine never gets to flush."""
    holder: dict[str, Any] = {}
    spawner = Spawner(polls=10_000)
    queue = JobQueue(
        workdir=tmp_path / "work",
        gpus=["0"],
        spawn=spawner,
        poll_interval=0,
        stop_timeout=0.5,
    )
    holder["queue"] = queue

    original = spawner.__call__

    def spawn(job, env, log):
        process = original(job, env, log)
        holder["queue"].stop()
        return process

    queue.spawn = spawn
    outcomes = queue.run([_job(tmp_path, "long")])

    assert len(outcomes) == 1
    assert outcomes[0].stopped is True
    process = spawner.processes[0]
    assert process.terminated is True
    assert process.killed is False


def test_queue_does_not_retry_by_default(tmp_path: Path):
    """A failed design job usually failed for a reason; do not hide it."""
    spawner = Spawner(returncode=1)
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0"], spawn=spawner, poll_interval=0
    )
    outcomes = queue.run([_job(tmp_path, "j0")])

    assert len(spawner.calls) == 1
    assert outcomes[0].attempts == 1
    assert outcomes[0].returncode == 1
    assert outcomes[0].ok is False


def test_queue_retries_only_when_asked(tmp_path: Path):
    spawner = Spawner(returncode=1)
    queue = JobQueue(
        workdir=tmp_path / "work",
        gpus=["0"],
        spawn=spawner,
        poll_interval=0,
        retries=1,
    )
    outcomes = queue.run([_job(tmp_path, "j0")])

    assert len(spawner.calls) == 2
    assert outcomes[0].attempts == 2


def test_queue_passes_the_environment_to_the_child(tmp_path: Path):
    spawner = Spawner()
    queue = JobQueue(
        workdir=tmp_path / "work", gpus=["0"], spawn=spawner, poll_interval=0
    )
    job = Job(
        engine="test-engine",
        workdir=tmp_path / "shard",
        argv=("true",),
        env={"MY_VAR": "1"},
        gpu="0",
    )
    queue.run([job])
    env = spawner.calls[0][1]
    assert env["MY_VAR"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_queue_runs_a_job_without_a_gpu_on_the_cpu_slot(tmp_path: Path):
    spawner = Spawner()
    queue = JobQueue(workdir=tmp_path / "work", spawn=spawner, poll_interval=0)
    outcomes = queue.run([_job(tmp_path, "j0", gpu=None)])
    assert len(outcomes) == 1
    assert outcomes[0].slot == "cpu"
