"""Run planned jobs on GPUs.

The scheduler is deliberately small.  It does four things and refuses to do
a fifth:

1. **One process per GPU.**  A card runs one job at a time.  Two jax
   processes on one card each preallocate most of the memory and the second
   one dies at allocation time with an out-of-memory error that looks like a
   bug in the engine.

2. **Per-shard output directories.**  Every job owns its work directory, and
   two jobs that are running at the same time may not share one.  Two cards
   writing into the same design directory is how a campaign silently loses
   half its designs: the second writer's files overwrite the first one's and
   nobody notices, because the file count still looks right.

3. **Per-job log files.**  Every job writes to its own log, so a crash is
   attributable.

4. **SIGTERM to stop, never SIGKILL.**  See the note in stop().

And it does *not* retry automatically.  A design job that fails usually
fails for a reason (a missing checkpoint, a bad hotspot, a card that was not
really free), and retrying it silently turns a broken campaign into a
slow one.  Retries are opt-in.

The queue never launches an engine by itself: it runs the argv that an
adapter planned.
"""

from __future__ import annotations

import subprocess
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from ..engines.base import Job

__all__ = ["JobOutcome", "JobQueue"]

#: A spawner takes a job, the environment for its child and the open log
#: file, and returns a process-like object.
Spawner = Callable[[Job, Mapping[str, str], TextIO], Any]


@dataclass(frozen=True)
class JobOutcome:
    """What happened to one job."""

    job: Job
    slot: str
    returncode: int | None
    log_path: Path | None
    started: bool
    stopped: bool = False
    attempts: int = 1
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the job ran to completion with a zero exit code."""
        return self.started and not self.stopped and self.returncode == 0


@dataclass
class _Running:
    """One job that is currently running."""

    job: Job
    slot: str
    process: Any
    log: TextIO
    log_path: Path | None
    started_at: float


class JobQueue:
    """Runs planned jobs, one process per GPU.

    The queue is single-threaded on purpose: it polls the child processes,
    starts new ones as slots free up, and writes one log per job.  A
    scheduler that needs its own thread pool to manage GPU time is a
    scheduler with a bug in it.
    """

    def __init__(
        self,
        *,
        workdir: Path,
        logs_dir: Path | None = None,
        gpus: Sequence[str] | None = None,
        stop_timeout: float = 60.0,
        retries: int = 0,
        spawn: Spawner | None = None,
        base_env: Mapping[str, str] | None = None,
        poll_interval: float = 0.02,
    ) -> None:
        self.workdir = Path(workdir)
        self.logs_dir = Path(logs_dir) if logs_dir is not None else self.workdir / "logs"
        self.gpus = [str(gpu) for gpu in (gpus or [])]
        self.stop_timeout = float(stop_timeout)
        self.retries = int(retries)
        self.spawn = spawn or default_spawn
        self.base_env = base_env
        self.poll_interval = float(poll_interval)
        self._running: dict[str, _Running] = {}
        self._stopping = False
        self._stop_deadline: float | None = None

    # -- public API -------------------------------------------------------

    def run(self, jobs: Sequence[Job]) -> list[JobOutcome]:
        """Run the jobs and return one outcome per job."""
        pending: deque[Job] = deque(jobs)
        outcomes: list[JobOutcome] = []
        attempts: dict[int, int] = {}

        while pending or self._running:
            if self._stopping:
                pending.clear()

            self._dispatch(pending, attempts)

            if not self._running:
                break

            time.sleep(self.poll_interval)
            self._reap(outcomes, pending, attempts)

            if self._stopping and self._stop_deadline is not None:
                if time.monotonic() > self._stop_deadline:
                    break

        # Anything still running when the stop deadline passed is reported
        # as stopped; it is never killed.
        for slot, running in list(self._running.items()):
            outcomes.append(
                JobOutcome(
                    job=running.job,
                    slot=slot,
                    returncode=None,
                    log_path=running.log_path,
                    started=True,
                    stopped=True,
                    attempts=attempts.get(id(running.job), 1),
                    error="did not exit after SIGTERM",
                )
            )
            running.log.close()
        self._running.clear()
        return outcomes

    def stop(self) -> None:
        """Ask every running job to stop, with SIGTERM.

        SIGKILL is never used, for two reasons.

        First, SIGKILL cannot be caught, so the engine gets no chance to
        flush what it has already written.  These engines write their result
        table at the end of a run; a killed process leaves a truncated CSV
        behind, and a truncated CSV is worse than no CSV, because the
        collector parses it as if it were complete.

        Second, the GPU context of a killed process is not released
        cleanly, and the next job on that card can fail to allocate for a
        reason that has nothing to do with the engine.

        So: SIGTERM, wait up to the stop timeout, and if a process is still
        alive after that, report it as still running.  The caller can then
        decide what to do about it, with the log in front of them.
        """
        self._stopping = True
        self._stop_deadline = time.monotonic() + self.stop_timeout
        for running in self._running.values():
            try:
                running.process.terminate()
            except (OSError, AttributeError):  # pragma: no cover - already gone
                continue

    # -- internals --------------------------------------------------------

    def _slots(self, jobs: Sequence[Job]) -> list[str]:
        """The GPU slots this queue may use."""
        slots = list(self.gpus)
        for job in jobs:
            if job.gpu is not None and str(job.gpu) not in slots:
                slots.append(str(job.gpu))
        if not slots:
            slots = ["cpu"]
        return slots

    def _dispatch(self, pending: deque[Job], attempts: dict[int, int]) -> None:
        """Start as many pending jobs as there are free slots."""
        if not pending:
            return
        slots = self._slots(list(pending))
        busy = set(self._running)
        for job in list(pending):
            slot = self._pick_slot(job, slots, busy)
            if slot is None:
                continue
            self._start(job, slot)
            pending.remove(job)
            busy.add(slot)

    def _pick_slot(
        self,
        job: Job,
        slots: Sequence[str],
        busy: set[str],
    ) -> str | None:
        """The slot this job should run in, or None when none is free."""
        if job.gpu is not None:
            wanted = str(job.gpu)
            return wanted if wanted not in busy else None
        for slot in slots:
            if slot not in busy:
                return slot
        return None

    def _start(self, job: Job, slot: str) -> None:
        """Create the shard directory and start the job."""
        workdir = Path(job.workdir)
        for running in self._running.values():
            if Path(running.job.workdir) == workdir:
                raise ValueError(
                    f"two jobs share the output directory {workdir}: "
                    f"{running.job.name!r} and {job.name!r}. Each shard needs "
                    "its own directory, otherwise one card overwrites the "
                    "other's designs."
                )
        workdir.mkdir(parents=True, exist_ok=True)

        log_path = self._log_path(job)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("a", encoding="utf-8")
        env = job.command_env(self.base_env)
        process = self.spawn(job, env, log)
        self._running[slot] = _Running(
            job=job,
            slot=slot,
            process=process,
            log=log,
            log_path=log_path,
            started_at=time.monotonic(),
        )
        if self._stopping:
            # stop() may have been called while this job was starting, in
            # which case it never saw the process.  Stop it now.
            try:
                process.terminate()
            except (OSError, AttributeError):  # pragma: no cover - already gone
                pass

    def _log_path(self, job: Job) -> Path:
        """The log file of one job."""
        if job.log_path is not None:
            return Path(job.log_path)
        name = job.name or f"job{abs(hash(job.argv)) % 10000}"
        return self.logs_dir / f"{job.engine}_{name}.log"

    def _reap(
        self,
        outcomes: list[JobOutcome],
        pending: deque[Job],
        attempts: dict[int, int],
    ) -> None:
        """Collect the jobs that finished."""
        for slot, running in list(self._running.items()):
            returncode = running.process.poll()
            if returncode is None:
                continue
            del self._running[slot]
            running.log.close()
            count = attempts.get(id(running.job), 1)
            if (
                returncode != 0
                and not self._stopping
                and count <= self.retries
            ):
                # The job goes back on the queue; its outcome is recorded
                # once, after the last attempt, so that the caller sees one
                # result per job with the total number of attempts.
                attempts[id(running.job)] = count + 1
                pending.append(running.job)
                continue
            outcomes.append(
                JobOutcome(
                    job=running.job,
                    slot=slot,
                    returncode=returncode,
                    log_path=running.log_path,
                    started=True,
                    stopped=self._stopping,
                    attempts=count,
                )
            )


def default_spawn(job: Job, env: Mapping[str, str], log: TextIO) -> Any:
    """Start a job as a child process with its output on the log file."""
    return subprocess.Popen(
        list(job.argv),
        cwd=str(job.workdir),
        env=dict(env),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
