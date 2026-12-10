"""Persisting planned jobs.

A job is a command line that has been planned but not run. Persisting it has
two benefits: a dry run can be inspected and re-run later without re-planning,
and the collector can reconstruct exactly which output directory belongs to
which job - which is what makes "collect" independent of "design".
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from orthobinder.engines.base import Job

JOBS_FILE = "jobs.json"


def job_to_dict(job: Job) -> dict[str, object]:
    return {
        "engine": job.engine,
        "workdir": str(job.workdir),
        "argv": list(job.argv),
        "env": dict(job.env),
        "gpu": job.gpu,
        "log_path": str(job.log_path) if job.log_path else None,
        "name": job.name,
        "shard": job.shard,
        "target_chains": list(job.target_chains),
        "binder_chains": list(job.binder_chains),
    }


def job_from_dict(data: dict[str, object]) -> Job:
    return Job(
        engine=str(data["engine"]),
        workdir=Path(str(data["workdir"])),
        argv=tuple(str(a) for a in data.get("argv", [])),
        env={str(k): str(v) for k, v in dict(data.get("env") or {}).items()},
        gpu=str(data["gpu"]) if data.get("gpu") is not None else None,
        log_path=Path(str(data["log_path"])) if data.get("log_path") else None,
        name=str(data.get("name") or ""),
        shard=str(data.get("shard") or "shard0"),
        target_chains=tuple(str(c) for c in data.get("target_chains", [])),
        binder_chains=tuple(str(c) for c in data.get("binder_chains", [])),
    )


def save_jobs(directory: str | Path, jobs: Iterable[Job]) -> Path:
    """Write the planned jobs of one engine next to its output."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / JOBS_FILE
    payload = [job_to_dict(job) for job in jobs]
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_jobs(directory: str | Path) -> list[Job]:
    """Read back the planned jobs of one engine."""
    path = Path(directory) / JOBS_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {JOBS_FILE} in {directory}; run `orthobinder design` first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [job_from_dict(item) for item in payload]
