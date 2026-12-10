"""SLURM backend: turn planned jobs into batch submissions.

The local queue starts processes directly. On a cluster that is wrong twice
over: the login node should not run compute, and a job that asks for a card it
was not given will either fail or trample on somebody else.

This backend writes one batch script per planned job and submits it. Three
rules:

* **SLURM owns the devices.** The script never exports CUDA_VISIBLE_DEVICES;
  the allocation does. Setting it ourselves is how a two-card plan ends up
  using a card the job does not own.
* **Nothing is submitted by default.** ``submit(..., dry_run=True)`` writes the
  scripts and returns; only an explicit call reaches ``sbatch``.
* **One job, one output directory.** Two jobs sharing a workdir would overwrite
  each other, exactly as in the local queue.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..engines.base import Job

__all__ = ["SlurmError", "SlurmOptions", "SlurmSubmission", "render_sbatch", "submit"]


class SlurmError(RuntimeError):
    """A submission failed, or the plan cannot be submitted safely."""


@dataclass(frozen=True)
class SlurmOptions:
    """How to ask SLURM for resources."""

    partition: str | None = None
    time: str = "00:30:00"
    cpus_per_task: int = 8
    mem: str | None = "16G"
    gpus_per_job: int = 1
    nice: int | None = 100
    account: str | None = None
    qos: str | None = None
    extra_directives: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SlurmOptions:
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown slurm option(s): {unknown}")
        payload = dict(data)
        if "extra_directives" in payload:
            payload["extra_directives"] = tuple(payload["extra_directives"])
        return cls(**payload)


@dataclass(frozen=True)
class SlurmSubmission:
    """One submitted (or prepared) batch job."""

    job: Job
    script: Path
    job_id: str | None = None


def render_sbatch(job: Job, options: SlurmOptions) -> str:
    """The batch script for one planned job."""
    log = job.log_path or (Path(job.workdir) / f"{job.engine}_{job.name or job.shard}.log")
    lines = ["#!/bin/bash", f"#SBATCH --job-name=orthobinder-{job.engine}"]
    if options.partition:
        lines.append(f"#SBATCH --partition={options.partition}")
    lines.append(f"#SBATCH --time={options.time}")
    lines.append(f"#SBATCH --cpus-per-task={options.cpus_per_task}")
    if options.mem:
        lines.append(f"#SBATCH --mem={options.mem}")
    if options.gpus_per_job:
        lines.append(f"#SBATCH --gres=gpu:{options.gpus_per_job}")
    if options.nice is not None:
        lines.append(f"#SBATCH --nice={options.nice}")
    if options.account:
        lines.append(f"#SBATCH --account={options.account}")
    if options.qos:
        lines.append(f"#SBATCH --qos={options.qos}")
    for directive in options.extra_directives:
        lines.append(f"#SBATCH {directive}")
    lines.append(f"#SBATCH --output={log}")
    lines.append(f"#SBATCH --error={log}")
    lines.append("")
    lines.append("set -uo pipefail")
    lines.append(f"cd {shlex.quote(str(job.workdir))}")
    lines.append("")
    # SLURM decides which device is visible; never override it here.
    for key, value in sorted(job.env.items()):
        if key == "CUDA_VISIBLE_DEVICES":
            continue
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.append("")
    lines.append(shlex.join(job.argv))
    lines.append("")
    return "\n".join(lines)


def submit(
    jobs: Sequence[Job],
    options: SlurmOptions,
    *,
    workdir: str | Path,
    dry_run: bool = True,
    runner: Callable[..., Any] | None = None,
) -> list[SlurmSubmission]:
    """Write one script per job and, unless ``dry_run``, submit it.

    ``runner`` defaults to :func:`subprocess.run`, resolved at call time so a
    caller (or a test) can substitute it.
    """
    runner = runner if runner is not None else subprocess.run
    seen: dict[Path, str] = {}
    for job in jobs:
        key = Path(job.workdir)
        if key in seen:
            raise SlurmError(
                f"two jobs share the output directory {key}: "
                f"{seen[key]!r} and {job.name or job.shard!r}"
            )
        seen[key] = job.name or job.shard

    script_dir = Path(workdir) / "slurm"
    script_dir.mkdir(parents=True, exist_ok=True)
    submissions: list[SlurmSubmission] = []
    for index, job in enumerate(jobs):
        name = job.name or job.shard or f"job{index}"
        # SLURM opens the output file before the script runs, so the directory
        # has to exist by the time we submit - and the script starts with a cd
        # into the work directory, which therefore has to exist as well.
        log_path = job.log_path or (Path(job.workdir) / f"{job.engine}_{name}.log")
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(job.workdir).mkdir(parents=True, exist_ok=True)
        script = script_dir / f"{job.engine}_{name}.sbatch"
        script.write_text(render_sbatch(job, options), encoding="utf-8")
        script.chmod(0o755)
        if dry_run:
            submissions.append(SlurmSubmission(job=job, script=script))
            continue
        result = runner(
            ["sbatch", "--parsable", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if getattr(result, "returncode", 1) != 0:
            raise SlurmError(
                f"sbatch failed for {script}: {getattr(result, 'stderr', '').strip()}"
            )
        job_id = str(getattr(result, "stdout", "")).strip().split(";")[0] or None
        submissions.append(SlurmSubmission(job=job, script=script, job_id=job_id))
    return submissions
