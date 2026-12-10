"""Tests for the SLURM backend. Nothing here talks to a real scheduler."""

from __future__ import annotations

from pathlib import Path

import pytest

from orthobinder.engines.base import Job
from orthobinder.scheduler.slurm import SlurmError, SlurmOptions, render_sbatch, submit


def _job(tmp_path: Path, name: str = "job0", shard: str = "shard0") -> Job:
    return Job(
        engine="boltz2",
        workdir=tmp_path / shard,
        argv=("boltz", "predict", "inputs"),
        env={"BOLTZ_CACHE": "/weights", "CUDA_VISIBLE_DEVICES": "0"},
        gpu="0",
        name=name,
        shard=shard,
    )


def test_render_sbatch_contains_the_directives_and_the_command(tmp_path: Path):
    script = render_sbatch(
        _job(tmp_path),
        SlurmOptions(partition="normal", time="00:20:00", gpus_per_job=1, nice=100),
    )
    assert script.startswith("#!/bin/bash")
    assert "#SBATCH --partition=normal" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --time=00:20:00" in script
    assert "#SBATCH --nice=100" in script
    assert "boltz predict inputs" in script


def test_render_sbatch_never_sets_the_visible_devices(tmp_path: Path):
    script = render_sbatch(_job(tmp_path), SlurmOptions())
    # SLURM owns the allocation; exporting our own value is how a job ends up
    # on a card it was not given.
    assert "CUDA_VISIBLE_DEVICES" not in script
    assert "export BOLTZ_CACHE=/weights" in script


def test_render_sbatch_runs_in_the_job_directory(tmp_path: Path):
    script = render_sbatch(_job(tmp_path), SlurmOptions())
    assert f"cd {tmp_path / 'shard0'}" in script


def test_submit_dry_run_writes_scripts_and_calls_nothing(tmp_path: Path):
    calls = []

    def runner(*args, **kwargs):
        calls.append(args)
        raise AssertionError("sbatch must not be called in a dry run")

    submissions = submit(
        [_job(tmp_path)],
        SlurmOptions(),
        workdir=tmp_path,
        dry_run=True,
        runner=runner,
    )
    assert calls == []
    assert submissions[0].job_id is None
    assert submissions[0].script.exists()


def test_submit_parses_the_job_id(tmp_path: Path):
    class _Result:
        returncode = 0
        stdout = "12345;cluster\n"
        stderr = ""

    submissions = submit(
        [_job(tmp_path)],
        SlurmOptions(),
        workdir=tmp_path,
        dry_run=False,
        runner=lambda *a, **k: _Result(),
    )
    assert submissions[0].job_id == "12345"


def test_submit_reports_a_scheduler_failure(tmp_path: Path):
    class _Result:
        returncode = 1
        stdout = ""
        stderr = "sbatch: error: invalid partition"

    with pytest.raises(SlurmError, match="invalid partition"):
        submit(
            [_job(tmp_path)],
            SlurmOptions(),
            workdir=tmp_path,
            dry_run=False,
            runner=lambda *a, **k: _Result(),
        )


def test_submit_refuses_two_jobs_in_one_directory(tmp_path: Path):
    jobs = [_job(tmp_path, "a", "shard0"), _job(tmp_path, "b", "shard0")]
    with pytest.raises(SlurmError, match="share the output directory"):
        submit(jobs, SlurmOptions(), workdir=tmp_path)


def test_options_from_dict_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown slurm option"):
        SlurmOptions.from_dict({"partition": "normal", "bogus": 1})


def test_options_from_dict_defaults_to_nothing():
    assert SlurmOptions.from_dict(None).partition is None
    assert SlurmOptions.from_dict({"partition": "debug"}).partition == "debug"


def test_submit_creates_the_log_and_work_directories(tmp_path: Path):
    job = Job(
        engine="boltz2",
        workdir=tmp_path / "deep" / "shard0",
        argv=("true",),
        log_path=tmp_path / "deep" / "logs" / "job.log",
        name="job0",
    )
    submit([job], SlurmOptions(), workdir=tmp_path, dry_run=True)
    # SLURM opens the log before the script runs; a missing directory would
    # fail the job before it started.
    assert (tmp_path / "deep" / "logs").is_dir()
    assert (tmp_path / "deep" / "shard0").is_dir()
