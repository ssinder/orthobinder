"""Tests for job persistence and collection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orthobinder.core.table import DesignsTable, Provenance
from orthobinder.engines.base import DesignRecord, Job
from orthobinder.pipeline.collect import collect_records, record_to_row, self_metric_column
from orthobinder.pipeline.jobs import job_from_dict, job_to_dict, load_jobs, save_jobs


def _job(tmp_path: Path, name: str = "j1") -> Job:
    return Job(
        engine="bindcraft-v1",
        workdir=tmp_path / "shard0",
        argv=("python", "-u", "bindcraft.py", "--settings", "s.json"),
        env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        gpu="1",
        log_path=tmp_path / "j1.log",
        name=name,
        shard="shard0",
        target_chains=("A",),
        binder_chains=("B",),
    )


def test_job_roundtrip(tmp_path: Path):
    job = _job(tmp_path)
    again = job_from_dict(json.loads(json.dumps(job_to_dict(job))))
    assert again.engine == job.engine
    assert again.argv == job.argv
    assert again.env == job.env
    assert again.gpu == "1"
    assert again.workdir == job.workdir
    assert again.log_path == job.log_path
    assert again.target_chains == ("A",)


def test_save_and_load_jobs(tmp_path: Path):
    jobs = [_job(tmp_path, "a"), _job(tmp_path, "b")]
    save_jobs(tmp_path / "design" / "bindcraft-v1", jobs)
    loaded = load_jobs(tmp_path / "design" / "bindcraft-v1")
    assert [j.name for j in loaded] == ["a", "b"]


def test_load_jobs_reports_a_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_jobs(tmp_path / "nothing")


def test_self_metric_column_protects_the_provenance_model():
    # A generator column keeps its name.
    assert self_metric_column("i_pTM") == "i_pTM"
    # A rescorer column reported by a generator must not pose as independent.
    assert self_metric_column("ipsae_min") == "ipsae_min_self"
    assert self_metric_column("ef2_ipsae_min") == "ef2_ipsae_min_self"
    # Unknown names pass through untouched.
    assert self_metric_column("some_new_metric") == "some_new_metric"


def test_record_to_row_maps_fields():
    record = DesignRecord(
        design_id="d1",
        engine="bindcraft-v1",
        sequence="ACDEF",
        structure_path=Path("/tmp/d1.pdb"),
        target_chains=("A",),
        binder_chains=("B",),
        self_metrics={"i_pTM": 0.8, "ipsae_min": 0.7, "Length": 65},
    )
    row = record_to_row(record)
    assert row["Design"] == "d1"
    assert row["Sequence"] == "ACDEF"
    assert row["binder_chains"] == "B"
    assert row["i_pTM"] == 0.8
    assert row["ipsae_min_self"] == 0.7
    assert "ipsae_min" not in row


def test_collect_records_keeps_the_first_of_a_duplicate_key():
    records = [
        DesignRecord(design_id="d1", engine="e", self_metrics={"Model": 1, "i_pTM": 0.9}),
        DesignRecord(design_id="d1", engine="e", self_metrics={"Model": 1, "i_pTM": 0.1}),
        DesignRecord(design_id="d1", engine="e", self_metrics={"Model": 2, "i_pTM": 0.5}),
    ]
    table = collect_records(records)
    assert len(table) == 2
    assert table.rows[0]["i_pTM"] == 0.9


def test_renamed_self_metric_is_not_rescorer_provenance():
    from orthobinder.core.table import COLUMN_INDEX

    record = DesignRecord(design_id="d1", engine="e", self_metrics={"ipsae_min": 0.9})
    table = collect_records([record])
    assert "ipsae_min" not in table.column_names()
    assert "ipsae_min_self" in table.column_names()
    assert COLUMN_INDEX["ipsae_min"].provenance is Provenance.RESCORER


def test_fill_chains_infers_the_binder_from_the_structure(tmp_path: Path):
    from orthobinder.pipeline.collect import fill_chains
    from orthobinder.run import Run, RunConfig

    structure = tmp_path / "backbone.pdb"
    # The binder chain comes first, as a backbone generator may write it.
    structure.write_text(
        "ATOM      1  N   GLY B   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  N   ALA A  18       5.000   0.000   0.000  1.00  0.00           N\n"
        "END\n"
    )
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="d", target_pdb="t.pdb", target_chains=["A"], binder_chains=["B"]),
    )
    table = DesignsTable.from_rows(
        [{"Design": "d1", "pdb_path": str(structure), "target_chains": "", "binder_chains": ""}]
    )
    fill_chains(table, run)
    assert table.rows[0]["target_chains"] == "A"
    assert table.rows[0]["binder_chains"] == "B"


def test_fill_chains_keeps_what_the_engine_reported(tmp_path: Path):
    from orthobinder.pipeline.collect import fill_chains
    from orthobinder.run import Run, RunConfig

    run = Run.create(
        tmp_path / "run",
        RunConfig(name="d", target_pdb="t.pdb", target_chains=["A"]),
    )
    table = DesignsTable.from_rows(
        [{"Design": "d1", "pdb_path": None, "target_chains": "A", "binder_chains": "Z"}]
    )
    fill_chains(table, run)
    assert table.rows[0]["binder_chains"] == "Z"


def test_fill_chains_reads_mmcif_structures(tmp_path: Path):
    from orthobinder.pipeline.collect import fill_chains
    from orthobinder.run import Run, RunConfig

    structure = tmp_path / "complex.cif"
    structure.write_text(
        "data_x\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "ATOM ALA A 1 A 1\n"
        "ATOM SER B 1 B 1\n"
    )
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="d", target_pdb="t.pdb", target_chains=["A"]),
    )
    table = DesignsTable.from_rows(
        [{"Design": "d1", "pdb_path": str(structure), "target_chains": "", "binder_chains": ""}]
    )
    fill_chains(table, run)
    assert table.rows[0]["binder_chains"] == "B"
