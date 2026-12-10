"""Tests for rescoring planning, ipSAE extraction and merging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from orthobinder.core.table import DesignsTable
from orthobinder.engines.base import DesignRecord, Job
from orthobinder.pipeline.jobs import save_jobs
from orthobinder.pipeline.rescore import (
    aggregate_rescoring,
    collect_rescore,
    design_key,
    plan_rescore,
    resolve_design_key,
    score_pae,
    select_rows_for_rescoring,
    split_design_key,
)
from orthobinder.run import Run, RunConfig


def _pae(n_a: int = 4, n_b: int = 3, cross: float = 2.0) -> tuple[np.ndarray, list[str]]:
    n = n_a + n_b
    chains = ["A"] * n_a + ["B"] * n_b
    pae = np.full((n, n), cross, dtype=float)
    pae[:n_a, :n_a] = 1.0
    pae[n_a:, n_a:] = 1.0
    return pae, chains


def test_design_key_roundtrip():
    assert design_key("d1", 3) == "d1_model3"
    assert split_design_key("d1_model3") == ("d1", 3)
    assert split_design_key("plain") == ("plain", 1)
    assert split_design_key("with_underscore_model2") == ("with_underscore", 2)


def test_resolve_design_key_survives_an_adapter_suffix():
    keys = {("d1", 1): design_key("d1", 1), ("d1", 2): design_key("d1", 2)}
    # The adapter appended its own suffix to the key we issued.
    assert resolve_design_key("d1_model1_model1", keys) == ("d1", 1)
    assert resolve_design_key("d1_model2_model_0", keys) == ("d1", 2)
    assert resolve_design_key("d1_model1", keys) == ("d1", 1)
    # A name we never issued falls back to the regex.
    assert resolve_design_key("unknown_model3", keys) == ("unknown", 3)


def test_select_rows_keeps_the_best_model_per_design():
    table = DesignsTable.from_rows(
        [
            {"Design": "d1", "Model": 1, "i_pTM": 0.4},
            {"Design": "d1", "Model": 2, "i_pTM": 0.9},
            {"Design": "d2", "Model": 1, "i_pTM": None},
        ]
    )
    rows = select_rows_for_rescoring(table)
    assert {(r["Design"], r["Model"]) for r in rows} == {("d1", 2), ("d2", 1)}


def test_score_pae_reports_both_directions_and_the_worse_one():
    pae, chains = _pae(cross=2.0)
    scores = score_pae(pae, chains, "B")
    assert scores["ipsae_bt"] is not None
    assert scores["ipsae_min"] == pytest.approx(min(scores["ipsae_bt"], scores["ipsae_tb"]))
    assert scores["ipsae_best"] == pytest.approx(max(scores["ipsae_bt"], scores["ipsae_tb"]))


def test_score_pae_is_symmetric_for_a_symmetric_matrix():
    pae, chains = _pae()
    pae = (pae + pae.T) / 2.0
    scores = score_pae(pae, chains, "B")
    assert scores["ipsae_bt"] == pytest.approx(scores["ipsae_tb"])


def test_score_pae_gives_zero_when_nothing_is_confident():
    pae, chains = _pae(cross=25.0)
    scores = score_pae(pae, chains, "B")
    assert scores["ipsae_min"] == pytest.approx(0.0)


def test_aggregate_rescoring_uses_the_schema_direction():
    rows = [
        {"Design": "d1", "Model": 1, "ipsae_min": 0.8, "refold_interface_pae": 4.0},
        {"Design": "d1", "Model": 1, "ipsae_min": 0.4, "refold_interface_pae": 9.0},
    ]
    out = aggregate_rescoring(rows, ["ipsae_min", "refold_interface_pae"])
    assert len(out) == 1
    row = out[0]
    # Higher ipSAE is better, so the worst is the minimum.
    assert row["ipsae_min_worst"] == pytest.approx(0.4)
    assert row["ipsae_min_mean"] == pytest.approx(0.6)
    # Lower interface PAE is better, so the worst is the maximum.
    assert row["refold_interface_pae_worst"] == pytest.approx(9.0)


@pytest.fixture()
def run(tmp_path: Path) -> Run:
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="demo", target_pdb="t.pdb", target_chains=["A"], seeds=[1, 2]),
    )
    facts = {"chains": ["A"], "n_residues": 4, "chain_ranges": {"A": [1, 4]}, "sequences": {"A": "AAAA"}}
    (run.target_dir / "target.json").write_text(json.dumps(facts), encoding="utf-8")
    return run


class _StubRescorer:
    def __init__(self, records):
        self.records = records
        self.requests = []

    def plan(self, request):
        self.requests.append(request)
        return [Job(engine="stub", workdir=request.workdir, argv=("true",))]

    def parse(self, job):
        return self.records


def test_plan_rescore_selects_one_model_and_names_it(run, monkeypatch):
    from orthobinder.engines import registry

    table = DesignsTable.from_rows(
        [
            {"Design": "d1", "Model": 1, "Sequence": "ACDE", "i_pTM": 0.4},
            {"Design": "d1", "Model": 2, "Sequence": "ACDF", "i_pTM": 0.9},
        ]
    )
    stub = _StubRescorer([])
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: stub)
    plan_rescore(run, "boltz2", table=table)
    request = stub.requests[0]
    # The request must be built from the better model, and must say which one.
    assert request.design_sequences == {"d1_model2": "ACDF"}
    assert request.target_sequences == {"A": "AAAA"}
    assert request.seeds == (1, 2)


def test_collect_rescore_merges_worst_and_mean(run, monkeypatch):
    from orthobinder.engines import registry

    # The binder sequence must have the same length as the binder rows of the
    # PAE matrix, otherwise the residue index space cannot be resolved.
    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACD"}])
    directory = run.engine_dir("boltz2", kind="rescore")
    directory.mkdir(parents=True, exist_ok=True)
    job = Job(engine="boltz2", workdir=directory, argv=("true",), name="j0")
    save_jobs(directory, [job])

    pae, chains = _pae()
    np.savez(directory / "pae_d1_model1.npz", pae=pae)
    # Boltz reports no sequence from its confidence JSON; the table must supply it.
    records = [
        DesignRecord(design_id="d1_model1", engine="boltz2", sequence=None),
    ]
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _StubRescorer(records))

    result = collect_rescore(run, "boltz2", table=table)
    assert result.n_scored == 1
    row = result.table.rows[0]
    assert row["ipsae_min_worst"] is not None
    assert row["ipsae_min_worst"] == pytest.approx(row["ipsae_min_mean"])
    # The merge must not overwrite the design identity.
    assert row["Sequence"] == "ACD"


def test_stale_output_from_an_earlier_plan_is_ignored(run, monkeypatch):
    from orthobinder.engines import registry

    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACD"}])
    directory = run.engine_dir("boltz2", kind="rescore")
    directory.mkdir(parents=True, exist_ok=True)
    save_jobs(directory, [Job(engine="boltz2", workdir=directory, argv=("true",))])
    np.savez(directory / "pae_d1_model1.npz", pae=np.zeros((7, 7)))
    np.savez(directory / "pae_old_model1.npz", pae=np.zeros((7, 7)))
    records = [
        DesignRecord(design_id="d1_model1", engine="boltz2", sequence=None),
        DesignRecord(design_id="old_model1", engine="boltz2", sequence=None),
    ]
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _StubRescorer(records))

    result = collect_rescore(run, "boltz2", table=table)
    assert result.n_scored == 1
    assert result.n_merged == 1
    assert any("stale output" in warning for warning in result.warnings)
    assert result.table.rows[0]["Design"] == "d1"


def test_collect_rescore_warns_when_no_pae_exists(run, monkeypatch):
    from orthobinder.engines import registry

    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACDE"}])
    directory = run.engine_dir("boltz2", kind="rescore")
    directory.mkdir(parents=True, exist_ok=True)
    save_jobs(directory, [Job(engine="boltz2", workdir=directory, argv=("true",))])
    records = [DesignRecord(design_id="d1_model1", engine="boltz2", sequence="ACDE")]
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _StubRescorer(records))
    result = collect_rescore(run, "boltz2", table=table)
    assert any("no PAE matrix" in warning for warning in result.warnings)


def test_collect_rescore_reports_missing_jobs(run):
    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACD"}])
    result = collect_rescore(run, "boltz2", table=table)
    assert result.n_scored == 0
    assert any("jobs.json" in warning for warning in result.warnings)
    # A failed merge must never hand back an empty table: the caller writes it.
    assert len(result.table) == 1
    assert result.table.rows[0]["Design"] == "d1"


def test_two_rescorers_never_share_a_column():
    rows = [{"Design": "d1", "Model": 1, "ipsae_min": 0.8}]
    boltz = aggregate_rescoring(rows, ["ipsae_min"], model="boltz2")[0]
    esm = aggregate_rescoring(rows, ["ipsae_min"], model="esmfold2")[0]
    assert "ipsae_min_worst" in boltz
    assert "ef2_ipsae_min" in esm
    assert "ef2_ipsae_mean" in esm
    assert set(boltz) & set(esm) == {"Design", "Model"}


def test_rescore_column_follows_the_reference_naming():
    from orthobinder.pipeline.rescore import rescore_column

    assert rescore_column("ipsae_min", "boltz2", "worst") == "ipsae_min_worst"
    assert rescore_column("ipsae_min", "boltz2", "mean") == "ipsae_min_mean"
    assert rescore_column("ipsae_min", "esmfold2", "worst") == "ef2_ipsae_min"
    assert rescore_column("ipsae_min", "esmfold2", "mean") == "ef2_ipsae_mean"
    assert rescore_column("ipsae_bt", "esmfold2", "worst") == "ef2_ipsae_bt"


def test_load_pae_returns_token_picks(tmp_path: Path):
    from orthobinder.pipeline.rescore import _load_pae

    path = tmp_path / "pae.npz"
    np.savez(path, pae=np.zeros((4, 4)), residue_token_picks=np.array([0, 2, 3, 5]))
    matrix, picks = _load_pae(path)
    assert matrix is not None and matrix.shape == (4, 4)
    assert picks == [0, 2, 3, 5]


def test_load_pae_without_picks(tmp_path: Path):
    from orthobinder.pipeline.rescore import _load_pae

    path = tmp_path / "pae.npz"
    np.savez(path, pae=np.zeros((3, 3)))
    matrix, picks = _load_pae(path)
    assert matrix is not None
    assert picks is None


def test_token_space_pae_is_resolved_with_the_saved_picks(run, monkeypatch):
    from orthobinder.engines import registry

    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACD"}])
    directory = run.engine_dir("boltz2", kind="rescore")
    directory.mkdir(parents=True, exist_ok=True)
    save_jobs(directory, [Job(engine="boltz2", workdir=directory, argv=("true",))])

    # 7 residues, but the predictor indexed PAE by 10 tokens.
    pae = np.full((10, 10), 2.0)
    pae[:4, :4] = 1.0
    pae[4:, 4:] = 1.0
    picks = np.array([0, 1, 2, 3, 5, 6, 8])
    np.savez(directory / "pae_d1_model1.npz", pae=pae, residue_token_picks=picks)
    records = [DesignRecord(design_id="d1_model1", engine="boltz2", sequence=None)]
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _StubRescorer(records))

    result = collect_rescore(run, "boltz2", table=table)
    row = result.table.rows[0]
    # Without the picks this would be skipped with a warning.
    assert row["ipsae_min_worst"] is not None
    assert not any("indexed by token" in warning for warning in result.warnings)
