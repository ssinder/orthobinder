"""Tests for the export stage."""

from __future__ import annotations

import json
from pathlib import Path

from orthobinder.core.table import DesignsTable
from orthobinder.pipeline.export import export, provenance_summary
from orthobinder.pipeline.rank import RankingPolicy
from orthobinder.run import Run, RunConfig


def _run(tmp_path: Path) -> Run:
    return Run.create(tmp_path / "run", RunConfig(name="demo", target_pdb="t.pdb"))


def _ranked() -> DesignsTable:
    return DesignsTable.from_rows(
        [
            {"Design": "d1", "Rank": 1, "Sequence": "ACDEFG", "ef2_ipsae_min": 0.8},
            {"Design": "d2", "Rank": 2, "Sequence": "HIKLMN", "ef2_ipsae_min": 0.6},
        ]
    )


def test_export_writes_csv_fasta_and_config(tmp_path: Path):
    run = _run(tmp_path)
    result = export(run, _ranked(), RankingPolicy())
    assert result.ranked_csv.exists()
    assert result.fasta is not None and result.fasta.exists()
    text = result.fasta.read_text()
    assert text.startswith(">1_d1\nACDEFG\n")
    assert ">2_d2" in text
    config = json.loads(result.config_json.read_text())
    assert config["n_designs"] == 2
    assert "ef2_ipsae_min" in config["provenance"]["rescorer"]
    assert "i_pTM" not in config["provenance"]["rescorer"]


def test_export_copies_structures(tmp_path: Path):
    run = _run(tmp_path)
    source = tmp_path / "design.pdb"
    source.write_text("ATOM\n")
    table = DesignsTable.from_rows([{"Design": "d1", "Rank": 1, "pdb_path": str(source)}])
    result = export(run, table, RankingPolicy())
    assert len(result.structures) == 1
    assert result.structures[0].name == "1_d1.pdb"


def test_export_warns_about_a_missing_structure(tmp_path: Path):
    run = _run(tmp_path)
    table = DesignsTable.from_rows([{"Design": "d1", "Rank": 1, "pdb_path": "nope.pdb"}])
    result = export(run, table, RankingPolicy())
    assert result.structures == []
    assert any("not found" in warning for warning in result.warnings)


def test_export_without_sequences_says_so(tmp_path: Path):
    run = _run(tmp_path)
    table = DesignsTable.from_rows([{"Design": "d1", "Rank": 1, "ef2_ipsae_min": 0.7}])
    result = export(run, table, RankingPolicy())
    assert result.fasta is None
    assert any("no Sequence column" in warning for warning in result.warnings)


def test_provenance_summary_partitions_columns():
    table = DesignsTable.from_rows([{"Design": "d1", "i_pTM": 0.5, "interface_area": 900.0}])
    summary = provenance_summary(table)
    assert summary["generator"] == ["i_pTM"]
    assert summary["identity"] == ["Design"]
    assert summary["geometry"] == ["interface_area"]
    assert summary["rescorer"] == []
