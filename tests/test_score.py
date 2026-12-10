"""Tests for the geometry stage, including the hotspot renumbering trap."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("biotite")

from orthobinder.core.table import DesignsTable
from orthobinder.pipeline.score import resolve_hotspots, score_run
from orthobinder.run import Hotspot, Run, RunConfig


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _residue(serial, res_name, chain, res_id, x0, y0=0.0, sidechain=True):
    lines = [
        _atom(serial, "N", res_name, chain, res_id, x0, y0, 0.0, "N"),
        _atom(serial + 1, "CA", res_name, chain, res_id, x0 + 1.5, y0, 0.0, "C"),
        _atom(serial + 2, "C", res_name, chain, res_id, x0 + 2.5, y0 + 1.0, 0.0, "C"),
        _atom(serial + 3, "O", res_name, chain, res_id, x0 + 2.5, y0 + 2.2, 0.0, "O"),
    ]
    if sidechain:
        lines.append(
            _atom(serial + 4, "CB", res_name, chain, res_id, x0 + 1.5, y0 - 1.5, 0.5, "C")
        )
    return lines


def _complex(path: Path, target_first: int = 18, binder_offset: float = 4.0, sidechain=True) -> Path:
    lines: list[str] = []
    serial = 1
    for i in range(4):
        lines += _residue(serial, "ALA", "A", target_first + i, 3.8 * i)
        serial += 5
    for i in range(3):
        lines += _residue(serial, "ALA", "B", i + 1, 3.8 * i, y0=binder_offset, sidechain=sidechain)
        serial += 5 if sidechain else 4
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _run(tmp_path: Path, hotspots, target: Path) -> Run:
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="demo", target_pdb=str(target), hotspots=hotspots),
    )
    # The cleaned target is what the remapping logic compares against.
    (run.target_dir / "target.pdb").write_text(target.read_text())
    return run


def test_score_adds_geometry_columns(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [Hotspot("A", 18)], target)
    table = DesignsTable.from_rows(
        [{"Design": "d1", "pdb_path": str(target), "binder_chains": "B", "target_chains": "A"}]
    )
    result = score_run(run, table)
    row = result.table.rows[0]
    assert result.n_scored == 1
    assert row["missing_pdb"] is False
    assert row["backbone_only"] is False
    assert row["interface_area"] > 0
    assert row["n_contact_pairs"] > 0
    assert row["hotspot_fraction"] == pytest.approx(1.0)


def test_missing_structure_is_flagged_not_zeroed(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [], target)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": "gone.pdb", "binder_chains": "B"}])
    result = score_run(run, table)
    row = result.table.rows[0]
    assert row["missing_pdb"] is True
    assert row.get("interface_area") is None
    assert result.n_missing == 1
    assert any("cannot read" in warning for warning in result.warnings)


def test_backbone_only_is_flagged(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    backbone = _complex(tmp_path / "bb.pdb", sidechain=False)
    run = _run(tmp_path, [], target)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(backbone), "binder_chains": "B"}])
    result = score_run(run, table)
    assert result.table.rows[0]["backbone_only"] is True
    assert result.n_backbone_only == 1


def test_renumbered_target_triggers_hotspot_remapping(tmp_path: Path):
    original = _complex(tmp_path / "orig.pdb", target_first=18)
    renumbered = _complex(tmp_path / "renum.pdb", target_first=1)
    run = _run(tmp_path, [Hotspot("A", 18)], original)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(renumbered), "binder_chains": "B"}])
    result = score_run(run, table)
    row = result.table.rows[0]
    # Without remapping this hotspot would be a miss and the fraction would be 0.
    assert row["hotspot_fraction"] == pytest.approx(1.0)
    assert result.n_remapped == 1
    assert any("renumbered" in warning for warning in result.warnings)


def test_absent_hotspot_counts_against_the_fraction(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [Hotspot("A", 18), Hotspot("A", 999)], target)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(target), "binder_chains": "B"}])
    result = score_run(run, table)
    row = result.table.rows[0]
    assert row["n_hotspots_total"] == 2
    assert row["n_hotspots_hit"] == 1
    assert row["hotspot_fraction"] == pytest.approx(0.5)


def test_no_hotspots_gives_none(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [], target)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(target), "binder_chains": "B"}])
    row = score_run(run, table).table.rows[0]
    assert row["hotspot_fraction"] is None
    assert row["n_hotspots_total"] is None


def test_binder_chains_fall_back_to_the_run_configuration(tmp_path: Path):
    # A sequencer reports sequences, not chains; the run declares the convention.
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [], target)
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(target)}])
    result = score_run(run, table)
    row = result.table.rows[0]
    assert row["missing_pdb"] is False
    assert row["interface_area"] > 0


def test_no_chain_information_anywhere_is_reported(tmp_path: Path):
    target = _complex(tmp_path / "complex.pdb")
    run = _run(tmp_path, [], target)
    run.config.binder_chains = []
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": str(target)}])
    result = score_run(run, table)
    assert result.table.rows[0]["missing_pdb"] is True
    assert any("binder_chains" in warning for warning in result.warnings)


def test_resolve_hotspots_direct_and_declared(tmp_path: Path):
    from orthobinder.core import structure as st

    original = _complex(tmp_path / "orig.pdb", target_first=18)
    atoms = st.read_structure(original)
    hotspots, how = resolve_hotspots([Hotspot("A", 18)], atoms, atoms)
    assert how == "direct"
    assert [str(h) for h in hotspots] == ["A:18"]

    # A hotspot that survived the truncation is still resolved directly.
    shorter = _complex(tmp_path / "short.pdb", target_first=18)
    text = shorter.read_text().splitlines()
    shorter.write_text("\n".join(text[:10] + ["END"]) + "\n")
    short_atoms = st.read_structure(shorter)
    _, how = resolve_hotspots([Hotspot("A", 18)], short_atoms, atoms)
    assert how == "direct"

    # A hotspot that did not survive it, with chain lengths that no longer
    # match the reference: remapping by order would be a guess, so the hotspots
    # are scored as declared.
    _, how = resolve_hotspots([Hotspot("A", 21)], short_atoms, atoms)
    assert how == "declared"
