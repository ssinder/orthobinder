"""Tests for the multi-target and pH stage."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("biotite")

from orthobinder.core.table import DesignsTable
from orthobinder.pipeline.multitarget import multitarget_ph
from orthobinder.run import Run, RunConfig


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _residue(serial, res_name, chain, res_id, x0, y0=0.0):
    return [
        _atom(serial, "N", res_name, chain, res_id, x0, y0, 0.0, "N"),
        _atom(serial + 1, "CA", res_name, chain, res_id, x0 + 1.5, y0, 0.0, "C"),
        _atom(serial + 2, "C", res_name, chain, res_id, x0 + 2.5, y0 + 1.0, 0.0, "C"),
        _atom(serial + 3, "O", res_name, chain, res_id, x0 + 2.5, y0 + 2.2, 0.0, "O"),
        _atom(serial + 4, "CB", res_name, chain, res_id, x0 + 1.5, y0 - 1.5, 0.5, "C"),
    ]


def _target(path: Path, names=("ALA", "ALA", "ALA", "ALA")) -> Path:
    lines: list[str] = []
    serial = 1
    for index, name in enumerate(names, start=1):
        lines += _residue(serial, name, "A", index, 3.8 * (index - 1))
        serial += 5
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _complex(path: Path) -> Path:
    lines: list[str] = []
    serial = 1
    for index in range(1, 5):
        lines += _residue(serial, "ALA", "A", index, 3.8 * (index - 1))
        serial += 5
    # The binder sits next to target residues 2 and 3.
    for index in range(1, 4):
        lines += _residue(serial, "ALA", "B", index, 3.8 * (index - 1), y0=4.0)
        serial += 5
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture()
def run(tmp_path: Path) -> Run:
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="demo", target_pdb="t.pdb", target_chains=["A"], binder_chains=["B"]),
    )
    _target(run.target_dir / "target.pdb")
    return run


def _table(tmp_path: Path, run: Run) -> DesignsTable:
    design = _complex(tmp_path / "design.pdb")
    return DesignsTable.from_rows(
        [
            {
                "Design": "d1",
                "pdb_path": str(design),
                "target_chains": "A",
                "binder_chains": "B",
            }
        ]
    )


def test_conservation_is_skipped_without_variants(run, tmp_path):
    result = multitarget_ph(run, _table(tmp_path, run), skip_ph=True)
    assert result.n_conservation == 0
    assert "interface_conserved_fraction" not in result.table.column_names()


def test_conservation_counts_the_reference_and_the_variants(run, tmp_path):
    # A variant identical to the reference conserves the whole interface.
    variant = _target(tmp_path / "variant.pdb")
    run.config.variants = [str(variant)]
    result = multitarget_ph(run, _table(tmp_path, run), skip_ph=True)
    assert result.n_conservation == 1
    row = result.table.rows[0]
    assert row["n_variants"] == 2
    assert row["n_conserved_interface"] >= 1
    assert row["interface_conserved_fraction"] == pytest.approx(1.0)


def test_conservation_drops_when_the_interface_is_substituted(run, tmp_path):
    # Residue 2 is at the interface; substituting it must lower the fraction.
    variant = _target(tmp_path / "variant.pdb", names=("ALA", "GLY", "ALA", "ALA"))
    run.config.variants = [str(variant)]
    result = multitarget_ph(run, _table(tmp_path, run), skip_ph=True)
    row = result.table.rows[0]
    assert row["interface_conserved_fraction"] < 1.0


def test_ph_is_reported_as_skipped_when_the_tool_is_missing(run, tmp_path, monkeypatch):
    from orthobinder.core import ph as ph_module

    monkeypatch.setattr(ph_module, "pdb2pqr_available", lambda interpreter=None: False)
    result = multitarget_ph(run, _table(tmp_path, run))
    assert result.n_ph == 0
    assert any("pdb2pqr is not available" in warning for warning in result.warnings)
    assert "d_net_charge" not in result.table.column_names()


def test_ph_columns_are_written_when_the_tool_is_present(run, tmp_path, monkeypatch):
    from orthobinder.core import ph as ph_module

    class _Delta:
        d_net_charge = 1.25
        n_charged_residues_changed = 2

    class _Sensitivity:
        delta = _Delta()

    monkeypatch.setattr(ph_module, "pdb2pqr_available", lambda interpreter=None: True)
    monkeypatch.setattr(
        ph_module,
        "ph_sensitivity",
        lambda *args, **kwargs: _Sensitivity(),
    )
    result = multitarget_ph(run, _table(tmp_path, run), ph_a=5.0, ph_b=9.0)
    row = result.table.rows[0]
    assert result.n_ph == 1
    assert row["d_net_charge"] == pytest.approx(1.25)
    assert row["n_charged_changed"] == 2


def test_skip_ph_silences_the_tool_check(run, tmp_path):
    result = multitarget_ph(run, _table(tmp_path, run), skip_ph=True)
    assert result.n_ph == 0
    assert not any("pdb2pqr" in warning for warning in result.warnings)


def test_a_row_without_a_structure_is_left_alone(run, tmp_path):
    table = DesignsTable.from_rows([{"Design": "d1", "pdb_path": None}])
    result = multitarget_ph(run, table, skip_ph=True)
    assert result.n_conservation == 0
    assert len(result.table) == 1
