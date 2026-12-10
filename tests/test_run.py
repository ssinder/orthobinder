"""Tests for the run directory contract and target preparation."""

from __future__ import annotations

from pathlib import Path

import pytest

from orthobinder.core import structure as st
from orthobinder.pipeline.prep import chain_ranges, clean_target, prepare, remap_hotspots_by_order
from orthobinder.run import Hotspot, Run, RunConfig, parse_hotspots


def _atom(serial, name, res_name, chain, res_id, x, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2s}"
    )


def _residue(serial, res_name, chain, res_id, x0):
    return [
        _atom(serial, "N", res_name, chain, res_id, x0, "N"),
        _atom(serial + 1, "CA", res_name, chain, res_id, x0 + 1.5, "C"),
        _atom(serial + 2, "C", res_name, chain, res_id, x0 + 2.5, "C"),
        _atom(serial + 3, "O", res_name, chain, res_id, x0 + 2.5, "O"),
        _atom(serial + 4, "CB", res_name, chain, res_id, x0 + 1.5, "C"),
    ]


def _write_target(path: Path, first_res: int = 18, n: int = 4) -> Path:
    lines: list[str] = []
    serial = 1
    for i in range(n):
        lines += _residue(serial, "ALA", "A", first_res + i, 3.8 * i)
        serial += 5
    lines.append("HETATM 900  O   HOH A 999       0.000   0.000   0.000  1.00  0.00           O")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_hotspot_parsing():
    assert parse_hotspots("A:56,A:45") == [Hotspot("A", 56), Hotspot("A", 45)]
    assert parse_hotspots("A:56:TYR")[0].resname == "TYR"
    assert parse_hotspots("") == []
    assert parse_hotspots(None) == []
    with pytest.raises(ValueError):
        Hotspot.parse("A")
    with pytest.raises(ValueError):
        Hotspot.parse("A:x")


def test_run_create_and_open(tmp_path: Path):
    config = RunConfig(name="demo", target_pdb="target.pdb", hotspots=[Hotspot("A", 20)])
    run = Run.create(tmp_path / "run", config)
    for directory in (run.target_dir, run.design_dir, run.tables_dir, run.logs_dir):
        assert directory.is_dir()
    again = Run.open(tmp_path / "run")
    assert again.config.name == "demo"
    assert again.config.hotspots == [Hotspot("A", 20)]


def test_run_root_is_absolute(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Run.create("relative_run", RunConfig(name="d", target_pdb="t.pdb"))
    assert run.root.is_absolute()
    # Every path derived from the run must be absolute too: engines are started
    # with their own working directory.
    assert run.engine_dir("bindcraft").is_absolute()
    assert run.designs_table.is_absolute()


def test_run_create_refuses_to_overwrite(tmp_path: Path):
    config = RunConfig(name="demo", target_pdb="target.pdb")
    Run.create(tmp_path / "run", config)
    with pytest.raises(FileExistsError):
        Run.create(tmp_path / "run", config)


def test_run_open_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Run.open(tmp_path / "nope")


def test_run_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown key"):
        RunConfig.from_dict({"name": "x", "target_pdb": "y", "bogus": 1})


def test_engine_dir_rejects_a_bad_kind(tmp_path: Path):
    run = Run.create(tmp_path / "run", RunConfig(name="d", target_pdb="t.pdb"))
    assert run.engine_dir("bindcraft") == run.design_dir / "bindcraft"
    assert run.engine_dir("boltz2", kind="rescore") == run.rescore_dir / "boltz2"
    with pytest.raises(ValueError):
        run.engine_dir("x", kind="nonsense")


def test_clean_target_drops_water_and_keeps_requested_chain(tmp_path: Path):
    source = _write_target(tmp_path / "raw.pdb")
    out = clean_target(source, ["A"], tmp_path / "clean.pdb")
    atoms = st.read_structure(out)
    assert st.chain_ids(atoms) == ["A"]
    assert len(atoms) == 4 * 5


def test_clean_target_rejects_a_missing_chain(tmp_path: Path):
    source = _write_target(tmp_path / "raw.pdb")
    with pytest.raises(KeyError):
        clean_target(source, ["Z"], tmp_path / "clean.pdb")


def test_chain_ranges_use_real_numbering(tmp_path: Path):
    source = _write_target(tmp_path / "raw.pdb", first_res=18, n=4)
    atoms = st.read_structure(source)
    assert chain_ranges(atoms) == {"A": (18, 21)}


def test_prepare_warns_about_a_hotspot_that_is_absent(tmp_path: Path):
    source = _write_target(tmp_path / "raw.pdb", first_res=18, n=4)
    config = RunConfig(
        name="demo",
        target_pdb=str(source),
        hotspots=[Hotspot("A", 19), Hotspot("A", 999)],
    )
    run = Run.create(tmp_path / "run", config)
    result = prepare(run)
    assert result.n_residues == 4
    assert result.chain_ranges == {"A": (18, 21)}
    assert any("A:999" in w for w in result.warnings)
    assert not any("A:19" in w for w in result.warnings)
    # Numbering that does not start at 1 must be called out.
    assert any("starts at residue 18" in w for w in result.warnings)


def test_remap_hotspots_by_order_follows_residue_order(tmp_path: Path):
    original = _write_target(tmp_path / "orig.pdb", first_res=18, n=4)
    renumbered = _write_target(tmp_path / "renum.pdb", first_res=1, n=4)
    ref_atoms = st.read_structure(original)
    new_atoms = st.read_structure(renumbered)

    mapped, unmapped = remap_hotspots_by_order(
        [Hotspot("A", 18), Hotspot("A", 21), Hotspot("A", 999)], ref_atoms, new_atoms
    )
    assert [str(h) for h in mapped] == ["A:1", "A:4"]
    assert [str(h) for h in unmapped] == ["A:999"]


def test_remap_hotspots_handles_a_missing_chain(tmp_path: Path):
    original = _write_target(tmp_path / "orig.pdb")
    atoms = st.read_structure(original)
    mapped, unmapped = remap_hotspots_by_order([Hotspot("Z", 1)], atoms, atoms)
    assert mapped == []
    assert [str(h) for h in unmapped] == ["Z:1"]
