"""Tests for structure I/O and chain bookkeeping.

The fixtures are synthetic two-chain peptides written as PDB text, so the test
suite never depends on a real target structure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("biotite")

from orthobinder.core import structure as st


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    # Fixed-width PDB columns: 13-16 atom name, 17 altLoc, 18-20 resName,
    # 22 chainID, 23-26 resSeq, 31-54 xyz, 55-60 occ, 61-66 b, 77-78 element.
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _residue(serial, res_name, chain, res_id, x0, sidechain=True):
    """Four backbone atoms plus, optionally, one side-chain atom."""
    lines = [
        _atom(serial, "N", res_name, chain, res_id, x0, 0.0, 0.0, "N"),
        _atom(serial + 1, "CA", res_name, chain, res_id, x0 + 1.5, 0.0, 0.0, "C"),
        _atom(serial + 2, "C", res_name, chain, res_id, x0 + 2.5, 1.0, 0.0, "C"),
        _atom(serial + 3, "O", res_name, chain, res_id, x0 + 2.5, 2.2, 0.0, "O"),
    ]
    if sidechain:
        lines.append(_atom(serial + 4, "CB", res_name, chain, res_id, x0 + 1.5, -1.5, 0.5, "C"))
    return lines


@pytest.fixture()
def complex_pdb(tmp_path: Path) -> Path:
    lines: list[str] = []
    serial = 1
    # Chain A: target, three residues with side chains.
    for i, (res, x0) in enumerate([("ALA", 0.0), ("GLY", 3.8), ("SER", 7.6)], start=1):
        lines += _residue(serial, res, "A", i, x0, sidechain=(res != "GLY"))
        serial += 5
    # Chain B: binder, three residues, backbone only.
    for i, x0 in enumerate([0.0, 3.8, 7.6], start=1):
        lines += _residue(serial, "ALA", "B", i, x0 + 20.0, sidechain=False)
        serial += 4
    lines.append("END")
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_read_structure_and_chains(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    assert st.chain_ids(atoms) == ["A", "B"]
    assert st.chain_lengths(atoms) == {"A": 3, "B": 3}


def test_sequence_of_maps_three_letter_codes(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    assert st.sequence_of(atoms, "A") == "AGS"
    assert st.sequence_of(atoms, "B") == "AAA"
    assert st.sequence_of(atoms) == "AGSAAA"


def test_unknown_residue_becomes_x(tmp_path: Path):
    lines = _residue(1, "ALA", "A", 1, 0.0) + _residue(6, "UNK", "A", 2, 3.8)
    path = tmp_path / "unk.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    assert st.sequence_of(st.read_structure(path), "A") == "AX"


def test_ca_coords_shape_and_backbone_detection(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    ca = st.ca_coords(atoms, "A")
    assert ca.shape == (3, 3)
    assert st.is_backbone_only(st.select_chain(atoms, "B")) is True
    assert st.is_backbone_only(st.select_chain(atoms, "A")) is False


def test_residue_keys_include_chain_and_number(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    keys = st.residue_keys(st.select_chain(atoms, "A"))
    assert [str(k) for k in keys] == ["A:1", "A:2", "A:3"]


def test_split_complex_separates_target_and_binder(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    target, binder = st.split_complex(atoms, ["B"])
    assert st.chain_ids(target) == ["A"]
    assert st.chain_ids(binder) == ["B"]
    with pytest.raises(KeyError):
        st.split_complex(atoms, ["Z"])


def test_select_chain_rejects_a_missing_chain(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    with pytest.raises(KeyError):
        st.select_chain(atoms, "Q")


def test_heavy_atom_coords_excludes_hydrogens(complex_pdb: Path):
    atoms = st.read_structure(complex_pdb)
    heavy = st.heavy_atom_coords(atoms)
    assert heavy.shape[0] == len(atoms)


def test_read_structure_reports_a_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        st.read_structure(tmp_path / "nope.pdb")


def test_write_pdb_roundtrip(complex_pdb: Path, tmp_path: Path):
    atoms = st.read_structure(complex_pdb)
    out = tmp_path / "nested" / "copy.pdb"
    st.write_pdb(out, atoms)
    again = st.read_structure(out)
    assert st.sequence_of(again) == st.sequence_of(atoms)
    assert np.allclose(st.ca_coords(again), st.ca_coords(atoms), atol=1e-3)
