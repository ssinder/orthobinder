"""Structure I/O and the small amount of chain bookkeeping every stage needs.

Deliberately thin: this module owns file formats and atom selection, nothing
else. Scoring lives in scoring modules, geometry in core.geometry.

biotite is the only structure backend. Its API moved between major versions
(module-level get_structure in 2.x, methods on the file object in 1.x), so all
backend calls are funnelled through the two private helpers below and nowhere
else - that is the single place to adapt if biotite changes again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # biotite is an optional extra: the package must import without it.
    import biotite.structure as struc
    import biotite.structure.io.pdb as pdb_io
    import biotite.structure.io.pdbx as pdbx_io

    _HAVE_BIOTITE = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    struc = None  # type: ignore[assignment]
    pdb_io = None  # type: ignore[assignment]
    pdbx_io = None  # type: ignore[assignment]
    _HAVE_BIOTITE = False


# Standard 20 plus the handful of residues that show up in designed structures.
# Unknown residues become X rather than raising: a designed binder with one
# non-canonical residue should still be scoreable.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}

BACKBONE_ATOM_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})


def require_biotite() -> None:
    """Raise a actionable error if the structure extra is not installed."""
    if not _HAVE_BIOTITE:
        raise ImportError(
            "structure handling needs biotite: pip install 'orthobinder[structure]'"
        )


@dataclass(frozen=True, order=True)
class ResidueKey:
    """Identity of one residue: chain, sequence number and insertion code."""

    chain: str
    res_id: int
    ins_code: str = ""

    def __str__(self) -> str:
        return f"{self.chain}:{self.res_id}{self.ins_code}"


def read_structure(path: str | Path, model: int = 1) -> struc.AtomArray:
    """Read a PDB or mmCIF file and return the requested model as an AtomArray.

    Only the first model is used by default: an NMR ensemble or a multi-model
    prediction file is not one structure, and silently concatenating models is a
    classic source of nonsense contact counts.
    """
    require_biotite()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif", ".bcif"}:
        f = pdbx_io.CIFFile.read(str(path))
        atoms = pdbx_io.get_structure(f, model=model)
    else:
        f = pdb_io.PDBFile.read(str(path))
        atoms = pdb_io.get_structure(f, model=model)
    return atoms


def write_pdb(path: str | Path, atoms: struc.AtomArray) -> None:
    """Write an AtomArray as PDB. Used for intermediates, never for submission."""
    require_biotite()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = pdb_io.PDBFile()
    pdb_io.set_structure(f, atoms)
    f.write(str(path))


def protein_atoms(atoms: struc.AtomArray) -> struc.AtomArray:
    """Drop waters, ligands and nucleotides; keep the amino-acid polymer."""
    require_biotite()
    mask = struc.filter_amino_acids(atoms)
    return atoms[mask]


def chain_ids(atoms: struc.AtomArray) -> list[str]:
    """Chain identifiers in order of first appearance."""
    require_biotite()
    return [str(c) for c in struc.get_chains(atoms)]


def select_chain(atoms: struc.AtomArray, chain: str) -> struc.AtomArray:
    """All atoms of one chain. Raises if the chain is absent, rather than
    returning an empty selection that silently scores as zero contacts."""
    require_biotite()
    sel = atoms[atoms.chain_id == chain]
    if len(sel) == 0:
        raise KeyError(f"chain {chain!r} not present (have: {chain_ids(atoms)})")
    return sel


def residue_keys(atoms: struc.AtomArray) -> list[ResidueKey]:
    """One ResidueKey per residue, in file order."""
    require_biotite()
    keys: list[ResidueKey] = []
    starts = struc.get_residue_starts(atoms)
    has_ins = "ins_code" in atoms.get_annotation_categories()
    for start in starts:
        atom = atoms[start]
        ins = str(atom.ins_code).strip() if has_ins else ""
        keys.append(ResidueKey(str(atom.chain_id), int(atom.res_id), ins))
    return keys


def sequence_of(atoms: struc.AtomArray, chain: str | None = None) -> str:
    """One-letter sequence of a chain (or of the whole array), file order.

    Residues with no known three-letter code become X. Modified residues that
    map onto a parent amino acid (MSE -> M, HSD -> H) keep the parent letter, so
    a sequence comparison is not broken by a single modified residue.
    """
    require_biotite()
    sel = atoms if chain is None else select_chain(atoms, chain)
    if len(sel) == 0:
        return ""
    letters: list[str] = []
    for start in struc.get_residue_starts(sel):
        res_name = str(sel[start].res_name).strip().upper()
        letters.append(THREE_TO_ONE.get(res_name, "X"))
    return "".join(letters)


def ca_coords(atoms: struc.AtomArray, chain: str | None = None) -> np.ndarray:
    """C-alpha coordinates as an (N, 3) array, one row per residue."""
    require_biotite()
    sel = atoms if chain is None else select_chain(atoms, chain)
    ca = sel[sel.atom_name == "CA"]
    if len(ca) == 0:
        raise ValueError("no CA atoms found; is this a protein structure?")
    return np.asarray(ca.coord, dtype=np.float64)


def heavy_atom_coords(atoms: struc.AtomArray) -> np.ndarray:
    """Coordinates of all non-hydrogen atoms as an (N, 3) array."""
    require_biotite()
    element = np.char.upper(np.asarray(atoms.element, dtype=str))
    return np.asarray(atoms[element != "H"].coord, dtype=np.float64)


def is_backbone_only(atoms: struc.AtomArray) -> bool:
    """True when the structure carries no side-chain heavy atoms.

    Backbone-only designs (the raw output of a backbone generator) have
    systematically lower buried surface area and no hydrogen bonds. Scoring them
    next to all-atom designs without flagging it is comparing different things.
    """
    require_biotite()
    names = {str(n).strip().upper() for n in atoms.atom_name}
    return names.issubset(BACKBONE_ATOM_NAMES)


def split_complex(
    atoms: struc.AtomArray,
    binder_chains: Sequence[str],
) -> tuple[struc.AtomArray, struc.AtomArray]:
    """Split a complex into (target, binder) by chain id.

    binder_chains must name every chain that belongs to the designed binder;
    everything else is treated as target. Raises when a named chain is missing,
    because a typo here silently turns an interface score into a self-score.
    """
    require_biotite()
    present = set(chain_ids(atoms))
    missing = [c for c in binder_chains if c not in present]
    if missing:
        raise KeyError(f"binder chain(s) {missing} not in structure (have {sorted(present)})")
    binder_mask = np.isin(atoms.chain_id, list(binder_chains))
    return atoms[~binder_mask], atoms[binder_mask]


def chain_lengths(atoms: struc.AtomArray) -> dict[str, int]:
    """Residue count per chain - a quick sanity check on what was produced."""
    require_biotite()
    out: dict[str, int] = {}
    for chain in chain_ids(atoms):
        out[chain] = len(struc.get_residue_starts(select_chain(atoms, chain)))
    return out
