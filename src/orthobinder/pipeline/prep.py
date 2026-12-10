"""Stage 1: turn a user-supplied target structure into a clean, known target.

Three things happen here, and each exists because skipping it silently
corrupts everything downstream:

1. The structure is reduced to protein atoms of the requested chains. Waters,
   ligands and hydrogens change SASA and contact counts; a ligand left in the
   target is a phantom interface.
2. Chain ranges are recorded from the *real* residue numbering. Generators that
   build contigs need true numbers: assuming "A1-N" breaks on any structure
   whose numbering does not start at 1.
3. Hotspots are recorded against that numbering, and a remapping helper is
   provided for engines that renumber the target chain - a renumbering engine
   turns every hotspot into a miss, and the resulting hotspot_fraction of 0
   looks like a design failure rather than an indexing bug.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orthobinder.core import structure as st
from orthobinder.run import Hotspot, Run


@dataclass
class PrepResult:
    """What preparation produced."""

    target_pdb: Path
    chains: list[str]
    n_residues: int
    chain_ranges: dict[str, tuple[int, int]]
    sequences: dict[str, str]
    warnings: list[str] = field(default_factory=list)


def chain_ranges(atoms) -> dict[str, tuple[int, int]]:
    """True (min, max) residue numbers per protein chain.

    Non-protein records (waters, ligands) are ignored: they carry blank or
    unrelated chain ids and would otherwise appear as a phantom chain.
    """
    out: dict[str, tuple[int, int]] = {}
    atoms = st.protein_atoms(atoms)
    for chain in st.chain_ids(atoms):
        ids = [key.res_id for key in st.residue_keys(st.select_chain(atoms, chain))]
        if ids:
            out[chain] = (min(ids), max(ids))
    return out


def clean_target(source: str | Path, chains: list[str], out_path: str | Path) -> Path:
    """Write a protein-only structure containing just the requested chains."""
    atoms = st.read_structure(source)
    atoms = st.protein_atoms(atoms)
    present = set(st.chain_ids(atoms))
    missing = [c for c in chains if c not in present]
    if missing:
        raise KeyError(f"chain(s) {missing} not in {source} (have {sorted(present)})")
    keep = atoms[[c in set(chains) for c in atoms.chain_id]]
    out_path = Path(out_path)
    st.write_pdb(out_path, keep)
    return out_path


def remap_hotspots_by_order(
    hotspots: list[Hotspot],
    reference_atoms,
    renumbered_atoms,
) -> tuple[list[Hotspot], list[Hotspot]]:
    """Remap hotspots from one numbering to another by residue *order*.

    Some engines renumber the target chain to 1..N in their output. Residue
    numbers then carry no information, but residue order does. Returns
    (mapped, unmapped): hotspots whose residue is absent from the reference
    are returned unchanged in the second list so the caller can warn instead of
    silently scoring a typo as a miss.
    """
    ref_ids: dict[str, list[int]] = {}
    for chain in st.chain_ids(reference_atoms):
        ref_ids[chain] = [k.res_id for k in st.residue_keys(st.select_chain(reference_atoms, chain))]
    new_ids: dict[str, list[int]] = {}
    for chain in st.chain_ids(renumbered_atoms):
        new_ids[chain] = [
            k.res_id for k in st.residue_keys(st.select_chain(renumbered_atoms, chain))
        ]

    mapped: list[Hotspot] = []
    unmapped: list[Hotspot] = []
    for hotspot in hotspots:
        reference = ref_ids.get(hotspot.chain)
        target = new_ids.get(hotspot.chain)
        if not reference or not target or hotspot.resnum not in reference:
            unmapped.append(hotspot)
            continue
        ordinal = reference.index(hotspot.resnum)
        if ordinal >= len(target):
            unmapped.append(hotspot)
            continue
        mapped.append(Hotspot(chain=hotspot.chain, resnum=target[ordinal], resname=hotspot.resname))
    return mapped, unmapped


def load_target_facts(run: Run) -> dict[str, Any]:
    """Facts recorded by prepare(): chains, ranges and sequences."""
    path = run.target_dir / "target.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `orthobinder prep` first")
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(run: Run) -> PrepResult:
    """Clean the target, record its facts, and write them next to the structure."""
    warnings: list[str] = []
    source = run.resolve(run.config.target_pdb)
    out = run.target_dir / "target.pdb"
    clean_target(source, run.config.target_chains, out)

    atoms = st.read_structure(out)
    sequences = {chain: st.sequence_of(atoms, chain) for chain in st.chain_ids(atoms)}
    ranges = chain_ranges(atoms)
    n_residues = sum(len(seq) for seq in sequences.values())

    if st.is_backbone_only(atoms):
        warnings.append(
            "target is backbone-only; side chains are missing and interface "
            "geometry will be systematically underestimated"
        )
    for chain, (lo, hi) in ranges.items():
        if lo != 1:
            warnings.append(
                f"chain {chain} starts at residue {lo}, not 1; contigs must use the "
                f"real range {lo}-{hi}"
            )
    for hotspot in run.config.hotspots:
        chain_ids = [k.res_id for k in st.residue_keys(st.select_chain(atoms, hotspot.chain))] \
            if hotspot.chain in st.chain_ids(atoms) else []
        if hotspot.resnum not in chain_ids:
            warnings.append(
                f"hotspot {hotspot} is not present in the cleaned target; it will "
                "count against hotspot_fraction"
            )

    facts = {
        "chains": st.chain_ids(atoms),
        "n_residues": n_residues,
        "chain_ranges": {chain: list(rng) for chain, rng in ranges.items()},
        "sequences": sequences,
    }
    (run.target_dir / "target.json").write_text(
        json.dumps(facts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return PrepResult(
        target_pdb=out,
        chains=st.chain_ids(atoms),
        n_residues=n_residues,
        chain_ranges=ranges,
        sequences=sequences,
        warnings=warnings,
    )
