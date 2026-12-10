"""Stage 3: add model-free interface geometry to the designs table.

This stage adds the columns no neural network can bias: buried surface area,
contact counts, clashes and hotspot satisfaction. It also carries two
bookkeeping columns that exist because ignoring them produces numbers that
look fine and are wrong:

* ``missing_pdb`` - the structure could not be read. The geometry columns stay
  empty rather than being filled with zeros, because a zero is a claim.
* ``backbone_only`` - the structure has no side chains. Its buried area and
  hydrogen-bond proxy are systematically depressed, so it must not be compared
  with all-atom designs. The stage flags it; the ranking stage can then decide.

## The hotspot renumbering trap

Some engines renumber the target chain in their output, typically to 1..N. A
hotspot declared against the original numbering then refers to a residue that
does not exist in the design file, every hotspot misses, and the resulting
``hotspot_fraction`` of 0.0 looks exactly like a design that ignored the
epitope. The reference workspace hit this and lost real designs to it.

This stage detects the situation instead of trusting it: if a declared hotspot
is absent from the design but the chain lengths match the cleaned target, the
hotspots are remapped by residue *order* and the remapping is reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from orthobinder.core import structure as st
from orthobinder.core.interface import InterfaceMetrics, score_complex
from orthobinder.core.table import DesignsTable
from orthobinder.pipeline.prep import remap_hotspots_by_order
from orthobinder.run import Hotspot, Run


@dataclass
class ScoreResult:
    """What the geometry stage did."""

    table: DesignsTable
    n_scored: int = 0
    n_missing: int = 0
    n_backbone_only: int = 0
    n_remapped: int = 0
    warnings: list[str] = field(default_factory=list)


def _declared_hotspots(run: Run) -> list[dict[str, object]]:
    return [{"chain": h.chain, "resnum": h.resnum} for h in run.config.hotspots]


def _residue_numbering(atoms) -> dict[str, list[int]]:
    return {
        chain: [key.res_id for key in st.residue_keys(st.select_chain(atoms, chain))]
        for chain in st.chain_ids(atoms)
    }


def resolve_hotspots(
    declared: Sequence[Hotspot],
    design_atoms,
    reference_atoms,
) -> tuple[list[Hotspot], str]:
    """Return the hotspots to score with, and how they were resolved.

    "direct" - every declared hotspot exists in the design as written.
    "remapped" - the design renumbers the target chain; hotspots were remapped
    by residue order. "declared" - nothing could be matched and the hotspots are
    scored as declared, so absent ones count against the fraction.
    """
    if not declared:
        return [], "declared"
    numbering = _residue_numbering(design_atoms)
    if all(h.resnum in numbering.get(h.chain, []) for h in declared):
        return list(declared), "direct"
    if reference_atoms is None:
        return list(declared), "declared"
    reference_numbering = _residue_numbering(reference_atoms)
    same_length = all(
        len(reference_numbering.get(chain, [])) == len(numbering.get(chain, []))
        for chain in reference_numbering
        if chain in numbering
    )
    if not same_length:
        return list(declared), "declared"
    mapped, unmapped = remap_hotspots_by_order(declared, reference_atoms, design_atoms)
    return mapped + unmapped, "remapped"


def score_run(
    run: Run,
    table: DesignsTable | None = None,
    hotspot_cutoff: float = 5.0,
    limit: int | None = None,
) -> ScoreResult:
    """Add geometry columns to the designs table of a run."""
    if table is None:
        if not run.designs_table.exists():
            raise FileNotFoundError(f"{run.designs_table} not found; run `orthobinder collect` first")
        table = DesignsTable.from_csv(run.designs_table)

    declared = list(run.config.hotspots)
    reference_path = run.target_dir / "target.pdb"
    reference_atoms = st.read_structure(reference_path) if reference_path.exists() else None

    result = ScoreResult(table=table)
    rows = table.rows if limit is None else table.rows[:limit]
    for row in rows:
        path = row.get("pdb_path")
        binder_chains = [
            c.strip() for c in str(row.get("binder_chains") or "").split(",") if c.strip()
        ] or list(run.config.binder_chains)
        if not path:
            result.warnings.append(f"{row.get('Design')}: no pdb_path")
            row["missing_pdb"] = True
            result.n_missing += 1
            continue
        try:
            atoms = st.read_structure(run.resolve(path))
        except Exception as exc:
            result.warnings.append(f"{row.get('Design')}: cannot read {path} ({exc})")
            row["missing_pdb"] = True
            result.n_missing += 1
            continue

        if not binder_chains:
            result.warnings.append(
                f"{row.get('Design')}: no binder_chains, cannot split the complex"
            )
            row["missing_pdb"] = True
            result.n_missing += 1
            continue

        row["missing_pdb"] = False
        row["backbone_only"] = st.is_backbone_only(
            atoms[[c in set(binder_chains) for c in atoms.chain_id]]
        )
        if row["backbone_only"]:
            result.n_backbone_only += 1

        try:
            hotspots, how = resolve_hotspots(declared, atoms, reference_atoms)
            if how == "remapped":
                result.n_remapped += 1
                result.warnings.append(
                    f"{row.get('Design')}: target chain was renumbered by the engine; "
                    "hotspots were remapped by residue order"
                )
            metrics: InterfaceMetrics = score_complex(
                atoms,
                binder_chains,
                [{"chain": h.chain, "resnum": h.resnum} for h in hotspots],
                hotspot_cutoff=hotspot_cutoff,
            )
        except Exception as exc:
            result.warnings.append(f"{row.get('Design')}: scoring failed ({exc})")
            row["missing_pdb"] = True
            result.n_missing += 1
            continue

        row.update(metrics.as_row())
        if metrics.has_negative_area:
            result.warnings.append(
                f"{row.get('Design')}: negative buried area "
                f"({metrics.interface_area} A^2) - broken coordinates or a wrong chain split"
            )
        result.n_scored += 1

    return result
