"""Final stage: turn a ranked table into files somebody can act on.

A shortlist is only useful if it is reproducible and self-describing, so the
export always writes the policy that produced it next to the results. Six
months later "why was this design ranked first" should be answerable from the
submission directory alone.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from orthobinder import __version__
from orthobinder.core.table import DesignsTable, Provenance, columns_by
from orthobinder.pipeline.rank import RankingPolicy
from orthobinder.run import Run


@dataclass
class ExportResult:
    """What the export wrote."""

    ranked_csv: Path
    fasta: Path | None
    config_json: Path
    structures: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def provenance_summary(table: DesignsTable) -> dict[str, list[str]]:
    """Which columns of this table come from which kind of evidence."""
    present = set(table.column_names())
    return {
        provenance.value: [c for c in columns_by(provenance) if c in present]
        for provenance in Provenance
    }


def export(
    run: Run,
    ranked: DesignsTable,
    policy: RankingPolicy,
    out_dir: str | Path | None = None,
) -> ExportResult:
    """Write ranked.csv, a FASTA, the structures and the scoring config."""
    out = Path(out_dir) if out_dir else run.submit_dir
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    ranked_csv = ranked.to_csv(out / "ranked.csv")

    fasta_path: Path | None = None
    if "Sequence" in ranked.column_names():
        fasta_path = out / "submission.fasta"
        lines: list[str] = []
        for row in ranked.rows:
            sequence = row.get("Sequence")
            if not sequence:
                warnings.append(f"{row.get('Design')}: no sequence, skipped in FASTA")
                continue
            rank = row.get("Rank")
            header = f">{rank}_{row.get('Design')}" if rank else f">{row.get('Design')}"
            lines.append(header)
            lines.append(str(sequence))
        fasta_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    else:
        warnings.append("table has no Sequence column; no FASTA written")

    structures: list[Path] = []
    structures_dir = out / "structures"
    if "pdb_path" in ranked.column_names():
        structures_dir.mkdir(exist_ok=True)
        for row in ranked.rows:
            source = row.get("pdb_path")
            if not source:
                warnings.append(f"{row.get('Design')}: no structure path")
                continue
            source_path = run.resolve(source)
            if not source_path.exists():
                warnings.append(f"{row.get('Design')}: structure {source_path} not found")
                continue
            rank = row.get("Rank")
            name = f"{rank}_{row.get('Design')}" if rank else str(row.get("Design"))
            destination = structures_dir / f"{name}{source_path.suffix or '.pdb'}"
            shutil.copy2(source_path, destination)
            structures.append(destination)

    config = {
        "orthobinder_version": __version__,
        "policy": policy.as_dict(),
        "provenance": provenance_summary(ranked),
        "n_designs": len(ranked),
    }
    config_json = out / "scoring_config.json"
    config_json.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return ExportResult(
        ranked_csv=ranked_csv,
        fasta=fasta_path,
        config_json=config_json,
        structures=structures,
        warnings=warnings,
    )
