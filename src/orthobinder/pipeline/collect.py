"""Stage 2: turn engine output into rows of the designs table.

Collection is deliberately separate from design: it reads the persisted jobs
of each engine, asks the adapter to parse its own output directory, and writes
the result into `tables/designs.csv`. Nothing is executed, so collection can be
re-run freely and can be run on a machine that has none of the engines
installed - only the output files and the adapter are needed.

## One rule that keeps the provenance model honest

An engine's self-reported metrics are written into the row as-is, because the
schema already knows that names like `i_pTM` are generator columns. But if an
engine reports a metric whose name is a *rescorer* column - `ipsae_min`, say -
writing it under that name would smuggle self-assessment into the table as
independent evidence, and the ranking stage would then trust it. Such a metric
is renamed to `<name>_self`. The information is kept; the claim is not.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from orthobinder.core.table import COLUMN_INDEX, DesignsTable, Provenance
from orthobinder.engines.base import DesignRecord
from orthobinder.pipeline.jobs import load_jobs
from orthobinder.run import Run


@dataclass
class CollectResult:
    """What collection produced."""

    table: DesignsTable
    per_engine: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def self_metric_column(name: str) -> str:
    """Column name for a self-reported metric, protecting the provenance model.

    A metric whose name belongs to an independent-rescoring column is renamed
    with a `_self` suffix so it can never be mistaken for cross-model evidence.
    """
    spec = COLUMN_INDEX.get(name)
    if spec is not None and spec.provenance is Provenance.RESCORER:
        return f"{name}_self"
    return name


def record_to_row(record: DesignRecord) -> dict[str, Any]:
    """One design record as a table row."""
    row: dict[str, Any] = {
        "Design": record.design_id,
        "Engine": record.engine,
        "Sequence": record.sequence,
        "pdb_path": str(record.structure_path) if record.structure_path else None,
        "target_chains": ",".join(record.target_chains),
        "binder_chains": ",".join(record.binder_chains),
    }
    for name, value in record.self_metrics.items():
        row[self_metric_column(name)] = value
    if row.get("Length") is None and record.sequence:
        row["Length"] = len(record.sequence)
    return row


def fill_chains(table: DesignsTable, run: Run) -> None:
    """Fill in chain columns an engine did not report.

    A backbone generator knows the target chains it was given but not which
    chain the binder ended up on, and it may write the binder first. The run
    declares the target chains; the binder is whatever chain the structure has
    that is not one of them.
    """
    from orthobinder.engines.base import read_cif_chain_sequences, read_pdb_chain_residues

    for row in table.rows:
        if not row.get("target_chains"):
            row["target_chains"] = ",".join(run.config.target_chains)
        if row.get("binder_chains"):
            continue
        path = row.get("pdb_path")
        if not path:
            continue
        resolved = run.resolve(path)
        try:
            # Engines write either format; a reader that only understands PDB
            # would silently leave every mmCIF design without a binder chain.
            if resolved.suffix.lower() in {".cif", ".mmcif"}:
                chains = read_cif_chain_sequences(resolved)
            else:
                chains = read_pdb_chain_residues(resolved)
        except Exception:
            continue
        target = set(run.config.target_chains)
        binder = [chain for chain in chains if chain not in target]
        if binder:
            row["binder_chains"] = ",".join(binder)


def collect_records(records: Iterable[DesignRecord]) -> DesignsTable:
    """Build a table from design records, keeping the first of each key."""
    table = DesignsTable()
    seen: set[tuple] = set()
    for record in records:
        row = record_to_row(record)
        key = (row.get("Design"), row.get("Model"))
        if key in seen:
            continue
        seen.add(key)
        table.add_row(row)
    return table


def collect_run(run: Run, engines: list[str] | None = None) -> CollectResult:
    """Parse the output of every configured generator into the designs table."""
    from orthobinder.engines import registry

    names = engines if engines is not None else list(run.config.generators)
    if not names:
        raise ValueError(
            "no generators configured; pass --engine or set `generators` in run.yaml"
        )
    result = CollectResult(table=DesignsTable())
    all_records: list[DesignRecord] = []
    for name in names:
        directory = run.engine_dir(registry.ALIASES.get(name, name))
        try:
            jobs = load_jobs(directory)
        except FileNotFoundError as exc:
            result.warnings.append(f"{name}: {exc}")
            continue
        adapter = registry.get_engine(name)
        count = 0
        for job in jobs:
            try:
                records = adapter.parse(job)
            except Exception as exc:
                result.warnings.append(f"{name}: parsing {job.name or job.shard} failed ({exc})")
                continue
            all_records.extend(records)
            count += len(records)
        result.per_engine[name] = count
        if count == 0:
            result.warnings.append(f"{name}: no designs recovered")

    result.table = collect_records(all_records)
    fill_chains(result.table, run)
    return result
