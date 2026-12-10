"""The designs table: one row per design, one column per metric, and - the
part that matters - a record of where each metric came from.

A binder campaign lives or dies on this distinction:

* **identity** columns say which design a row is about. They are not evidence
  and are never weighted.
* **generator** columns are the design engine grading its own homework. The
  engine that made the design also predicted its structure, so these numbers
  share the engine's biases. They are weak evidence and are weighted lightly.
* **rescorer** columns come from a *different* model that never saw the design
  process. Agreement between a generator and a rescorer is the whole point.
* **geometry** columns are computed from coordinates by no neural network at
  all. They cannot flatter anyone.
* **derived** columns are aggregations and ranking products of the above.

Keeping provenance in the schema rather than in a wiki page means the ranking
code can refuse to lean on self-reported metrics, and a reader of a results
table can see which columns are evidence and which are opinion.

The table is deliberately dependency-light: rows are plain dicts and CSV
round-trips through the standard library, so it works on a login node with
nothing but numpy installed. A caller who wants pandas can build a DataFrame
from ``table.rows`` in one line; the package does not depend on it.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Provenance(str, Enum):
    """Where a metric comes from."""

    IDENTITY = "identity"
    GENERATOR = "generator"
    RESCORER = "rescorer"
    GEOMETRY = "geometry"
    DERIVED = "derived"


@dataclass(frozen=True)
class Column:
    """One column of the designs table."""

    name: str
    provenance: Provenance
    dtype: type
    description: str
    higher_is_better: bool | None = None
    unit: str | None = None


def _c(name, prov, dtype, desc, better=None, unit=None) -> Column:
    return Column(name, prov, dtype, desc, better, unit)


IDENT, G, R, M, D = (
    Provenance.IDENTITY,
    Provenance.GENERATOR,
    Provenance.RESCORER,
    Provenance.GEOMETRY,
    Provenance.DERIVED,
)

COLUMNS: tuple[Column, ...] = (
    # --- identity -------------------------------------------------------
    _c("Design", IDENT, str, "Design identifier, unique within a run"),
    _c("Model", IDENT, int, "Which of the engine's per-design models this row is"),
    _c("Engine", IDENT, str, "Engine that produced the design"),
    _c("Protocol", IDENT, str, "Engine protocol or profile name"),
    _c("Seed", IDENT, int, "Design random seed"),
    _c("Length", IDENT, int, "Binder length in residues"),
    _c("Sequence", IDENT, str, "Binder sequence, one-letter code"),
    _c("pdb_path", IDENT, str, "Path to the design structure"),
    _c("source_dir", IDENT, str, "Directory the design was collected from"),
    _c("target_chains", IDENT, str, "Comma-separated target chain ids"),
    _c("binder_chains", IDENT, str, "Comma-separated binder chain ids"),
    # --- generator self-assessment --------------------------------------
    _c("pLDDT", G, float, "Predicted local distance difference test", True),
    _c("pTM", G, float, "Predicted TM-score of the complex", True),
    _c("i_pTM", G, float, "Interface pTM as reported by the generator", True),
    _c("i_pAE", G, float, "Interface PAE as reported by the generator", False, "A"),
    _c("i_pLDDT", G, float, "Interface pLDDT as reported by the generator", True),
    _c("pAE", G, float, "Global PAE as reported by the generator", False, "A"),
    _c("ss_pLDDT", G, float, "Secondary-structure pLDDT", True),
    _c("Unrelaxed_Clashes", G, int, "Clashes before relaxation", False),
    _c("Relaxed_Clashes", G, int, "Clashes after relaxation", False),
    _c("Binder_Energy_Score", G, float, "Interface energy from the generator", False),
    _c("Surface_Hydrophobicity", G, float, "Binder surface hydrophobicity", False),
    _c("ShapeComplementarity", G, float, "Interface shape complementarity", True),
    _c("MPNN_score", G, float, "Sequence negative log-likelihood", False),
    _c("MPNN_seq_recovery", G, float, "Sequence recovery against the backbone", True),
    _c("Helicity", G, float, "Helix fraction of the binder", None),
    _c("Target_Hotspot", G, str, "Hotspot label the generator used"),
    _c("InterfaceResidues", G, str, "Interface residues as the generator sees them"),
    # --- model-independent geometry -------------------------------------
    _c("interface_area", M, float, "Buried surface area", True, "A^2"),
    _c("interface_area_frac", M, float, "Buried area over free binder area", True),
    _c("n_contact_pairs", M, int, "Distinct contacting residue pairs", True),
    _c("n_interface_residues", M, int, "Binder residues at the interface", True),
    _c("frac_binder_buried", M, float, "Fraction of binder residues buried", True),
    _c("n_hbonds", M, int, "N/O atom pairs within 3.5 A (distance proxy only)", True),
    _c("n_clashes", M, int, "Heavy-atom pairs closer than 2.0 A", False),
    _c("hotspot_fraction", M, float, "Declared hotspots contacted", True),
    _c("n_hotspots_hit", M, int, "Declared hotspots contacted", True),
    _c("n_hotspots_total", M, int, "Declared hotspots"),
    _c("missing_pdb", M, bool, "Structure missing or unparseable"),
    _c("backbone_only", M, bool, "Backbone-only structure; geometry not comparable"),
    # --- independent rescoring ------------------------------------------
    _c("ipsae_min", R, float, "ipSAE from an independent model", True),
    _c("ipsae_bt", R, float, "ipSAE, binder as source chain", True),
    _c("ipsae_tb", R, float, "ipSAE, target as source chain", True),
    _c("ipsae_min_worst", R, float, "Worst ipSAE across seeds", True),
    _c("ipsae_min_mean", R, float, "Mean ipSAE across seeds", True),
    _c("ipsae_best", R, float, "Best per-chain-pair ipSAE", True),
    _c("ipsae_best_mean", R, float, "Mean of best ipSAE across seeds", True),
    _c("ipsae_best_worst", R, float, "Worst of best ipSAE across seeds", True),
    _c("boltz_iptm", R, float, "Boltz-2 interface pTM", True),
    _c("boltz_iptm_worst", R, float, "Worst Boltz-2 ipTM across seeds", True),
    _c("boltz_iptm_mean", R, float, "Mean Boltz-2 ipTM across seeds", True),
    _c("boltz_plddt", R, float, "Boltz-2 complex pLDDT", True),
    _c("boltz_binder_plddt", R, float, "Boltz-2 binder pLDDT", True),
    _c("refold_interface_pae", R, float, "Mean interface PAE after refolding", False, "A"),
    _c("refold_interface_pae_min", R, float, "Minimum interface PAE after refolding", False, "A"),
    _c("refold_n_contact", R, int, "Contacts after refolding", True),
    _c("ef2_ipsae_min", R, float, "ipSAE from the reference rescoring model", True),
    _c("ef2_ipsae_mean", R, float, "Mean ipSAE across seeds", True),
    _c("ef2_ipsae_bt", R, float, "ipSAE, binder as source chain", True),
    _c("ef2_ipsae_tb", R, float, "ipSAE, target as source chain", True),
    _c("ef2_ipsae_best", R, float, "Best per-chain-pair ipSAE", True),
    _c("ef2_iptm", R, float, "Reference model interface pTM", True),
    _c("ef2_ptm", R, float, "Reference model pTM", True),
    _c("ef2_binder_plddt", R, float, "Reference model binder pLDDT", True),
    _c("ef2_target_plddt", R, float, "Reference model target pLDDT", True),
    _c("ef2_interface_pae", R, float, "Reference model interface PAE", False, "A"),
    # --- multi-target and pH --------------------------------------------
    _c("n_variants", D, int, "Target variants considered"),
    _c("n_conserved_interface", D, int, "Interface target residues conserved", True),
    _c("interface_conserved_fraction", D, float, "Fraction of interface conserved", True),
    _c("d_net_charge", D, float, "Interface net-charge shift between two pH values", None),
    _c("n_charged_changed", D, int, "Interface residues whose charge changed", None),
    # --- ranking ---------------------------------------------------------
    _c("composite_score", D, float, "Weighted composite score", True),
    _c("Rank", D, int, "Final rank, 1 is best", False),
)

COLUMN_INDEX: dict[str, Column] = {c.name: c for c in COLUMNS}


def column(name: str) -> Column:
    """Look up a column definition, or raise with a useful message."""
    try:
        return COLUMN_INDEX[name]
    except KeyError:
        raise KeyError(f"unknown column {name!r}") from None


def columns_by(provenance: Provenance) -> list[str]:
    """Names of all columns with the given provenance."""
    return [c.name for c in COLUMNS if c.provenance is provenance]


def _coerce(value: Any, dtype: type) -> Any:
    """Best-effort conversion of a CSV cell to the column type."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in {"nan", "none", "null"}:
            return None
        value = text
    if dtype is bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "yes"}
    if dtype is int:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None
    if dtype is float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return None if math.isnan(number) else number
    return str(value)


def _serialise(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(value)
    return str(value)


@dataclass
class DesignsTable:
    """A table of designs with a known column schema.

    Rows are dicts; column order follows the schema first, then any extra
    columns in first-seen order. Unknown columns are allowed - engines invent
    metrics faster than schemas are updated - but they carry no provenance and
    are therefore never trusted by the ranking code.
    """

    rows: list[dict[str, Any]] = field(default_factory=list)

    # -- construction ----------------------------------------------------

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> DesignsTable:
        table = cls()
        for row in rows:
            table.add_row(row)
        return table

    @classmethod
    def from_csv(cls, path: str | Path) -> DesignsTable:
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return cls.from_rows(reader)

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = self.column_names()
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({n: _serialise(row.get(n)) for n in names})
        return path

    # -- rows and columns ------------------------------------------------

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def add_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Append a row, coercing known columns to their declared type."""
        clean: dict[str, Any] = {}
        for name, value in row.items():
            spec = COLUMN_INDEX.get(name)
            clean[name] = _coerce(value, spec.dtype) if spec else value
        self.rows.append(clean)
        return clean

    def column_names(self) -> list[str]:
        """Schema order first, then extra columns in first-seen order."""
        present = {name for row in self.rows for name in row}
        ordered = [c.name for c in COLUMNS if c.name in present]
        extras: list[str] = []
        for row in self.rows:
            for name in row:
                if name not in COLUMN_INDEX and name not in extras:
                    extras.append(name)
        return ordered + extras

    def get(self, name: str) -> list[Any]:
        """All values of one column, None where absent."""
        return [row.get(name) for row in self.rows]

    def set(self, name: str, values: Sequence[Any]) -> None:
        """Overwrite a whole column; the length must match."""
        if len(values) != len(self.rows):
            raise ValueError(f"expected {len(self.rows)} values, got {len(values)}")
        spec = COLUMN_INDEX.get(name)
        for row, value in zip(self.rows, values):
            row[name] = _coerce(value, spec.dtype) if spec else value

    def select(self, names: Sequence[str]) -> DesignsTable:
        """A new table with only the named columns."""
        return DesignsTable.from_rows({n: row.get(n) for n in names} for row in self.rows)

    def filter(self, predicate: Callable[[Mapping[str, Any]], bool]) -> DesignsTable:
        """Rows for which predicate is true."""
        return DesignsTable(rows=[dict(r) for r in self.rows if predicate(r)])

    def sort(self, key: str, descending: bool = True) -> DesignsTable:
        """Sort in place by one column, keeping None values last."""
        def sort_key(row: Mapping[str, Any]) -> tuple[int, float, str]:
            value = row.get(key)
            if value is None:
                return (1, 0.0, "")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return (0, float(value), "")
            return (0, 0.0, str(value))

        self.rows.sort(key=sort_key, reverse=descending)
        # reverse=True would put the None sentinel first; move them to the end.
        self.rows.sort(key=lambda r: r.get(key) is None)
        return self

    def require(self, names: Sequence[str]) -> None:
        """Raise unless every named column exists and has a non-null value."""
        missing = [n for n in names if n not in self.column_names()]
        if missing:
            raise KeyError(f"table is missing column(s): {missing}")
        empty = [n for n in names if all(row.get(n) is None for row in self.rows)]
        if empty and self.rows:
            raise ValueError(f"column(s) present but entirely empty: {empty}")

    # -- merging ---------------------------------------------------------

    def merge(
        self,
        other: DesignsTable,
        on: Sequence[str],
        suffixes: tuple[str, str] = ("", "_refold"),
    ) -> DesignsTable:
        """Left-join another table on the given key columns.

        Colliding non-key columns are suffixed, so a rescoring table can be
        merged in without silently overwriting the generator's own numbers.
        """
        keys = list(on)
        index: dict[tuple, dict[str, Any]] = {}
        for row in other.rows:
            index[tuple(row.get(k) for k in keys)] = row
        # Every non-key column of the right table exists in the result, so a
        # caller can read row["ipsae_min"] without a KeyError on an unmatched row.
        right_columns = [n for n in other.column_names() if n not in keys]
        merged: list[dict[str, Any]] = []
        for row in self.rows:
            new = dict(row)
            match = index.get(tuple(row.get(k) for k in keys))
            for name in right_columns:
                out_name = name + suffixes[1] if name in new else name
                new[out_name] = match.get(name) if match is not None else None
            merged.append(new)
        return DesignsTable(rows=merged)


def aggregate_seeds(
    table: DesignsTable,
    group_by: Sequence[str],
    aggregations: Mapping[str, str],
    prefix: str = "",
) -> DesignsTable:
    """Collapse per-seed rows into one row per design.

    ``aggregations`` maps a column to "min", "max", "mean" or "last". The
    "worst" statistic is spelled explicitly as min or max depending on the
    metric direction - this framework never guesses which end is bad.
    """
    allowed = {"min", "max", "mean", "last"}
    bad = {k: v for k, v in aggregations.items() if v not in allowed}
    if bad:
        raise ValueError(f"unsupported aggregation(s): {bad}; expected {sorted(allowed)}")
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in table.rows:
        key = tuple(row.get(k) for k in group_by)
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key, rows in groups.items():
        new: dict[str, Any] = dict(zip(group_by, key))
        for name, how in aggregations.items():
            values = [r.get(name) for r in rows if r.get(name) is not None]
            numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if how == "last":
                result: Any = values[-1] if values else None
            elif not numbers:
                result = None
            elif how == "min":
                result = min(numbers)
            elif how == "max":
                result = max(numbers)
            else:
                result = sum(numbers) / len(numbers)
            new[prefix + name] = result
        out.append(new)
    return DesignsTable.from_rows(out)


def check_weight_directions(weights: Mapping[str, float]) -> list[str]:
    """Warn about weights that point the wrong way for a known column.

    A positive weight on a metric where lower is better (or the reverse) is
    almost always a bug, and it is invisible in a results table. Unknown
    columns are skipped: an engine may legitimately define its own metric.
    """
    warnings: list[str] = []
    for name, weight in weights.items():
        spec = COLUMN_INDEX.get(name)
        if spec is None or spec.higher_is_better is None or weight == 0:
            continue
        if spec.higher_is_better and weight < 0:
            warnings.append(
                f"{name}: weight {weight} is negative but higher {name} is better"
            )
        if not spec.higher_is_better and weight > 0:
            warnings.append(
                f"{name}: weight {weight} is positive but lower {name} is better"
            )
    return warnings
