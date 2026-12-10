"""Compare two result tables metric by metric.

The point is to keep an independent implementation honest over time: run both
on the same designs, hand the two tables to this module, and get a list of
every metric that disagrees - with the designs it disagrees on.

Values that cannot be compared (missing on one side, or not numeric) are
counted, not silently dropped and not treated as failures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orthobinder.core.table import DesignsTable


@dataclass(frozen=True)
class MetricDifference:
    """One metric of one design, in both tables."""

    design: str
    model: Any
    metric: str
    ours: float | None
    reference: float | None
    difference: float | None
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "design": self.design,
            "model": self.model,
            "metric": self.metric,
            "ours": self.ours,
            "reference": self.reference,
            "difference": self.difference,
            "ok": self.ok,
        }


@dataclass
class CrosscheckReport:
    """Everything the comparison found."""

    metrics: tuple[str, ...] = ()
    rows_compared: int = 0
    not_comparable: int = 0
    differences: list[MetricDifference] = field(default_factory=list)
    only_in_ours: list[str] = field(default_factory=list)
    only_in_reference: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[MetricDifference]:
        return [item for item in self.differences if not item.ok]

    @property
    def ok(self) -> bool:
        """True when every comparable metric agrees."""
        return not self.failures

    def as_dict(self) -> dict[str, Any]:
        return {
            "metrics": list(self.metrics),
            "rows_compared": self.rows_compared,
            "not_comparable": self.not_comparable,
            "n_differences": len(self.differences),
            "n_failures": len(self.failures),
            "only_in_ours": self.only_in_ours,
            "only_in_reference": self.only_in_reference,
            "failures": [item.as_dict() for item in self.failures],
        }

    def render(self) -> str:
        lines = [
            f"compared {self.rows_compared} design(s) on {len(self.metrics)} metric(s)",
            f"{self.not_comparable} value(s) could not be compared",
        ]
        if self.only_in_ours:
            lines.append(f"only in ours: {self.only_in_ours}")
        if self.only_in_reference:
            lines.append(f"only in reference: {self.only_in_reference}")
        for item in self.failures:
            lines.append(
                f"  FAIL {item.design} model {item.model} {item.metric}: "
                f"ours {item.ours} vs reference {item.reference} "
                f"(difference {item.difference})"
            )
        lines.append("all comparable metrics agree" if self.ok else f"{len(self.failures)} disagreement(s)")
        return "\n".join(lines)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def compare_tables(
    ours: DesignsTable,
    reference: DesignsTable,
    *,
    columns: Sequence[str] | None = None,
    key: Sequence[str] = ("Design", "Model"),
    tolerance: float = 1e-6,
    relative: bool = False,
) -> CrosscheckReport:
    """Compare the metrics of two tables that describe the same designs."""
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    keys = list(key)

    def index(table: DesignsTable) -> dict[tuple, Mapping[str, Any]]:
        return {tuple(row.get(k) for k in keys): row for row in table.rows}

    ours_index = index(ours)
    reference_index = index(reference)
    shared = sorted(set(ours_index) & set(reference_index), key=lambda k: tuple(str(p) for p in k))

    if columns is None:
        present = set(ours.column_names()) & set(reference.column_names())
        metrics = tuple(
            name
            for name in ours.column_names()
            if name in present and name not in keys
            and any(_numeric(row.get(name)) is not None for row in ours.rows)
        )
    else:
        metrics = tuple(columns)

    report = CrosscheckReport(
        metrics=metrics,
        rows_compared=len(shared),
        only_in_ours=sorted(str(k) for k in set(ours_index) - set(reference_index)),
        only_in_reference=sorted(str(k) for k in set(reference_index) - set(ours_index)),
    )
    for identity in shared:
        row_ours = ours_index[identity]
        row_reference = reference_index[identity]
        for metric in metrics:
            left = _numeric(row_ours.get(metric))
            right = _numeric(row_reference.get(metric))
            if left is None or right is None:
                report.not_comparable += 1
                continue
            difference = left - right
            limit = tolerance * max(abs(right), 1e-12) if relative else tolerance
            report.differences.append(
                MetricDifference(
                    design=str(row_ours.get(keys[0])),
                    model=row_ours.get(keys[1]) if len(keys) > 1 else None,
                    metric=metric,
                    ours=left,
                    reference=right,
                    difference=round(difference, 10),
                    ok=abs(difference) <= limit,
                )
            )
    return report
