"""Stage 4: rank what survived.

The ranking policy is the part of a binder campaign that is easiest to get
quietly wrong, so this module is deliberately opinionated:

* **Independent evidence is required.** By default a design that has not been
  rescored by a model other than its generator is not ranked at all. A table
  where every number comes from the engine that made the design is not a
  ranking, it is a preference ordering. `allow_self_reported=True` exists for
  early exploration and says so in the output.
* **Weights are checked against metric direction.** A positive weight on a
  metric where lower is better is a bug that is invisible in a results table.
* **Missing values are neutral, not zero.** A column that is absent for half
  the designs would otherwise silently punish them; the median is used instead.
* **The pH term is opt-in and has two modes**, because "pH matters" means
  opposite things in different campaigns (see :class:`RankingPolicy`).

The default weights are a starting point taken from a real campaign, not a
law. They are grouped by provenance so that it is obvious how much of the
score is the generator's own opinion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orthobinder.core.table import (
    DesignsTable,
    Provenance,
    check_weight_directions,
    columns_by,
)

#: Weights for the composite score, grouped by provenance. Independent
#: rescoring dominates; the generator's self-assessment is a tie-breaker.
DEFAULT_WEIGHTS: dict[str, float] = {
    # independent rescoring
    "ef2_ipsae_min": 3.0,
    "ef2_ipsae_mean": 1.0,
    "ipsae_min_worst": 3.0,
    "ipsae_min_mean": 1.0,
    "ipsae_bt": 0.5,
    "ipsae_tb": 0.5,
    "boltz_iptm": 0.5,
    "boltz_iptm_worst": 0.5,
    "refold_interface_pae": -0.5,
    # model-independent geometry
    "interface_area_frac": 1.0,
    "hotspot_fraction": 0.8,
    "n_interface_residues": 0.01,
    "n_hbonds": 0.02,
    "n_clashes": -1.0,
    "interface_conserved_fraction": 0.6,
    # generator self-assessment: weak evidence on purpose
    "i_pTM": 0.3,
    "i_pLDDT": 0.3,
    "pLDDT": 0.2,
    "Binder_Energy_Score": -0.4,
    "ShapeComplementarity": 0.4,
    "Surface_Hydrophobicity": -0.3,
    "Relaxed_Clashes": -0.5,
    "MPNN_score": -0.3,
}

#: Columns to sort by, in order of preference. The first one present and
#: non-empty becomes the primary key; the composite score breaks ties.
DEFAULT_PRIMARY_KEYS: tuple[str, ...] = (
    "ef2_ipsae_min",
    "ef2_ipsae_mean",
    "ipsae_best",
    "ipsae_best_mean",
    "ipsae_min_worst",
)


@dataclass
class RankingPolicy:
    """How to turn a designs table into a ranked shortlist."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    primary_keys: tuple[str, ...] = DEFAULT_PRIMARY_KEYS
    require_independent: bool = True
    allow_self_reported: bool = False
    min_ipsae: float | None = None
    identity: float = 0.9
    fold_rmsd: float | None = None
    ph_mode: str | None = None
    ph_target: float | None = None
    ph_weight: float = 0.4
    top: int = 20

    def validate(self) -> list[str]:
        """Return human-readable problems with this policy."""
        problems = check_weight_directions(self.weights)
        if self.ph_mode is not None and self.ph_mode not in {"target", "minimise"}:
            problems.append(f"ph_mode must be target, minimise or None, got {self.ph_mode!r}")
        if self.ph_mode == "target" and self.ph_target is None:
            problems.append("ph_mode=target needs ph_target")
        if not 0.0 < self.identity <= 1.0:
            problems.append(f"identity must be in (0, 1], got {self.identity}")
        if self.fold_rmsd is not None and self.fold_rmsd <= 0:
            problems.append(f"fold_rmsd must be positive, got {self.fold_rmsd}")
        if self.top <= 0:
            problems.append(f"top must be positive, got {self.top}")
        if self.require_independent and self.allow_self_reported:
            problems.append("require_independent and allow_self_reported contradict each other")
        return problems

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> RankingPolicy:
        """Build a policy from run.yaml, ignoring unknown keys with a warning."""
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        payload = {k: v for k, v in data.items() if k in known}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown ranking key(s) in run.yaml: {unknown}; "
                f"expected a subset of {sorted(known)}"
            )
        if "primary_keys" in payload:
            payload["primary_keys"] = tuple(payload["primary_keys"])
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "primary_keys": list(self.primary_keys),
            "require_independent": self.require_independent,
            "allow_self_reported": self.allow_self_reported,
            "min_ipsae": self.min_ipsae,
            "identity": self.identity,
            "fold_rmsd": self.fold_rmsd,
            "ph_mode": self.ph_mode,
            "ph_target": self.ph_target,
            "ph_weight": self.ph_weight,
            "top": self.top,
        }


def normalise(values: Sequence[Any]) -> list[float]:
    """Min-max scale a column into [0, 1] with a median fill for missing values.

    Three deliberate choices: an all-missing column contributes 0 (nothing was
    measured, so nothing is rewarded); a constant column contributes 1 for
    everyone (a metric that does not discriminate must not decide the ranking);
    and missing values take the median rather than 0, so a design is not
    punished for a metric that was never computed for it.
    """
    numbers: list[float | None] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            numbers.append(None)
        else:
            number = float(value)
            numbers.append(None if math.isnan(number) else number)
    present = [n for n in numbers if n is not None]
    if not present:
        return [0.0] * len(numbers)
    ordered = sorted(present)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    filled = [median if n is None else n for n in numbers]
    lo, hi = min(filled), max(filled)
    if hi == lo:
        return [1.0] * len(filled)
    return [(n - lo) / (hi - lo) for n in filled]


def composite_score(
    table: DesignsTable,
    weights: Mapping[str, float],
    ph_mode: str | None = None,
    ph_target: float | None = None,
    ph_weight: float = 0.4,
) -> list[float]:
    """Weighted sum of normalised columns, plus an optional pH term.

    Only columns that are both weighted and present contribute, so a table
    without a given rescoring model still ranks - on what evidence it has.
    """
    present = set(table.column_names())
    scores = [0.0] * len(table)
    for name, weight in weights.items():
        if name not in present or weight == 0:
            continue
        scaled = normalise(table.get(name))
        for index, value in enumerate(scaled):
            scores[index] += weight * value

    if ph_mode is not None and "d_net_charge" in present:
        for index, row in enumerate(table.rows):
            delta = row.get("d_net_charge")
            if delta is None:
                continue
            if ph_mode == "minimise":
                # A pH-independent binder: any charge shift is a liability.
                scores[index] -= ph_weight * abs(float(delta))
            elif ph_mode == "target" and ph_target is not None:
                # A pH-switch binder: deviation in either direction is bad,
                # including too little sensitivity.
                scores[index] -= ph_weight * abs(abs(float(delta)) - float(ph_target))
    return scores


def has_independent_evidence(table: DesignsTable) -> bool:
    """True when at least one rescorer column carries a value.

    Column presence is not enough: a table can carry an empty rescoring column
    and still be nothing but the generator grading itself. The ranking stage
    and the status report both use this, so they can never disagree.
    """
    present = set(table.column_names())
    for name in columns_by(Provenance.RESCORER):
        if name in present and any(row.get(name) is not None for row in table.rows):
            return True
    return False


def _apply_gates(table: DesignsTable, policy: RankingPolicy) -> DesignsTable:
    if policy.require_independent and not policy.allow_self_reported:
        if not has_independent_evidence(table):
            raise ValueError(
                "refusing to rank: no independent rescoring column has any value. "
                "Every number in this table comes from the engine that made the "
                "design. Run a rescorer first, or pass allow_self_reported=True "
                "if you really want a self-assessment ranking."
            )
    if policy.min_ipsae is not None:
        present = [k for k in policy.primary_keys if k in table.column_names()]
        if not present:
            raise ValueError(
                f"min_ipsae needs one of {list(policy.primary_keys)} in the table"
            )
        key = present[0]
        table = table.filter(lambda row: (row.get(key) or -1.0) >= policy.min_ipsae)
    return table


def _sort_key(row: Mapping[str, Any], primary: str | None) -> tuple:
    """Sort descending by the primary key, then by composite score; None last."""
    def part(name: str | None) -> tuple[int, float]:
        if name is None:
            return (1, 0.0)
        value = row.get(name)
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return (1, 0.0)
        return (0, -float(value))

    return part(primary) + part("composite_score")


def rank(
    table: DesignsTable,
    policy: RankingPolicy | None = None,
    base_dir: str | Path | None = None,
) -> DesignsTable:
    """Apply gates, score, deduplicate and rank. Returns a new table.

    ``base_dir`` resolves relative ``pdb_path`` values, which is what fold-level
    deduplication needs in order to read structures.
    """
    policy = policy or RankingPolicy()
    problems = policy.validate()
    if problems:
        raise ValueError("invalid ranking policy: " + "; ".join(problems))
    if len(table) == 0:
        raise ValueError("cannot rank an empty table")

    working = _apply_gates(table, policy)
    if len(working) == 0:
        raise ValueError("no design passed the gates")

    scores = composite_score(
        working, policy.weights, policy.ph_mode, policy.ph_target, policy.ph_weight
    )
    working.set("composite_score", scores)

    primary: str | None = None
    present = set(working.column_names())
    for candidate in policy.primary_keys:
        if candidate in present and any(row.get(candidate) is not None for row in working.rows):
            primary = candidate
            break
    working.rows.sort(key=lambda row: _sort_key(row, primary))

    keep = _deduplicate(working, policy, base_dir)
    ranked = DesignsTable(rows=[working.rows[i] for i in keep])
    ranked.set("Rank", list(range(1, len(ranked) + 1)))
    if policy.top and len(ranked) > policy.top:
        ranked = DesignsTable(rows=ranked.rows[: policy.top])
    return ranked


def _deduplicate(
    table: DesignsTable,
    policy: RankingPolicy,
    base_dir: str | Path | None = None,
) -> list[int]:
    """Indices to keep after sequence and optional fold deduplication.

    Both deduplication passes are optional and imported lazily, so ranking a
    table without sequences - a pure rescoring table, say - needs nothing beyond
    the table itself.
    """
    keep = list(range(len(table)))
    if "Sequence" in table.column_names() and policy.identity < 1.0:
        from orthobinder.core.fold import dedupe_sequences

        sequences = [str(row.get("Sequence") or "") for row in table.rows]
        kept = set(dedupe_sequences(sequences, identity=policy.identity))
        keep = [i for i in keep if i in kept]

    if policy.fold_rmsd is not None and "pdb_path" in table.column_names():
        from orthobinder.core import structure as st
        from orthobinder.core.fold import FoldDesign, fold_clusters

        designs: dict[int, Any] = {}
        undecidable: list[int] = []
        for index in keep:
            row = table.rows[index]
            raw = row.get("pdb_path")
            try:
                if not raw:
                    raise ValueError("no structure path")
                path = Path(raw)
                if not path.is_absolute() and base_dir is not None:
                    path = Path(base_dir) / path
                atoms = st.read_structure(path)
                binder_chains = [
                    c.strip() for c in str(row.get("binder_chains") or "").split(",") if c.strip()
                ]
                binder = (
                    st.split_complex(atoms, binder_chains)[1] if binder_chains else atoms
                )
                designs[index] = FoldDesign(
                    sequence=st.sequence_of(binder),
                    ca=st.ca_coords(binder),
                )
            except Exception:
                # Cannot judge, so keep: under-merging is the safe direction.
                undecidable.append(index)

        if designs:
            order = sorted(designs)
            labels = fold_clusters(
                [designs[i] for i in order], rmsd_threshold=policy.fold_rmsd
            )
            seen: set[int] = set()
            survivors: list[int] = []
            for index, label in zip(order, labels):
                if label not in seen:
                    seen.add(label)
                    survivors.append(index)
            keep = sorted(set(survivors) | set(undecidable))
    return keep
