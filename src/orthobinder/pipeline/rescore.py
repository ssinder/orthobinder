"""Stage 3b: rescore designs with a model that did not design them.

This is the stage the whole package exists for. Planning writes the jobs;
collection reads the predictions back, computes ipSAE from the PAE matrix and
merges the result into the designs table as rescorer columns.

Two decisions are worth stating plainly:

* One model per design. A design may have several generator models, but a
  rescoring request names one sequence per design, so the best model per design
  is selected first and the choice is recorded in the job name.
* Worst seed wins. Rescoring is stochastic and a real evaluation runs one
  seed, so the merged table carries a worst-case column next to the mean. The
  direction of worst comes from the column schema, not from a guess.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from orthobinder.core.ipsae import ipsae_chain_pair, ipsae_max_for_chain
from orthobinder.core.table import COLUMN_INDEX, DesignsTable
from orthobinder.engines.base import Job
from orthobinder.pipeline.jobs import load_jobs
from orthobinder.pipeline.prep import load_target_facts
from orthobinder.run import Run

_KEY = re.compile(r"^(?P<design>.+)_model(?P<model>\d+)$")


@dataclass
class RescoreResult:
    """What rescoring collection produced."""

    table: DesignsTable
    n_scored: int = 0
    n_merged: int = 0
    warnings: list[str] = field(default_factory=list)


def design_key(design: str, model: Any) -> str:
    """Name one (design, model) pair so that it survives a round trip."""
    return f"{design}_model{int(model)}"


def split_design_key(key: str) -> tuple[str, int]:
    """Recover (design, model) from a key made by design_key."""
    match = _KEY.match(key)
    if match:
        return match.group("design"), int(match.group("model"))
    return key, 1


def resolve_design_key(name: str, keys: Mapping[tuple[str, int], str]) -> tuple[str, int]:
    """Recover (design, model) from a name an adapter echoed back.

    Adapters append their own suffix to the name they were given - a seed, a
    model index, a shard - so a regular expression alone is not enough: the
    name "d1_model1" plus the adapter suffix "_model1" comes back as
    "d1_model1_model1", and a greedy pattern would read the design as
    "d1_model1". Matching against the keys we actually handed out is
    unambiguous, so the longest known key that prefixes the name wins. Falls
    back to split_design_key for a name we never issued.
    """
    for key, issued in keys.items():
        if issued == name:
            return key
    best: tuple[str, tuple[str, int]] | None = None
    for key, issued in keys.items():
        if name.startswith(issued) and (best is None or len(issued) > len(best[0])):
            best = (issued, key)
    if best is not None:
        return best[1]
    return split_design_key(name)


def select_rows_for_rescoring(
    table: DesignsTable,
    per_design: str = "i_pTM",
) -> list[dict[str, Any]]:
    """One row per design: the best model by per_design, else the first row."""
    best: dict[str, dict[str, Any]] = {}
    for row in table.rows:
        design = str(row.get("Design"))
        current = best.get(design)
        if current is None:
            best[design] = row
            continue
        value = row.get(per_design)
        current_value = current.get(per_design)
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        if numeric and (
            not isinstance(current_value, (int, float)) or value > current_value
        ):
            best[design] = row
    return list(best.values())


def plan_rescore(
    run: Run,
    model: str,
    *,
    table: DesignsTable | None = None,
    top: int | None = None,
    gpus: Sequence[str] = (),
    seeds: Sequence[int] | None = None,
) -> list[Job]:
    """Plan rescoring jobs for the designs of a run. Nothing is executed."""
    from orthobinder.engines import registry
    from orthobinder.pipeline.design import request_types

    canonical = registry.ALIASES.get(model, model)
    if table is None:
        if not run.designs_table.exists():
            raise FileNotFoundError(
                f"{run.designs_table} not found; run collect first"
            )
        table = DesignsTable.from_csv(run.designs_table)
    rows = select_rows_for_rescoring(table)
    if top:
        rows = rows[:top]
    design_sequences = {
        design_key(str(row.get("Design")), row.get("Model") or 1): str(row.get("Sequence") or "")
        for row in rows
        if row.get("Sequence")
    }
    if not design_sequences:
        raise ValueError("no design has a sequence to rescore")

    facts = load_target_facts(run)
    sequences = facts.get("sequences", {})
    target_sequences = {
        chain: sequences[chain] for chain in run.config.target_chains if chain in sequences
    }
    if not target_sequences:
        raise ValueError("no target sequence found; run prep first")

    request_cls = request_types()[canonical]
    adapter = registry.get_engine(model)
    request = request_cls(
        workdir=run.engine_dir(canonical, kind="rescore"),
        target_pdb=run.target_dir / "target.pdb",
        target_name=run.config.name,
        target_chains=tuple(run.config.target_chains),
        binder_lengths=tuple(run.config.binder_lengths),
        gpus=tuple(str(g) for g in gpus),
        target_sequences=target_sequences,
        design_sequences=design_sequences,
        seeds=tuple(int(s) for s in (seeds if seeds is not None else run.config.seeds)),
    )
    return adapter.plan(request)


def score_pae(
    pae: np.ndarray,
    chains: Sequence[str],
    binder_chain: str,
    cutoff: float = 10.0,
) -> dict[str, float | None]:
    """ipSAE numbers for one predicted complex.

    ipsae_bt is the binder as source chain, ipsae_tb the target as source, and
    ipsae_min the worse of the two - the number to rank by, because a design
    that only looks good in one direction is not a design that binds.
    ipsae_best is the best per-chain-pair value, which is what matters for a
    multi-chain target.
    """
    chain_arr = np.asarray(list(chains))
    partners = sorted({str(c) for c in chain_arr if str(c) != binder_chain})
    forward: list[float] = []
    reverse: list[float] = []
    for partner in partners:
        bt = ipsae_chain_pair(pae, chain_arr, binder_chain, partner, cutoff=cutoff)
        tb = ipsae_chain_pair(pae, chain_arr, partner, binder_chain, cutoff=cutoff)
        if bt is not None:
            forward.append(bt.ipsae_d0res)
        if tb is not None:
            reverse.append(tb.ipsae_d0res)
    best = ipsae_max_for_chain(pae, chain_arr, binder_chain, cutoff=cutoff)
    bt_value = max(forward) if forward else None
    tb_value = max(reverse) if reverse else None
    candidates = [v for v in (bt_value, tb_value) if v is not None]
    return {
        "ipsae_bt": bt_value,
        "ipsae_tb": tb_value,
        "ipsae_min": min(candidates) if candidates else None,
        "ipsae_best": best.ipsae_max if best is not None else None,
    }


def _load_pae(path: Path) -> tuple[np.ndarray | None, list[int] | None]:
    """The PAE matrix and, when the engine saved them, the residue token picks.

    Some predictors index PAE by token rather than by residue. The picks are
    what turns such a matrix into a residue-level one; without them the score
    would have to be skipped rather than computed on the wrong index space.
    """
    try:
        with np.load(path) as data:
            matrix = np.asarray(data["pae"], dtype=float)
            picks = data["residue_token_picks"] if "residue_token_picks" in data.files else None
    except (OSError, KeyError, ValueError):
        return None, None
    if matrix.ndim == 3:
        matrix = matrix[0]
    token_picks = [int(p) for p in np.asarray(picks).ravel()] if picks is not None else None
    return matrix, token_picks


def _worst(values: Iterable[float], higher_is_better: bool | None) -> float | None:
    numbers = list(values)
    if not numbers:
        return None
    if higher_is_better is False:
        return max(numbers)
    return min(numbers)


def rescore_column(name: str, model: str, kind: str) -> str:
    """Column name for one aggregated metric of one rescoring model.

    Two rescoring models must never write the same column: the second merge
    would otherwise either overwrite or suffix the first, and the ranking would
    silently prefer whichever model happened to run last. ESMFold2 therefore
    gets its own ``ef2_`` namespace, following the reference naming, while
    Boltz-2 keeps the plain names.
    """
    if model == "esmfold2":
        if name == "ipsae_min" and kind == "mean":
            return "ef2_ipsae_mean"
        return f"ef2_{name}" if kind == "worst" else f"ef2_{name}_mean"
    return f"{name}_{kind}"


def aggregate_rescoring(
    rows: Sequence[Mapping[str, Any]],
    metric_columns: Sequence[str],
    model: str = "",
) -> list[dict[str, Any]]:
    """Collapse per-seed rows into one row per (Design, Model).

    For every metric the result carries a worst and a mean column, named by
    :func:`rescore_column` so that two rescoring models never collide; which end
    is worst comes from the column schema.
    """
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["Design"]), int(row["Model"])), []).append(row)
    out: list[dict[str, Any]] = []
    for (design, model_index), group in groups.items():
        new: dict[str, Any] = {"Design": design, "Model": model_index}
        for name in metric_columns:
            values = [
                float(r[name])
                for r in group
                if isinstance(r.get(name), (int, float)) and not isinstance(r.get(name), bool)
            ]
            spec = COLUMN_INDEX.get(name)
            direction = spec.higher_is_better if spec else None
            new[rescore_column(name, model, "worst")] = _worst(values, direction)
            new[rescore_column(name, model, "mean")] = (
                (sum(values) / len(values)) if values else None
            )
        out.append(new)
    return out


def _find_pae(root: Path, design_id: str) -> Path | None:
    patterns = (
        f"pae_{design_id}.npz",
        f"pae_{design_id}_model_0.npz",
        f"pae_{design_id}*.npz",
    )
    for pattern in patterns:
        for candidate in sorted(root.rglob(pattern)):
            return candidate
    return None


def _chain_assignment(
    target_sequences: Mapping[str, str],
    binder_sequence: str | None,
    binder_chain: str | None,
) -> tuple[list[str] | None, str | None]:
    """Residue-to-chain assignment in the order the model was given sequences."""
    if not target_sequences:
        return None, None
    if binder_chain is None:
        used = set(target_sequences)
        for letter in "ZYXWVUTSRQPONMLKJIHGFEDCBA":
            if letter not in used:
                binder_chain = letter
                break
    if binder_chain is None:
        return None, None
    chains: list[str] = []
    for chain, sequence in target_sequences.items():
        chains.extend([chain] * len(sequence))
    if binder_sequence:
        chains.extend([binder_chain] * len(binder_sequence))
    return chains, binder_chain


def collect_rescore(
    run: Run,
    model: str,
    *,
    table: DesignsTable | None = None,
) -> RescoreResult:
    """Parse rescoring output, compute ipSAE and merge it into the table."""
    from orthobinder.engines import registry
    from orthobinder.engines.esmfold2 import resolve_residue_pae

    canonical = registry.ALIASES.get(model, model)
    directory = run.engine_dir(canonical, kind="rescore")
    # Load the table first: every early return must hand back the real table,
    # never an empty one, or a caller that writes the result would erase the run.
    if table is None:
        if not run.designs_table.exists():
            raise FileNotFoundError(f"{run.designs_table} not found")
        table = DesignsTable.from_csv(run.designs_table)
    result = RescoreResult(table=table)
    try:
        jobs = load_jobs(directory)
    except FileNotFoundError as exc:
        result.warnings.append(f"{model}: {exc}")
        return result
    adapter = registry.get_engine(model)
    facts = load_target_facts(run)
    sequences = facts.get("sequences", {})
    target_sequences = {
        chain: sequences[chain] for chain in run.config.target_chains if chain in sequences
    }

    # The binder sequence is needed to assign PAE rows to chains, and most
    # rescoring adapters do not report it (Boltz parses a confidence JSON, not a
    # sequence). The designs table is the authority for it.
    sequences_by_key = {
        (str(row.get("Design")), int(row.get("Model") or 1)): str(row.get("Sequence") or "")
        for row in table.rows
    }
    issued_keys = {key: design_key(key[0], key[1]) for key in sequences_by_key}

    per_seed: list[dict[str, Any]] = []
    for job in jobs:
        try:
            records = adapter.parse(job)
        except Exception as exc:
            result.warnings.append(f"{model}: parsing {job.name or job.shard} failed ({exc})")
            continue
        for record in records:
            design, model_index = resolve_design_key(record.design_id, issued_keys)
            if (design, model_index) not in sequences_by_key:
                # Output left over from an earlier plan. Re-parsing it would
                # merge a design the table no longer contains, and its PAE may
                # not even match the current target.
                result.warnings.append(
                    f"{model}: ignoring stale output for {record.design_id} "
                    "(not in the designs table)"
                )
                continue
            row: dict[str, Any] = {
                "Design": design,
                "Model": model_index,
            }
            for name, value in record.self_metrics.items():
                if name != "pae_shape":
                    row[name] = value
            pae_path = _find_pae(Path(job.workdir), record.design_id)
            if pae_path is None:
                result.warnings.append(f"{record.design_id}: no PAE matrix found")
            else:
                pae, token_picks = _load_pae(pae_path)
                binder_chains = record.binder_chains or job.binder_chains
                binder = binder_chains[0] if binder_chains else None
                binder_sequence = record.sequence or sequences_by_key.get((design, model_index))
                chains, binder = _chain_assignment(target_sequences, binder_sequence, binder)
                if pae is not None and chains is not None and binder is not None:
                    n_residues = len(chains)
                    matrix, resolved = resolve_residue_pae(
                        pae, n_residues=n_residues, token_picks=token_picks
                    )
                    if not resolved and matrix.shape[0] != n_residues:
                        result.warnings.append(
                            f"{record.design_id}: PAE is indexed by token, not by "
                            f"residue ({matrix.shape[0]} rows for {n_residues} residues); "
                            "ipSAE skipped"
                        )
                    else:
                        row.update(score_pae(matrix, chains, binder))
            per_seed.append(row)
            result.n_scored += 1

    if not per_seed:
        result.warnings.append(f"{model}: no rescoring results found")
        return result
    metrics = sorted({k for row in per_seed for k in row} - {"Design", "Model"})
    aggregated = aggregate_rescoring(per_seed, metrics, model=canonical)
    side = DesignsTable.from_rows(aggregated)
    result.table = table.merge(side, on=["Design", "Model"], suffixes=("", "_rescore"))
    result.n_merged = len(aggregated)
    return result
