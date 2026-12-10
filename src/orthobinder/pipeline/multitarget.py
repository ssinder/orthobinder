"""Stage 6: multi-target conservation and the pH proxy.

Two columns that only exist when the campaign needs them:

* ``interface_conserved_fraction`` - how much of the target interface a design
  touches is conserved across every variant of the target. Model-free, and
  the reason a campaign against a protein family does not waste its shortlist
  on a single variant.
* ``d_net_charge`` - how far the interface net charge moves between two pH
  values. **A ranking proxy, not an affinity prediction**: structure
  predictors do not model pH, and this package never claims otherwise.

Both are optional. Without variants there is nothing to conserve against, and
without pdb2pqr there is no protonation model, so the stage reports what it
skipped instead of writing zeros - a zero would be a claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from orthobinder.core.table import DesignsTable
from orthobinder.run import Run


@dataclass
class MultitargetResult:
    """What the stage did."""

    table: DesignsTable
    n_conservation: int = 0
    n_ph: int = 0
    n_ph_skipped: int = 0
    warnings: list[str] = field(default_factory=list)


def _chains(value: object) -> list[str]:
    return [c.strip() for c in str(value or "").split(",") if c.strip()]


def multitarget_ph(
    run: Run,
    table: DesignsTable | None = None,
    *,
    ph_a: float = 5.0,
    ph_b: float = 9.0,
    skip_ph: bool = False,
    limit: int | None = None,
    interpreter: str | None = None,
) -> MultitargetResult:
    """Add conservation and pH columns to the designs table."""
    from orthobinder.core.conservation import interface_conservation
    from orthobinder.core.ph import Pdb2PqrError, pdb2pqr_available, ph_sensitivity

    if table is None:
        if not run.designs_table.exists():
            raise FileNotFoundError(
                f"{run.designs_table} not found; run collect first"
            )
        table = DesignsTable.from_csv(run.designs_table)

    result = MultitargetResult(table=table)
    reference = run.target_dir / "target.pdb"
    variants = [run.resolve(v) for v in run.config.variants]
    has_variants = bool(variants) and reference.exists()
    if run.config.variants and not has_variants:
        result.warnings.append(
            "variants are configured but the cleaned target is missing; "
            "run prep first"
        )

    ph_ready = False
    if not skip_ph:
        ph_ready = pdb2pqr_available(interpreter)
        if not ph_ready:
            result.warnings.append(
                "pdb2pqr is not available, so no pH column was written; "
                "install it or pass an interpreter, or use --skip-ph to "
                "silence this"
            )

    rows = table.rows if limit is None else table.rows[:limit]
    for row in rows:
        path = row.get("pdb_path")
        if not path:
            continue
        structure = run.resolve(path)
        target_chains = _chains(row.get("target_chains")) or list(run.config.target_chains)
        binder_chains = _chains(row.get("binder_chains")) or list(run.config.binder_chains)

        if has_variants:
            try:
                conservation = interface_conservation(
                    structure, target_chains, binder_chains, reference, variants
                )
            except Exception as exc:
                result.warnings.append(f"{row.get('Design')}: conservation failed ({exc})")
            else:
                row["n_variants"] = len(variants) + 1
                row["n_conserved_interface"] = conservation.n_conserved
                row["interface_conserved_fraction"] = round(
                    conservation.conserved_fraction, 4
                )
                result.n_conservation += 1

        if ph_ready:
            try:
                sensitivity = ph_sensitivity(
                    structure,
                    ph_a,
                    ph_b,
                    binder_chains=binder_chains,
                    target_chains=target_chains,
                    interpreter=interpreter,
                    workdir=run.root / "work" / "ph",
                )
            except Pdb2PqrError as exc:
                result.warnings.append(f"{row.get('Design')}: pH analysis failed ({exc})")
                result.n_ph_skipped += 1
            except Exception as exc:
                result.warnings.append(f"{row.get('Design')}: pH analysis failed ({exc})")
                result.n_ph_skipped += 1
            else:
                row["d_net_charge"] = sensitivity.delta.d_net_charge
                row["n_charged_changed"] = sensitivity.delta.n_charged_residues_changed
                result.n_ph += 1

    return result
