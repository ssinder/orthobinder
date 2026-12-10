"""Build a one-design smoke run from the output of an existing run.

Read-only on the source run. Useful for exercising the rescoring, scoring and
ranking stages without spending GPU time on a generator first.

    python scripts/prepare_smoke_run.py \
        --source-run /path/to/runs/some_run \
        --out /path/to/runs/smoke1 \
        --name smoke1
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orthobinder.core.table import DesignsTable  # noqa: E402
from orthobinder.pipeline.prep import prepare  # noqa: E402
from orthobinder.run import Run, RunConfig  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default="smoke")
    parser.add_argument("--target-chains", default="A")
    parser.add_argument("--binder-chains", default="B")
    args = parser.parse_args(argv)

    stats = args.source_run / "01_design/bindcraft/mpnn_design_stats.csv"
    relaxed = args.source_run / "01_design/bindcraft/MPNN/Relaxed"
    if not stats.exists():
        print(f"no generator statistics at {stats}", file=sys.stderr)
        return 1

    chosen = None
    for row in csv.DictReader(stats.open()):
        design = row["Design"]
        structure = relaxed / f"{design}_model1.pdb"
        if structure.exists():
            chosen = (design, row["Sequence"], structure)
            break
    if chosen is None:
        print("no design has a relaxed model1 structure", file=sys.stderr)
        return 1
    design, sequence, structure = chosen
    print("chosen design:", design, "length", len(sequence))

    target = args.source_run / "00_prep/clean/target.pdb"
    if not target.exists():
        print(f"no cleaned target at {target}", file=sys.stderr)
        return 1

    config = RunConfig(
        name=args.name,
        target_pdb=str(target),
        target_chains=[c.strip() for c in args.target_chains.split(",") if c.strip()],
        binder_chains=[c.strip() for c in args.binder_chains.split(",") if c.strip()],
        seeds=[1],
    )
    run = Run.open(args.out) if (args.out / "run.yaml").exists() else Run.create(args.out, config)
    result = prepare(run)
    print("prep:", result.chains, result.chain_ranges)
    for warning in result.warnings:
        print("  !", warning)

    table = DesignsTable.from_rows(
        [
            {
                "Design": design,
                "Model": 1,
                "Engine": "bindcraft-v1",
                "Sequence": sequence,
                "pdb_path": str(structure),
                "target_chains": args.target_chains,
                "binder_chains": args.binder_chains,
                "Length": len(sequence),
            }
        ]
    )
    table.to_csv(run.designs_table)
    print("wrote", run.designs_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
