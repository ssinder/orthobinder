#!/usr/bin/env python
"""Capture interface metrics from an independent implementation.

Runs where the other implementation lives - a reference checkout on a server,
say - and writes its numbers for one structure, so the repository can assert
against them later without needing that implementation at test time.

    python scripts/crossvalidate/capture_reference.py \
        --reference-root /path/to/reference/code \
        --pdb tests/fixtures/crosscheck_complex.pdb \
        --out tests/fixtures/reference_metrics.json

The captured file records the inputs as well as the numbers, so a mismatch can
be traced to the structure, the chain split or the hotspot list.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRIC_FIELDS = (
    "interface_area",
    "interface_area_frac",
    "n_contact_pairs",
    "n_interface_residues",
    "frac_binder_buried",
    "n_hbonds",
    "n_clashes",
    "hotspot_fraction",
    "n_hotspots_hit",
    "n_hotspots_total",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--pdb", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target-chains", default="A")
    parser.add_argument("--binder-chains", default="B")
    parser.add_argument("--hotspot", action="append", default=[], help="e.g. A:20")
    args = parser.parse_args()

    sys.path.insert(0, str(args.reference_root))
    from common import read_complex, score_interface  # type: ignore

    target = [c.strip() for c in args.target_chains.split(",") if c.strip()]
    binder = [c.strip() for c in args.binder_chains.split(",") if c.strip()]
    hotspots = []
    for item in args.hotspot:
        chain, _, resnum = item.partition(":")
        hotspots.append({"chain": chain, "resnum": int(resnum)})

    complex_ = read_complex(
        str(args.pdb), target_chains=target, binder_chains=binder
    )
    metrics = score_interface(complex_, hotspots=hotspots or None)
    payload = {
        "pdb": args.pdb.name,
        "target_chains": target,
        "binder_chains": binder,
        "hotspots": hotspots,
        "metrics": {name: getattr(metrics, name) for name in METRIC_FIELDS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
