#!/usr/bin/env python
"""Write the synthetic complex used for cross-validation.

Deterministic: the same command always produces the same file, so a value
captured from one implementation can be compared against another later.

    python scripts/crossvalidate/make_fixture.py --out tests/fixtures/crosscheck_complex.pdb
"""

from __future__ import annotations

import argparse
from pathlib import Path

TARGET_SEQUENCE = "AFTVTVPKDLYV"
BINDER_SEQUENCE = "SLEEFKEE"
TARGET_FIRST_RESIDUE = 18
BINDER_OFFSET = 4.0

_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _chain(lines, serial, sequence, chain, first_residue, y0):
    for index, letter in enumerate(sequence):
        x0 = 3.8 * index
        res_id = first_residue + index
        for name, element, dx, dy, dz in (
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.5, 0.0, 0.0),
            ("C", "C", 2.5, 1.0, 0.0),
            ("O", "O", 2.5, 2.2, 0.0),
            ("CB", "C", 1.5, -1.5, 0.5),
        ):
            lines.append(
                _atom(serial, name, _THREE[letter], chain, res_id, x0 + dx, y0 + dy, dz, element)
            )
            serial += 1
    return serial


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    lines: list[str] = []
    serial = _chain(lines, 1, TARGET_SEQUENCE, "A", TARGET_FIRST_RESIDUE, 0.0)
    _chain(lines, serial, BINDER_SEQUENCE, "B", 1, BINDER_OFFSET)
    lines.append("END")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
