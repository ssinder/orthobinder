#!/usr/bin/env python
"""Run the whole pipeline on synthetic data - no GPU, no network, no engine.

This is the five-minute tour. It writes a target and two engine output
directories in exactly the layout BindCraft and Boltz-2 produce, then runs the
real pipeline over them: the real parsers, the real scoring, the real ranking.

    python examples/quickstart/demo.py [--run-dir quickstart-run]

Nothing here is a real target or a real design: the structures are generated
from a fixed sequence pattern, and the numbers are chosen to make the ranking
interesting - one design the generator likes and the independent model does
not, and one that touches nothing at all.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from orthobinder.cli import main  # noqa: E402
from orthobinder.pipeline.jobs import save_jobs  # noqa: E402
from orthobinder.engines.base import Job  # noqa: E402

TARGET_FIRST_RESIDUE = 18
TARGET_LENGTH = 20
TARGET_SEQUENCE = "AFTVTVPKDLYVVEYGSNMT"

#: (design name, binder sequence, distance from the target in angstrom,
#:  cross-chain PAE the independent model reports)
DESIGNS = [
    ("demo_l12_s1", "SLEEFKEEVEKKE", 4.0, 1.5),
    ("demo_l14_s2", "MNPQRSTVWYACDE", 4.5, 4.0),
    ("demo_l16_s3", "GHIKLMNPQRSTVWY", 30.0, 18.0),
]


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def _chain(lines, serial, sequence, chain, first_residue, y0):
    for index, letter in enumerate(sequence):
        x0 = 3.8 * index
        res_id = first_residue + index
        res_name = _THREE[letter]
        for name, element, dx, dy, dz in (
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.5, 0.0, 0.0),
            ("C", "C", 2.5, 1.0, 0.0),
            ("O", "O", 2.5, 2.2, 0.0),
            ("CB", "C", 1.5, -1.5, 0.5),
        ):
            lines.append(
                _atom(serial, name, res_name, chain, res_id, x0 + dx, y0 + dy, dz, element)
            )
            serial += 1
    return serial


def write_target(path: Path) -> Path:
    lines: list[str] = []
    serial = _chain(lines, 1, TARGET_SEQUENCE, "A", TARGET_FIRST_RESIDUE, 0.0)
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_design(path: Path, sequence: str, offset: float) -> Path:
    lines: list[str] = []
    serial = _chain(lines, 1, TARGET_SEQUENCE, "A", TARGET_FIRST_RESIDUE, 0.0)
    serial = _chain(lines, serial, sequence, "B", 1, offset)
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_bindcraft_output(design_dir: Path) -> None:
    """A shard directory shaped like BindCraft left it."""
    relaxed = design_dir / "MPNN" / "Relaxed"
    relaxed.mkdir(parents=True, exist_ok=True)
    header = [
        "Design", "Sequence", "Length", "MPNN_score", "MPNN_seq_recovery",
        "InterfaceResidues", "Helicity", "Target_Hotspot", "Unrelaxed_Clashes",
        "Relaxed_Clashes", "Binder_Energy_Score", "Surface_Hydrophobicity",
        "ShapeComplementarity",
    ]
    for model in range(1, 6):
        header += [
            f"{model}_pLDDT", f"{model}_pTM", f"{model}_i_pTM", f"{model}_pAE",
            f"{model}_i_pAE", f"{model}_i_pLDDT", f"{model}_ss_pLDDT",
        ]
    rows = [",".join(header)]
    for name, sequence, offset, _ in DESIGNS:
        # Two models per design, as BindCraft writes them: the first design
        # looks best to the generator, which is the point of the example.
        self_iptm = 0.83 if name.endswith("s1") else 0.71
        for model, iptm in ((1, self_iptm), (2, self_iptm - 0.05)):
            values = [
                name, sequence, str(len(sequence)), "-1.20", "0.62",
                "B33,B36", "0.55", "20", "0", "0", "-31.5", "0.32", "0.71",
            ]
            for index in range(1, 6):
                if index == model:
                    values += ["88.0", "0.84", f"{iptm:.2f}", "4.2", "6.1", "0.80", "0.86"]
                else:
                    values += [""] * 7
            rows.append(",".join(values))
        write_design(relaxed / f"{name}_model1.pdb", sequence, offset)
    (design_dir / "mpnn_design_stats.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    save_jobs(
        design_dir,
        [Job(engine="bindcraft-v1", workdir=design_dir, argv=("true",), name="cpu")],
    )


def write_boltz_output(rescore_dir: Path) -> None:
    """A prediction directory shaped like Boltz-2 left it."""
    rescore_dir.mkdir(parents=True, exist_ok=True)
    target_len = len(TARGET_SEQUENCE)
    for name, sequence, _, cross_pae in DESIGNS:
        key = f"{name}_model1"
        binder_len = len(sequence)
        size = target_len + binder_len
        pae = np.full((size, size), 1.0)
        pae[:target_len, target_len:] = cross_pae
        pae[target_len:, :target_len] = cross_pae
        np.savez(rescore_dir / f"pae_{key}_model_0.npz", pae=pae)
        confidence = {
            "pair_chains_iptm": {"0": {"1": 0.91}, "1": {"0": 0.91}},
            "protein_iptm": 0.88,
            "complex_plddt": 0.93,
            "complex_iplddt": 0.85,
        }
        (rescore_dir / f"confidence_{key}_model_0.json").write_text(
            json.dumps(confidence), encoding="utf-8"
        )
    save_jobs(
        rescore_dir,
        [
            Job(
                engine="boltz2",
                workdir=rescore_dir,
                argv=("true",),
                name="seed1",
                target_chains=("A",),
                binder_chains=("B",),
            )
        ],
    )


def run(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="quickstart-run")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        print(f"{run_dir} already exists; remove it or pass --run-dir")
        raise SystemExit(1)

    target = write_target(run_dir.parent / f"{run_dir.name}-target.pdb")
    print(f"wrote a synthetic target: {target}")

    steps: list[list[str]] = [
        [
            "init", str(run_dir), "--target", str(target), "--name", "quickstart",
            "--chains", "A", "--binder-chains", "B",
            "--hotspots", f"A:{TARGET_FIRST_RESIDUE + 2}",
        ],
        ["prep", str(run_dir)],
    ]
    for step in steps:
        print("\n$ orthobinder " + " ".join(step))
        if main(step) != 0:
            raise SystemExit("step failed")

    # The engine output appears between prep and collect, exactly as it would
    # after a real design run.
    write_bindcraft_output(run_dir / "design" / "bindcraft-v1")
    write_boltz_output(run_dir / "rescore" / "boltz2")

    for step in (
        ["collect", str(run_dir), "--engines", "bindcraft-v1"],
        ["merge", str(run_dir), "--model", "boltz2"],
        ["score", str(run_dir)],
        ["rank", str(run_dir), "--top", "3"],
        ["export", str(run_dir)],
        ["check", str(run_dir / "submit")],
    ):
        print("\n$ orthobinder " + " ".join(step))
        if main(step) != 0:
            raise SystemExit("step failed")

    print("\n--- what the ranking decided ---")
    ranked = run_dir / "tables" / "ranked.csv"
    for line in ranked.read_text(encoding="utf-8").splitlines():
        print(line)
    print(f"\nsubmission: {run_dir / 'submit'}")


if __name__ == "__main__":
    run(sys.argv[1:])
