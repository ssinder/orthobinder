"""RFD4-Proteina: the plan it writes and the output it parses.

The parse test deliberately puts a second loop after _atom_site: a reader that
keeps whichever loop came last returns nothing, and that is exactly how the
first real run of this adapter failed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from orthobinder.engines.base import EngineConfig, Hotspot, Job
from orthobinder.engines.rfd4 import RFD4Adapter, RFD4Request


def _target(path: Path) -> Path:
    lines = []
    serial = 1
    for index in range(18, 23):
        for name, element in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} ALA A{index:4d}    "
                f"{3.8 * (index - 18):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2s}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _generated_cif(path: Path) -> Path:
    rows = []
    # Target chain A (5 residues) and a longer binder chain B (8 residues).
    for index in range(1, 6):
        rows.append(f"ATOM ALA A {index} A {index}")
    for index in range(1, 9):
        rows.append(f"ATOM SER B {index} B {index}")
    path.write_text(
        "data_x\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        + "\n".join(rows)
        + "\n#\nloop_\n_chem_comp.id\n_chem_comp.type\nALA peptide\n"
    )
    return path


def _adapter(tmp_path: Path) -> RFD4Adapter:
    weights = tmp_path / "weights"
    weights.mkdir(exist_ok=True)
    cache = tmp_path / "hf"
    cache.mkdir(exist_ok=True)
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    return RFD4Adapter(
        config=EngineConfig(
            python=Path(sys.executable),
            root=root,
            weights=weights,
            cache=cache,
        )
    )


def test_plan_writes_the_condition_spec_and_the_command(tmp_path: Path):
    target = _target(tmp_path / "target.pdb")
    adapter = _adapter(tmp_path)
    request = RFD4Request(
        workdir=tmp_path / "out",
        target_pdb=target,
        target_chains=("A",),
        chain_ranges={"A": (18, 22)},
        hotspots=(Hotspot("A", 20),),
        binder_length_range=(65, 65),
        num_replicates=1,
        batch_size=1,
        seed=7,
        key="smoke",
        # The generate entry point lives outside the project root in practice,
        # so it is passed explicitly.
        generate_script=tmp_path / "project" / "rfd4_generate.py",
    )
    job = adapter.plan(request)[0]

    argv = " ".join(job.argv)
    assert "inputs=" in argv and "out_dir=" in argv
    assert "num_replicates=1" in argv and "batch_size=1" in argv
    assert "seed=7" in argv
    # Metrics are disabled: scoring needs a refolding environment we do not have.
    assert "~metrics" in argv

    spec = (Path(job.workdir) / "smoke.yaml").read_text()
    # The contig must use the real residue range, never A1-N.
    assert "A18-22" in spec
    assert "C_CRDGRP" in spec and "C_SEQ" in spec and "C_HOT" in spec
    assert "sel('A/*/[20]')" in spec

    env = job.env
    assert env["DATA_PATH"] == str(tmp_path / "weights")
    assert env["HF_HOME"] == str(tmp_path / "hf")
    assert env["PROJECT_ROOT"] == str(tmp_path / "project")
    assert env["TOKENIZERS_PARALLELISM"] == "false"


def test_parse_picks_the_longest_non_target_chain(tmp_path: Path):
    adapter = _adapter(tmp_path)
    cif = _generated_cif(tmp_path / "smoke_0_generated.cif")
    job = Job(
        engine="rfd4-proteina",
        workdir=tmp_path,
        argv=("true",),
        target_chains=("A",),
    )
    records = adapter.parse(job)
    assert len(records) == 1
    record = records[0]
    assert record.design_id == "smoke_0"
    assert record.binder_chains == ("B",)
    assert record.sequence == "SSSSSSSS"
    assert record.structure_path == cif
    assert record.target_chains == ("A",)


def test_parse_ignores_a_file_without_chains(tmp_path: Path):
    adapter = _adapter(tmp_path)
    (tmp_path / "empty_generated.cif").write_text("data_x\nloop_\n_chem_comp.id\nALA\n")
    job = Job(engine="rfd4-proteina", workdir=tmp_path, argv=("true",), target_chains=("A",))
    assert adapter.parse(job) == []
