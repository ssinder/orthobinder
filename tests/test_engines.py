"""Tests for the engine adapters.

The rules this file follows:

* no engine is ever launched.  Every test asserts on the argv, the
  environment and the input files an adapter *builds*, or on a parser fed a
  synthetic output file;
* no real target, sequence, PDB id or campaign result appears here.  The
  structures are two-residue peptides written as PDB and mmCIF text;
* the quirks are the point.  Each test names the mistake it prevents.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orthobinder.engines import (
    EngineConfig,
    ScoredDesign,
    get_engine,
    list_engines,
    unsupported_reason,
)
from orthobinder.engines.base import (
    DesignRecord,
    Hotspot,
    Job,
    read_cif_chain_sequences,
)
from orthobinder.engines.bindcraft2 import (
    RELAXED_GATES,
    BindCraft2Adapter,
    BindCraft2Request,
)
from orthobinder.engines.bindcraft_v1 import (
    BindCraftRequest,
    BindCraftV1Adapter,
)
from orthobinder.engines.boltz2 import (
    Boltz2Adapter,
    Boltz2Request,
    build_input_yaml,
    pick_binder_chain_id,
)
from orthobinder.engines.esmfold2 import (
    ESMFold2Adapter,
    ESMFold2Request,
    build_input,
    residue_token_picks,
    resolve_residue_pae,
)
from orthobinder.engines.proteinmpnn import (
    ProteinMPNNAdapter,
    ProteinMPNNRequest,
    split_colabdesign_sequences,
)
from orthobinder.engines.rfd4 import (
    RFD4Adapter,
    RFD4Request,
    build_condition_spec,
)
from orthobinder.engines.rfdiffusion1 import (
    RFdiffusion1Adapter,
    RFdiffusion1Request,
    build_contig,
)

# --------------------------------------------------------------------------
# Synthetic fixtures
# --------------------------------------------------------------------------


def _pdb_text(chains: dict[str, list[int]]) -> str:
    """A minimal PDB with one CA atom per residue."""
    lines = []
    serial = 1
    for chain, resids in chains.items():
        for resid in resids:
            x = resid * 1.5
            lines.append(
                "ATOM  "
                + f"{serial:5d}"
                + " "
                + " CA "
                + " "
                + "ALA"
                + " "
                + chain
                + f"{resid:4d}"
                + " "
                + "   "
                + f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}"
                + "  1.00"
                + "  0.00"
                + "          "
                + " C"
            )
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def _cif_text(chains: dict[str, list[tuple[int, str]]]) -> str:
    """A minimal mmCIF with one CA atom per residue."""
    header = [
        "data_synthetic",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_atom_id",
    ]
    rows = []
    serial = 0
    for chain, residues in chains.items():
        for resid, resname in residues:
            serial += 1
            rows.append(
                f"ATOM {serial} C CA . {resname} {chain} {chain} {resid} ? "
                f"0.000 0.000 0.000 1.00 0.00 {resid} {chain} 1 {resname} CA"
            )
    return "\n".join(header + rows) + "\n"


@pytest.fixture
def target_pdb(tmp_path: Path) -> Path:
    """A synthetic single-chain target whose residues run from 12 to 20."""
    path = tmp_path / "target.pdb"
    path.write_text(_pdb_text({"A": list(range(12, 21))}), encoding="utf-8")
    return path


def _bindcraft_root(tmp_path: Path) -> Path:
    """A fake BindCraft checkout with the files the adapter looks for."""
    root = tmp_path / "BindCraft"
    (root / "settings_filters").mkdir(parents=True)
    (root / "settings_advanced").mkdir(parents=True)
    (root / "bindcraft.py").write_text("# stub\n", encoding="utf-8")
    (root / "settings_filters" / "default_filters.json").write_text(
        "{}\n", encoding="utf-8"
    )
    for name in (
        "default_4stage_multimer.json",
        "default_4stage_multimer_r1.json",
        "default_4stage_multimer_r2.json",
    ):
        (root / "settings_advanced" / name).write_text("{}\n", encoding="utf-8")
    return root


# --------------------------------------------------------------------------
# Package level
# --------------------------------------------------------------------------


def test_engines_import_without_biotite():
    """The engines layer must import with no structure backend installed."""
    code = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'biotite' or name.startswith('biotite.'):\n"
        "            raise ImportError('biotite is blocked for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import orthobinder.engines\n"
        "import orthobinder.scheduler\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_registry_lists_every_documented_engine():
    names = {spec.name for spec in list_engines()}
    assert names == {
        "bindcraft-v1",
        "bindcraft2",
        "rfdiffusion1",
        "rfd4-proteina",
        "proteinmpnn",
        "boltz2",
        "esmfold2",
    }


def test_registry_resolves_aliases():
    assert get_engine("bindcraft", env={}).spec.name == "bindcraft-v1"
    assert get_engine("rfdiffusion", env={}).spec.name == "rfdiffusion1"
    assert get_engine("bc2", env={}).spec.name == "bindcraft2"


def test_registry_rejects_an_unknown_engine():
    with pytest.raises(KeyError) as excinfo:
        get_engine("not-an-engine", env={})
    assert "unknown engine" in str(excinfo.value)


def test_unsupported_engines_are_documented_with_a_reason():
    """The unsupported table is a feature: every entry explains itself."""
    from orthobinder.engines.registry import UNSUPPORTED_ENGINES

    assert UNSUPPORTED_ENGINES, "the unsupported table must not be empty"
    for name, reason in UNSUPPORTED_ENGINES.items():
        assert reason.strip(), f"{name} has no reason"
        assert "\n" not in reason, f"the reason for {name} must be one line"
    assert unsupported_reason("boltzgen") is not None
    assert unsupported_reason("bindcraft-v1") is None


def test_getting_an_unsupported_engine_says_why():
    with pytest.raises(KeyError) as excinfo:
        get_engine("rfdiffusion3", env={})
    message = str(excinfo.value)
    assert "unsupported" in message
    assert "manylinux_2_28" in message


def test_engine_paths_come_from_the_environment(tmp_path: Path):
    """No interpreter or binary path is baked into the package."""
    env = {
        "ORTHOBINDER_BINDCRAFT_V1_PYTHON": str(tmp_path / "python"),
        "ORTHOBINDER_BINDCRAFT_V1_ROOT": str(tmp_path / "root"),
    }
    adapter = get_engine("bindcraft-v1", env=env)
    assert adapter.config.python == tmp_path / "python"
    assert adapter.config.root == tmp_path / "root"


def test_self_reported_and_rescored_metrics_stay_apart():
    """The distinction is the heart of the project, so it is in the type."""
    record = DesignRecord(
        design_id="d1",
        engine="bindcraft-v1",
        sequence="ACDEF",
        self_metrics={"i_pTM": 0.8},
    )
    assert record.self_metric("i_pTM") == 0.8
    assert "ipsae" not in record.self_metrics

    scored = ScoredDesign(record=record, scorer="esmfold2", metrics={"ipsae": 0.71})
    assert scored.rescored_metric("ipsae") == 0.71
    assert "ipsae" not in scored.record.self_metrics
    assert scored.design_id == "d1"


# --------------------------------------------------------------------------
# BindCraft v1
# --------------------------------------------------------------------------


def _bindcraft_adapter(tmp_path: Path) -> BindCraftV1Adapter:
    root = _bindcraft_root(tmp_path)
    return BindCraftV1Adapter(
        config=EngineConfig(root=root, python=Path(sys.executable))
    )


def test_bindcraft_plan_builds_the_expected_argv(tmp_path: Path, target_pdb: Path):
    adapter = _bindcraft_adapter(tmp_path)
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_name="synthetic",
        target_chains=("A",),
        hotspots=(Hotspot("A", 14), Hotspot("A", 15)),
        binder_lengths=(60, 100),
        num_designs=7,
        gpus=("0", "1"),
    )
    jobs = adapter.plan(request)

    assert len(jobs) == 2
    for job in jobs:
        assert job.argv[0] == sys.executable
        assert job.argv[1] == "-u"
        assert job.argv[2].endswith("bindcraft.py")
        assert job.argv[3] == "--settings"
        assert job.argv[5] == "--filters"
        assert job.argv[6].endswith("settings_filters/default_filters.json")
        assert job.argv[7] == "--advanced"
        assert job.argv[8].endswith("default_4stage_multimer_r1.json")
        assert job.env["BINDCRAFT_MAX_ATTEMPTS_PER_GPU"] == "20"
        assert job.env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_bindcraft_settings_carry_the_documented_keys(
    tmp_path: Path, target_pdb: Path
):
    adapter = _bindcraft_adapter(tmp_path)
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_name="synthetic",
        target_chains=("A",),
        hotspots=(Hotspot("A", 14), Hotspot("A", 15)),
        binder_lengths=(60, 100),
        num_designs=7,
        gpus=("0",),
    )
    job = adapter.plan(request)[0]
    settings = json.loads((Path(job.workdir) / "settings.json").read_text())

    assert settings["starting_pdb"] == str(target_pdb)
    # The binder gets its own chain id, never the run name: BindCraft uses it as
    # a chain, and a name that collides with the target breaks the design.
    assert settings["binder_name"] == "B"
    assert settings["chains"] == "A"
    # Hotspots are chain qualified: BindCraft's prep_pos understands A14.
    assert settings["target_hotspot_residues"] == "A14,A15"
    assert settings["lengths"] == [60, 100]
    assert settings["number_of_final_designs"] == 7
    assert settings["design_path"] == str(job.workdir)


def test_bindcraft_gives_every_gpu_its_own_directory(tmp_path: Path, target_pdb: Path):
    """Two cards writing one design_path is how half the designs vanish."""
    adapter = _bindcraft_adapter(tmp_path)
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        gpus=("0", "1"),
    )
    jobs = adapter.plan(request)
    design_paths = {
        json.loads((Path(job.workdir) / "settings.json").read_text())["design_path"]
        for job in jobs
    }
    assert len(design_paths) == 2


def test_bindcraft_profile_selects_the_advanced_settings(tmp_path: Path, target_pdb: Path):
    adapter = _bindcraft_adapter(tmp_path)
    for profile, expected in (
        ("full", "default_4stage_multimer.json"),
        ("r1", "default_4stage_multimer_r1.json"),
        ("r2", "default_4stage_multimer_r2.json"),
    ):
        request = BindCraftRequest(
            workdir=tmp_path / f"out_{profile}",
            target_pdb=target_pdb,
            target_chains=("A",),
            profile=profile,
        )
        job = adapter.plan(request)[0]
        assert job.argv[8].endswith(expected)

    with pytest.raises(ValueError, match="profile"):
        adapter.plan(
            BindCraftRequest(
                workdir=tmp_path / "bad",
                target_pdb=target_pdb,
                target_chains=("A",),
                profile="turbo",
            )
        )


def test_bindcraft_watchdog_and_timeout_env(tmp_path: Path, target_pdb: Path):
    adapter = _bindcraft_adapter(tmp_path)
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        timeout_sec=18000,
        seed=7,
        watchdog=((35, 0.55), (38, 0.65)),
    )
    job = adapter.plan(request)[0]
    assert job.env["BINDCRAFT_TIMEOUT_SEC"] == "18000"
    assert job.env["BINDCRAFT_SEED"] == "7"
    assert job.env["BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT"] == "35"
    assert job.env["BINDCRAFT_STAGE1_WATCHDOG_PLDDT"] == "0.55"
    assert job.env["BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT2"] == "38"
    assert job.env["BINDCRAFT_STAGE1_WATCHDOG_PLDDT2"] == "0.65"


def test_bindcraft_refuses_to_expose_a_whole_environment_lib(tmp_path: Path, target_pdb: Path):
    """Exposing the environment lib dir segfaults the process silently."""
    env_root = tmp_path / "envs" / "BindCraft"
    python = env_root / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("# stub\n", encoding="utf-8")
    (env_root / "lib").mkdir()

    root = _bindcraft_root(tmp_path)
    adapter = BindCraftV1Adapter(
        config=EngineConfig(
            root=root, python=python, lib_dirs=(env_root / "lib",)
        )
    )
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
    )
    with pytest.raises(ValueError, match="cuDNN"):
        adapter.plan(request)


def test_bindcraft_parse_returns_the_whole_candidate_pool(tmp_path: Path):
    """The pool is the full CSV, including designs BindCraft rejected."""
    shard = tmp_path / "shard"
    (shard / "Accepted").mkdir(parents=True)
    (shard / "Rejected").mkdir(parents=True)
    header = ["Design", "Length", "Sequence", "MPNN_score"] + [
        f"{m}_i_pTM" for m in range(1, 6)
    ]
    lines = [",".join(header)]
    for model, value in enumerate([0.5, 0.9, 0.6, 0.7, 0.8], start=1):
        lines.append(
            ",".join(
                ["kept", "12", "ACDEFGHIKLMN", "0.31"]
                + [f"{value if m == model else ''}" for m in range(1, 6)]
            )
        )
    lines.append("dropped,10,ACDEFGHIKL,,0.20,,,,")
    (shard / "mpnn_design_stats.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (shard / "Accepted" / "kept_model2.pdb").write_text("END\n", encoding="utf-8")
    (shard / "Rejected" / "dropped_model1.pdb").write_text("END\n", encoding="utf-8")

    adapter = BindCraftV1Adapter()
    job = Job(engine="bindcraft-v1", workdir=shard, argv=("stub",))
    records = adapter.parse(job)

    assert {record.design_id for record in records} == {"kept", "dropped"}
    kept = next(r for r in records if r.design_id == "kept")
    assert kept.self_metrics["Model"] == 2
    assert kept.self_metrics["i_pTM"] == pytest.approx(0.9)
    assert kept.sequence == "ACDEFGHIKLMN"
    assert kept.target_chains == ("A",)
    assert kept.binder_chains == ("B",)

    dropped = next(r for r in records if r.design_id == "dropped")
    assert dropped.structure_path is not None
    assert dropped.structure_path.parent.name == "Rejected"


# --------------------------------------------------------------------------
# BindCraft2
# --------------------------------------------------------------------------


def test_bindcraft2_campaign_forces_targeting_off(tmp_path: Path, target_pdb: Path):
    adapter = BindCraft2Adapter(
        config=EngineConfig(binary=tmp_path / "bindcraft")
    )
    request = BindCraft2Request(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_name="synthetic",
        target_chains=("A",),
        hotspots=(Hotspot("A", 14),),
        binder_lengths=(40, 50, 60),
        gpus=("0",),
    )
    job = adapter.plan(request)[0]
    campaign = json.loads(Path(job.argv[-1]).read_text())

    assert campaign["forced_targeting"] is False
    # An explicit list, never a range.
    assert campaign["binder_lengths"] == [40, 50, 60]
    assert campaign["targets"][0]["hotspots"] == "A14"
    for gate, value in RELAXED_GATES.items():
        assert campaign[gate] == value
    assert campaign["autotune"] is False
    assert campaign["desperation"] is False
    assert job.argv[-2] == "design"


def test_bindcraft2_refuses_forced_targeting(tmp_path: Path, target_pdb: Path):
    adapter = BindCraft2Adapter(config=EngineConfig(binary=tmp_path / "bindcraft"))
    request = BindCraft2Request(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        binder_lengths=(40,),
        campaign_overrides={"forced_targeting": True},
    )
    with pytest.raises(ValueError, match="forced_targeting"):
        adapter.plan(request)


def test_bindcraft2_hotspots_must_exist_in_the_target(tmp_path: Path, target_pdb: Path):
    """Hotspots are structure-file residue numbers."""
    adapter = BindCraft2Adapter(config=EngineConfig(binary=tmp_path / "bindcraft"))
    request = BindCraft2Request(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        hotspots=(Hotspot("A", 999),),
        binder_lengths=(40,),
    )
    with pytest.raises(ValueError, match="renumber"):
        adapter.plan(request)


def test_bindcraft2_parse_reads_the_full_refolded_pool(tmp_path: Path):
    campaign = tmp_path / "campaign"
    (campaign / "2_Refolded").mkdir(parents=True)
    (campaign / "3_Ranked").mkdir(parents=True)
    header = "design,Binder_Sequence,i_pTM,pLDDT\n"
    (campaign / "2_Refolded" / "!_Refolded.csv").write_text(
        header
        + "d1_candidate0,ACDEFGHIKL,0.81,0.88\n"
        + "d1_candidate1,ACDEFGHIKM,0.79,0.85\n"
        + "d2_candidate0,WWYYWWYYWW,0.55,0.60\n",
        encoding="utf-8",
    )
    (campaign / "3_Ranked" / "!_Ranked.csv").write_text(
        "design,i_pTM\nd1_seq0,0.81\n", encoding="utf-8"
    )

    adapter = BindCraft2Adapter()
    job = Job(engine="bindcraft2", workdir=campaign, argv=("stub",))
    records = adapter.parse(job)

    assert len(records) == 3
    by_id = {record.design_id: record for record in records}
    assert by_id["d1_candidate0"].self_metrics["bc2_accepted"] is True
    # d2 is not in the ranked table, but it is still a candidate.
    assert by_id["d2_candidate0"].self_metrics["bc2_accepted"] is False
    assert by_id["d2_candidate0"].sequence == "WWYYWWYYWW"
    assert by_id["d1_candidate0"].self_metrics["iptm"] == pytest.approx(0.81)


# --------------------------------------------------------------------------
# RFdiffusion1
# --------------------------------------------------------------------------


def test_contig_uses_the_real_residue_range():
    """A contig of A1-N fails when the target does not start at residue 1."""
    assert build_contig({"A": (18, 132)}, 65) == "[A18-132/0 65-65]"
    assert build_contig({"A": (18, 132), "B": (1, 40)}, 65) == (
        "[A18-132/0 B1-40/0 65-65]"
    )


def test_rfdiffusion_plan_builds_hydra_overrides(tmp_path: Path, target_pdb: Path):
    root = tmp_path / "kit"
    root.mkdir()
    (root / "run.sh").write_text("# stub\n", encoding="utf-8")
    adapter = RFdiffusion1Adapter(
        config=EngineConfig(root=root, python=Path(sys.executable))
    )
    request = RFdiffusion1Request(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        hotspots=(Hotspot("A", 14), Hotspot(None, 15)),
        binder_lengths=(65,),
        chain_ranges={"A": (12, 20)},
        num_designs=4,
        gpus=("0",),
    )
    job = adapter.plan(request)[0]

    assert job.argv[0] == "bash"
    assert job.argv[1].endswith("run.sh")
    assert job.argv[2] == "design"
    assert job.argv[3] == "--config"
    assert job.argv[5] == "--mode"
    assert f"inference.input_pdb={target_pdb}" in job.argv
    assert "contigmap.contigs=[A12-20/0 65-65]" in job.argv
    # Hotspots are chain qualified, even when the caller left the chain out.
    assert "ppi.hotspot_res=[A14,A15]" in job.argv
    assert any(a.startswith("inference.output_prefix=") for a in job.argv)
    assert "inference.num_designs=4" in job.argv
    assert "inference.deterministic=False" in job.argv


def test_rfdiffusion_needs_the_chain_ranges(tmp_path: Path, target_pdb: Path):
    root = tmp_path / "kit"
    root.mkdir()
    (root / "run.sh").write_text("# stub\n", encoding="utf-8")
    adapter = RFdiffusion1Adapter(
        config=EngineConfig(root=root, python=Path(sys.executable))
    )
    with pytest.raises(ValueError, match="chain ranges"):
        adapter.plan(
            RFdiffusion1Request(
                workdir=tmp_path / "out",
                target_pdb=target_pdb,
                target_chains=("A",),
            )
        )


def test_rfdiffusion_rejects_a_range_that_is_not_in_the_structure(
    tmp_path: Path, target_pdb: Path
):
    root = tmp_path / "kit"
    root.mkdir()
    (root / "run.sh").write_text("# stub\n", encoding="utf-8")
    adapter = RFdiffusion1Adapter(
        config=EngineConfig(root=root, python=Path(sys.executable))
    )
    with pytest.raises(ValueError, match="real residue"):
        adapter.plan(
            RFdiffusion1Request(
                workdir=tmp_path / "out",
                target_pdb=target_pdb,
                target_chains=("A",),
                chain_ranges={"A": (1, 20)},
            )
        )


def test_rfdiffusion_parse_excludes_trajectories_and_has_no_sequence(tmp_path: Path):
    shard = tmp_path / "shard"
    shard.mkdir()
    (shard / "des_0.pdb").write_text("END\n", encoding="utf-8")
    (shard / "des_0_p0_traj.pdb").write_text("END\n", encoding="utf-8")

    adapter = RFdiffusion1Adapter()
    job = Job(engine="rfdiffusion1", workdir=shard, argv=("stub",))
    records = adapter.parse(job)

    assert [record.design_id for record in records] == ["des_0"]
    # A backbone is not a design: it still needs a sequencer pass.
    assert records[0].sequence is None


# --------------------------------------------------------------------------
# RFD4-Proteina
# --------------------------------------------------------------------------


def test_rfd4_condition_spec_selections(tmp_path: Path):
    spec = build_condition_spec(
        key="synthetic",
        cif_path=tmp_path / "target.cif",
        chain_ranges={"A": (12, 20)},
        hotspots=[Hotspot("A", 14), Hotspot("A", 15)],
        binder_length_range=(40, 100),
    )
    assert 'contig: "A12-20, /0, E1:40-100"' in spec
    assert "C_CRDGRP:" in spec
    assert "sel('A/*/*/[N,CA,C,O]')" in spec
    assert "C_SEQ:" in spec
    assert "sel('A')" in spec
    assert "C_HOT:" in spec
    assert "sel('A/*/[14,15]')" in spec


def test_rfd4_plan_argv(tmp_path: Path, target_pdb: Path):
    root = tmp_path / "RFD4"
    root.mkdir()
    script = root / "rfd4_generate.py"
    script.write_text("# stub\n", encoding="utf-8")
    adapter = RFD4Adapter(
        config=EngineConfig(
            root=root, python=Path(sys.executable), weights=tmp_path / "weights"
        )
    )
    request = RFD4Request(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        chain_ranges={"A": (12, 20)},
        hotspots=(Hotspot("A", 14),),
        gpus=("0",),
    )
    job = adapter.plan(request)[0]

    assert job.argv[0] == sys.executable
    assert job.argv[1].endswith("rfd4_generate.py")
    assert any(a.startswith("inputs=") for a in job.argv)
    assert any(a.startswith("out_dir=") for a in job.argv)
    assert "num_replicates=1" in job.argv
    assert "batch_size=1" in job.argv
    assert "seed=42" in job.argv
    assert "hf_ckpt_revision=null" in job.argv
    assert "~metrics" in job.argv
    assert job.env["TOKENIZERS_PARALLELISM"] == "false"
    assert job.env["CUDA_VISIBLE_DEVICES"] == "0"


def test_rfd4_binder_is_the_longest_non_target_chain(tmp_path: Path):
    """An expandable segment can split the binder into several chains."""
    shard = tmp_path / "shard"
    shard.mkdir()
    (shard / "design_generated.cif").write_text(
        _cif_text(
            {
                "A": [(1, "ALA"), (2, "GLY")],
                "B": [(1, "ALA"), (2, "GLY"), (3, "SER"), (4, "THR")],
                "C": [(1, "ALA"), (2, "GLY")],
            }
        ),
        encoding="utf-8",
    )
    adapter = RFD4Adapter()
    job = Job(
        engine="rfd4-proteina",
        workdir=shard,
        argv=("stub",),
        target_chains=("A",),
    )
    records = adapter.parse(job)

    assert len(records) == 1
    assert records[0].binder_chains == ("B",)
    assert records[0].sequence == "AGST"
    assert records[0].target_chains == ("A",)


def test_read_cif_chain_sequences(tmp_path: Path):
    path = tmp_path / "x.cif"
    path.write_text(
        _cif_text({"A": [(1, "ALA"), (2, "GLY")], "B": [(1, "SER")]}),
        encoding="utf-8",
    )
    assert read_cif_chain_sequences(path) == {"A": "AG", "B": "S"}


# --------------------------------------------------------------------------
# ProteinMPNN
# --------------------------------------------------------------------------


def test_colabdesign_sequences_split_at_the_binder():
    """ColabDesign joins the chains with "/"; the binder is the trailing part."""
    joined = ["AAA/CCC", "AAA/DDD"]
    assert split_colabdesign_sequences(joined, 1) == ["CCC", "DDD"]
    assert split_colabdesign_sequences(["AAA/BBB/CCC"], 2) == ["CCC"]
    # A chain count that does not match the target count is skipped, not
    # silently reinterpreted.
    assert split_colabdesign_sequences(["AAA"], 1) == []


def test_proteinmpnn_plan_argv(tmp_path: Path, target_pdb: Path):
    adapter = ProteinMPNNAdapter(
        config=EngineConfig(
            python=Path(sys.executable), python_paths=(tmp_path / "ColabDesign",)
        )
    )
    request = ProteinMPNNRequest(
        workdir=tmp_path / "out",
        backbone_pdb=target_pdb,
        target_chains=("A",),
        num_seqs=8,
    )
    job = adapter.plan(request)[0]

    assert job.argv[:3] == (sys.executable, "-m", "orthobinder.engines.proteinmpnn")
    assert "--omit-aa" in job.argv
    assert job.argv[job.argv.index("--omit-aa") + 1] == "C"
    assert job.argv[job.argv.index("--weights") + 1] == "soluble"
    assert job.argv[job.argv.index("--temp") + 1] == "0.1"
    assert job.argv[job.argv.index("--target-chains") + 1] == "A"
    assert str(tmp_path / "ColabDesign") in job.env["PYTHONPATH"]


def test_proteinmpnn_parse_reads_the_fasta(tmp_path: Path):
    out = tmp_path / "mpnn"
    out.mkdir()
    (out / "des_0.fa").write_text(
        ">des_0_seq0,-1.2345\nACDEFGHIKL\n>des_0_seq1,-0.5000\nACDEFGHIKM\n",
        encoding="utf-8",
    )
    adapter = ProteinMPNNAdapter()
    job = Job(engine="proteinmpnn", workdir=out, argv=("stub",))
    records = adapter.parse(job)

    assert [record.design_id for record in records] == ["des_0_seq0", "des_0_seq1"]
    assert records[0].sequence == "ACDEFGHIKL"
    assert records[0].self_metric("MPNN_score") == pytest.approx(-1.2345)


# --------------------------------------------------------------------------
# Boltz-2
# --------------------------------------------------------------------------


def test_boltz_binder_chain_id_comes_from_the_reverse_alphabet():
    assert pick_binder_chain_id(("A",)) == "Z"
    assert pick_binder_chain_id(("A", "B", "C")) == "Z"
    assert pick_binder_chain_id(("Z", "Y")) == "X"


def test_boltz_yaml_puts_the_target_first_and_the_binder_last():
    yaml_text = build_input_yaml(
        name="d1_model1",
        target_sequences={"A": "ACDEFGHIKL", "B": "MNPQRSTVWY"},
        binder_sequence="GGGGGGGGGG",
        binder_chain="Z",
        msa_paths={"A": Path("/tmp/msa/target_A.a3m")},
    )
    assert yaml_text.startswith("version: 1\nsequences:\n")
    assert yaml_text.index("id: A") < yaml_text.index("id: Z")
    assert "msa: /tmp/msa/target_A.a3m" in yaml_text
    # The target chain without an MSA falls back to empty.
    assert "msa: empty" in yaml_text
    # A designed sequence has no homologs.
    assert yaml_text.rstrip().endswith("msa: empty")


def test_boltz_plan_argv(tmp_path: Path):
    adapter = Boltz2Adapter(
        config=EngineConfig(binary=tmp_path / "boltz", cache=tmp_path / "ckpt")
    )
    request = Boltz2Request(
        workdir=tmp_path / "out",
        target_sequences={"A": "ACDEFGHIKL"},
        design_sequences={"d1": "GGGGGGGGGG"},
        msa_paths={"A": tmp_path / "target_A.a3m"},
        seeds=(1, 2),
        gpus=("0",),
    )
    jobs = adapter.plan(request)

    assert len(jobs) == 2
    job = jobs[0]
    assert job.argv[0] == str(tmp_path / "boltz")
    assert job.argv[1] == "predict"
    assert "--cache" in job.argv
    assert job.argv[job.argv.index("--cache") + 1] == str(tmp_path / "ckpt")
    assert job.argv[job.argv.index("--devices") + 1] == "1"
    assert job.argv[job.argv.index("--recycling_steps") + 1] == "5"
    assert job.argv[job.argv.index("--sampling_steps") + 1] == "200"
    assert job.argv[job.argv.index("--seed") + 1] == "1"
    assert jobs[1].argv[jobs[1].argv.index("--seed") + 1] == "2"
    assert job.env["BOLTZ_CACHE"] == str(tmp_path / "ckpt")

    # One YAML per design.
    yaml_files = sorted((tmp_path / "out" / "inputs").glob("*.yaml"))
    assert len(yaml_files) == 1
    assert "id: Z" in yaml_files[0].read_text()


def test_boltz_parse_reads_the_confidence_json(tmp_path: Path):
    out = tmp_path / "pred"
    out.mkdir()
    (out / "confidence_d1_model1_model_0.json").write_text(
        json.dumps(
            {
                "pair_chains_iptm": {"0": {"1": 0.62}, "1": {"0": 0.58}},
                "protein_iptm": 0.71,
                "complex_plddt": 0.83,
                "complex_iplddt": 0.77,
            }
        ),
        encoding="utf-8",
    )
    adapter = Boltz2Adapter()
    job = Job(engine="boltz2", workdir=out, argv=("stub",))
    records = adapter.parse(job)

    assert len(records) == 1
    metrics = records[0].self_metrics
    assert metrics["boltz_iptm"] == pytest.approx(0.58)
    assert metrics["boltz_protein_iptm"] == pytest.approx(0.71)
    assert metrics["boltz_plddt"] == pytest.approx(0.83)


# --------------------------------------------------------------------------
# ESMFold2
# --------------------------------------------------------------------------


def test_esmfold2_input_entry_has_type_id_and_sequence():
    """Upstream reads those three keys directly and raises KeyError without them."""
    payload = build_input(
        name="d1",
        target_sequences={"A": "ACDEFGHIKL"},
        binder_sequence="GGGGGGGGGG",
    )
    assert payload["id"] == "d1"
    for entry in payload["sequences"]:
        assert set(entry) == {"type", "id", "sequence"}
        assert entry["type"] == "protein"


def test_esmfold2_plan_runs_offline(tmp_path: Path):
    adapter = ESMFold2Adapter(
        config=EngineConfig(python=Path(sys.executable), weights=tmp_path / "hf")
    )
    request = ESMFold2Request(
        workdir=tmp_path / "out",
        target_sequences={"A": "ACDEFGHIKL"},
        design_sequences={"d1": "GGGGGGGGGG"},
        seeds=(1,),
        gpus=("0",),
    )
    job = adapter.plan(request)[0]

    assert job.env["HF_HUB_OFFLINE"] == "1"
    assert job.env["TRANSFORMERS_OFFLINE"] == "1"
    assert job.env["HF_HOME"] == str(tmp_path / "hf")
    assert job.argv[1:3] == ("-m", "orthobinder.engines.esmfold2")
    assert job.argv[job.argv.index("--seed") + 1] == "1"
    assert (tmp_path / "out" / "inputs" / "d1.json").exists()


def test_token_pick_mapping_picks_one_token_per_residue():
    """The PAE is atom-expanded, so residue rows have to be picked."""
    tokens = [(0, 0), (0, 1), (0, 2), (1, 3), (2, 4), (2, 5)]
    assert residue_token_picks(tokens) == [0, 3, 4]


def test_resolve_residue_pae_uses_the_picks_when_atom_expanded():
    token_pae = np.arange(36, dtype=float).reshape(6, 6)
    # Six tokens for three residues: the matrix is token-sized, not
    # residue-sized.
    reduced, was_residue_level = resolve_residue_pae(
        token_pae, n_residues=3, token_picks=[0, 3, 4]
    )
    assert was_residue_level is False
    assert reduced.shape == (3, 3)
    assert reduced[0, 1] == pytest.approx(token_pae[0, 3])

    residue_pae = np.arange(9, dtype=float).reshape(3, 3)
    same, was_residue_level = resolve_residue_pae(
        residue_pae, n_residues=3, token_picks=[0, 1, 2]
    )
    assert was_residue_level is True
    assert np.array_equal(same, residue_pae)

# --------------------------------------------------------------------------
# Job and the rescoring parsers
# --------------------------------------------------------------------------


def test_job_describe_is_a_dry_run_summary(tmp_path: Path):
    job = Job(
        engine="bindcraft-v1",
        workdir=tmp_path / "shard",
        argv=("python", "-u", "bindcraft.py", "--settings", "settings.json"),
        env={"BINDCRAFT_SEED": "7"},
        gpu="0",
        name="gpu0",
        log_path=tmp_path / "logs" / "gpu0.log",
    )
    text = job.describe()
    assert "bindcraft-v1 gpu0 (gpu 0)" in text
    assert "python -u bindcraft.py --settings settings.json" in text
    assert "BINDCRAFT_SEED=7" in text
    assert str(tmp_path / "shard") in text


def test_job_command_env_adds_to_the_base_environment(tmp_path: Path):
    job = Job(
        engine="e",
        workdir=tmp_path,
        argv=("x",),
        env={"A": "1"},
        gpu="3",
    )
    env = job.command_env({"B": "2"})
    assert env["A"] == "1"
    assert env["B"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_esmfold2_parse_reads_the_saved_pae(tmp_path: Path):
    out = tmp_path / "d1" / "seed1" / "pae"
    out.mkdir(parents=True)
    pae = np.arange(16, dtype=float).reshape(4, 4)
    np.savez(out / "pae_d1_seed1.npz", pae=pae)
    (out / "pred_d1_seed1.cif").write_text("data_x\n", encoding="utf-8")

    adapter = ESMFold2Adapter()
    job = Job(
        engine="esmfold2",
        workdir=tmp_path / "d1" / "seed1",
        argv=("stub",),
        target_chains=("A",),
    )
    records = adapter.parse(job)

    assert len(records) == 1
    assert records[0].design_id == "d1"
    assert records[0].self_metrics["pae_shape"] == (4, 4)
    assert records[0].structure_path is not None


def test_bindcraft2_records_the_target_chains(tmp_path: Path):
    campaign = tmp_path / "campaign"
    (campaign / "2_Refolded").mkdir(parents=True)
    (campaign / "2_Refolded" / "!_Refolded.csv").write_text(
        "design,Binder_Sequence\nd1_candidate0,ACDEFGHIKL\n", encoding="utf-8"
    )
    adapter = BindCraft2Adapter()
    job = Job(
        engine="bindcraft2",
        workdir=campaign,
        argv=("stub",),
        target_chains=("A", "B"),
    )
    records = adapter.parse(job)
    assert records[0].target_chains == ("A", "B")



def test_bindcraft_binder_name_can_be_chosen(tmp_path: Path, target_pdb: Path):
    adapter = _bindcraft_adapter(tmp_path)
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_name="synthetic",
        target_chains=("A",),
        binder_lengths=(60,),
        num_designs=1,
        binder_name="C",
    )
    job = adapter.plan(request)[0]
    settings = json.loads((Path(job.workdir) / "settings.json").read_text())
    assert settings["binder_name"] == "C"


def test_bindcraft_never_inherits_the_parent_library_path(
    tmp_path: Path, target_pdb: Path, monkeypatch
):
    adapter = _bindcraft_adapter(tmp_path)
    libfix = tmp_path / "libfix"
    libfix.mkdir()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/env/lib")
    request = BindCraftRequest(
        workdir=tmp_path / "out",
        target_pdb=target_pdb,
        target_chains=("A",),
        binder_lengths=(60,),
        num_designs=1,
        libfix_dir=libfix,
    )
    job = adapter.plan(request)[0]
    # Only libfix: mixing in an environment lib directory is the silent
    # cuDNN ABI segfault.
    assert job.env["LD_LIBRARY_PATH"] == str(libfix)


def test_bindcraft2_prefers_the_complex_over_the_monomer(tmp_path: Path):
    from orthobinder.engines.bindcraft2 import BindCraft2Adapter

    root = tmp_path / "campaign"
    monomer = root / "2_Refolded" / "BinderMonomer"
    complexes = root / "2_Refolded" / "Complexes"
    monomer.mkdir(parents=True)
    complexes.mkdir(parents=True)
    # The monomer directory sorts first, so a plain glob picks it.
    (monomer / "d1_monomer.cif").write_text("data_x\n")
    (complexes / "d1.cif").write_text("data_x\n")
    adapter = BindCraft2Adapter()
    found = adapter._find_structure(root, "d1")
    assert found is not None
    assert found.name == "d1.cif"
    assert "Complexes" in found.parts


def test_bindcraft2_structure_lookup_returns_none_when_absent(tmp_path: Path):
    from orthobinder.engines.bindcraft2 import BindCraft2Adapter

    (tmp_path / "campaign").mkdir()
    assert BindCraft2Adapter()._find_structure(tmp_path / "campaign", "d1") is None
