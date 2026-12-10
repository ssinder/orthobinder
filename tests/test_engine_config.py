"""The engine configuration an adapter is handed, and what it does with it."""

from __future__ import annotations

from pathlib import Path

import orthobinder
from orthobinder.engines import registry
from orthobinder.engines.esmfold2 import ESMFold2Request


def test_python_paths_default_to_this_package():
    adapter = registry.get_engine("esmfold2", env={})
    expected = Path(orthobinder.__file__).resolve().parent.parent
    assert adapter.config.python_paths == (expected,)


def test_python_paths_can_be_overridden():
    adapter = registry.get_engine(
        "esmfold2", env={"ORTHOBINDER_ESMFOLD2_PYTHONPATH": "/opt/orthobinder/src"}
    )
    # The caller's path comes first; the package root is still appended, because
    # the job runs "python -m orthobinder.engines.<name>".
    assert adapter.config.python_paths[0] == Path("/opt/orthobinder/src")
    assert adapter.config.python_paths[-1] == Path(orthobinder.__file__).resolve().parent.parent


def test_esmfold2_job_environment_can_import_the_package(tmp_path: Path):
    adapter = registry.get_engine("esmfold2", env={})
    request = ESMFold2Request(
        workdir=tmp_path,
        target_sequences={"A": "AAAA"},
        design_sequences={"d1_model1": "ACD"},
    )
    env = adapter._env_for(request)
    assert "PYTHONPATH" in env
    assert str(Path(orthobinder.__file__).resolve().parent.parent) in env["PYTHONPATH"]
    # Offline by design: the compute host cannot reach the hub.
    assert env["HF_HUB_OFFLINE"] == "1"


def test_an_unsupported_engine_explains_itself():
    try:
        registry.get_engine("boltzgen", env={})
    except KeyError as exc:
        assert "unsupported" in str(exc)
    else:  # pragma: no cover - the registry must refuse it
        raise AssertionError("boltzgen should be refused")


def test_rfdiffusion_never_contradicts_itself_about_determinism(tmp_path: Path):
    import sys

    from orthobinder.engines.base import EngineConfig
    from orthobinder.engines.rfdiffusion1 import RFdiffusion1Adapter, RFdiffusion1Request

    kit = tmp_path / "kit"
    (kit / "stock" / "rfdiffusion-abc").mkdir(parents=True)
    (kit / "run.sh").write_text("#!/bin/bash\n")
    weights = tmp_path / "weights"
    weights.mkdir()
    target = tmp_path / "t.pdb"
    target.write_text(
        "ATOM      1  N   ALA A  18       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A  18       1.500   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    adapter = RFdiffusion1Adapter(
        config=EngineConfig(root=kit, python=Path(sys.executable), weights=weights)
    )
    request = RFdiffusion1Request(
        workdir=tmp_path / "out",
        target_pdb=target,
        target_chains=("A",),
        binder_lengths=(65,),
        num_designs=1,
        chain_ranges={"A": (18, 132)},
        seed=7,
    )
    job = adapter.plan(request)[0]
    assert "inference.deterministic" not in job.env
    assert "inference.final_step" not in job.env
    assert "inference.deterministic=False" in job.argv
    # RFD_ROOT is what run.sh resolves against; without it the job fails early.
    assert job.env["RFD_ROOT"] == str(kit / "stock" / "rfdiffusion-abc")


def test_cif_reader_ignores_loops_after_atom_site(tmp_path: Path):
    from orthobinder.engines.base import read_cif_chain_sequences

    cif = tmp_path / "generated.cif"
    cif.write_text(
        "data_x\n"
        "loop_\n"
        "_entity.id\n"
        "_entity.type\n"
        "1 polymer\n"
        "#\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "ATOM ALA A 1 A 1\n"
        "ATOM GLY A 2 A 2\n"
        "ATOM SER B 1 B 1\n"
        "#\n"
        "loop_\n"
        "_chem_comp.id\n"
        "_chem_comp.type\n"
        "ALA peptide\n"
        "GLY peptide\n"
    )
    sequences = read_cif_chain_sequences(cif)
    assert sequences == {"A": "AG", "B": "S"}


def test_proteinmpnn_check_requires_a_real_colabdesign(tmp_path: Path):
    import sys

    from orthobinder.engines.base import EngineConfig
    from orthobinder.engines.proteinmpnn import ProteinMPNNAdapter

    weights = tmp_path / "weights"
    weights.mkdir()
    # A path that exists but holds no colabdesign package must not pass: the
    # registry appends this package's own root, which always exists.
    empty = tmp_path / "empty"
    empty.mkdir()
    adapter = ProteinMPNNAdapter(
        config=EngineConfig(
            python=Path(sys.executable), python_paths=(empty,), weights=weights
        )
    )
    report = adapter.check({})
    assert any("colabdesign" in item for item in report.missing)

    checkout = tmp_path / "ColabDesign"
    (checkout / "colabdesign").mkdir(parents=True)
    adapter = ProteinMPNNAdapter(
        config=EngineConfig(
            python=Path(sys.executable), python_paths=(empty, checkout), weights=weights
        )
    )
    report = adapter.check({})
    assert not any("colabdesign" in item for item in report.missing)
    assert report.found["colabdesign"] == str(checkout)
