"""Tests for every command handler of the CLI.

The handlers are the wiring between the stages, and the wiring is where the
bugs that cost time live: a flag that is parsed but never applied, a failure
path that overwrites a table, a dry run that quietly starts a job.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("biotite")

from orthobinder.cli import main
from orthobinder.core.table import DesignsTable
from orthobinder.engines.base import DesignRecord, Job
from orthobinder.pipeline.jobs import save_jobs


def _atom(serial, name, res_name, chain, res_id, x, y, z, element):
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _residue(serial, res_name, chain, res_id, x0, y0=0.0):
    return [
        _atom(serial, "N", res_name, chain, res_id, x0, y0, 0.0, "N"),
        _atom(serial + 1, "CA", res_name, chain, res_id, x0 + 1.5, y0, 0.0, "C"),
        _atom(serial + 2, "C", res_name, chain, res_id, x0 + 2.5, y0 + 1.0, 0.0, "C"),
        _atom(serial + 3, "O", res_name, chain, res_id, x0 + 2.5, y0 + 2.2, 0.0, "O"),
        _atom(serial + 4, "CB", res_name, chain, res_id, x0 + 1.5, y0 - 1.5, 0.5, "C"),
    ]


def _target(path: Path) -> Path:
    lines: list[str] = []
    serial = 1
    for index in range(1, 5):
        lines += _residue(serial, "ALA", "A", 17 + index, 3.8 * (index - 1))
        serial += 5
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _complex(path: Path) -> Path:
    lines: list[str] = []
    serial = 1
    for index in range(1, 5):
        lines += _residue(serial, "ALA", "A", 17 + index, 3.8 * (index - 1))
        serial += 5
    for index in range(1, 4):
        lines += _residue(serial, "ALA", "B", index, 3.8 * (index - 1), y0=4.0)
        serial += 5
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


class _Adapter:
    def __init__(self, records=None):
        self.records = records or []
        self.requests = []

    def plan(self, request):
        self.requests.append(request)
        return [
            Job(
                engine="stub",
                workdir=request.workdir,
                argv=("true",),
                name="job0",
                shard="shard0",
            )
        ]

    def parse(self, job):
        return self.records


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    target = _target(tmp_path / "target.pdb")
    assert main(
        [
            "init",
            str(tmp_path / "run"),
            "--target",
            str(target),
            "--name",
            "demo",
            "--hotspots",
            "A:19",
            "--lengths",
            "60,80",
        ]
    ) == 0
    assert main(["prep", str(tmp_path / "run")]) == 0
    return tmp_path / "run"


def _designs(run_dir: Path, tmp_path: Path) -> DesignsTable:
    complex_path = _complex(tmp_path / "design.pdb")
    return DesignsTable.from_rows(
        [
            {
                "Design": "d1",
                "Model": 1,
                "Sequence": "ACD",
                "pdb_path": str(complex_path),
                "target_chains": "A",
                "binder_chains": "B",
                "ef2_ipsae_min": 0.7,
            }
        ]
    )


def test_score_rank_export_status(run_dir: Path, tmp_path: Path, capsys):
    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")

    assert main(["score", str(run_dir)]) == 0
    assert main(["rank", str(run_dir), "--top", "5"]) == 0
    assert main(["export", str(run_dir)]) == 0
    assert main(["status", str(run_dir)]) == 0

    out = capsys.readouterr().out
    assert "scored 1 design" in out
    assert "ranked 1 design" in out
    assert "wrote" in out
    assert "rescorer (independent)" in out
    assert (run_dir / "submit" / "ranked.csv").exists()
    assert (run_dir / "submit" / "submission.fasta").exists()


def test_status_without_rescoring_says_so(run_dir: Path, tmp_path: Path, capsys):
    table = _designs(run_dir, tmp_path)
    table.set("ef2_ipsae_min", [None])
    table.to_csv(run_dir / "tables" / "designs.csv")
    assert main(["status", str(run_dir)]) == 0
    assert "no independent rescoring yet" in capsys.readouterr().out


def test_design_dry_run_plans_and_persists_jobs(run_dir: Path, monkeypatch, capsys):
    from orthobinder.engines import registry

    adapter = _Adapter()
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: adapter)
    assert main(["design", str(run_dir), "--engine", "bindcraft-v1", "--num-designs", "3"]) == 0
    out = capsys.readouterr().out
    assert "planned 1 job(s)" in out
    assert "nothing was started" in out
    assert (run_dir / "design" / "bindcraft-v1" / "jobs.json").exists()
    assert adapter.requests[0].num_designs == 3


def test_design_execute_without_a_gpu_stops(run_dir: Path, monkeypatch):
    from orthobinder.scheduler import gpus

    def boom(*args, **kwargs):
        raise gpus.NvidiaSmiNotFound("no nvidia-smi")

    monkeypatch.setattr(gpus, "detect_free_gpus", boom)
    with pytest.raises(SystemExit):
        main(["design", str(run_dir), "--engine", "bindcraft-v1", "--execute"])


def test_collect_writes_the_designs_table(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    from orthobinder.engines import registry

    complex_path = _complex(tmp_path / "design.pdb")
    directory = run_dir / "design" / "stubgen"
    save_jobs(directory, [Job(engine="stubgen", workdir=directory, argv=("true",))])
    records = [
        DesignRecord(
            design_id="d1",
            engine="stubgen",
            sequence="ACD",
            structure_path=complex_path,
            target_chains=("A",),
            binder_chains=("B",),
            self_metrics={"Model": 1, "i_pTM": 0.8},
        )
    ]
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Adapter(records))
    assert main(["collect", str(run_dir), "--engines", "stubgen"]) == 0
    assert "collected 1 design" in capsys.readouterr().out
    table = DesignsTable.from_csv(run_dir / "tables" / "designs.csv")
    assert table.rows[0]["Design"] == "d1"


def test_collect_without_generators_fails(run_dir: Path):
    with pytest.raises(ValueError, match="no generators configured"):
        main(["collect", str(run_dir)])


def test_merge_without_results_leaves_the_table_alone(run_dir: Path, tmp_path: Path, capsys):
    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    assert main(["merge", str(run_dir), "--model", "boltz2"]) == 1
    assert "left untouched" in capsys.readouterr().out
    assert len(DesignsTable.from_csv(run_dir / "tables" / "designs.csv")) == 1


def test_rescore_dry_run_plans_jobs(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    from orthobinder.engines import registry

    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    adapter = _Adapter()
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: adapter)
    assert main(["rescore", str(run_dir), "--model", "boltz2", "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "planned 1 rescoring job" in out
    assert "nothing was started" in out
    assert (run_dir / "rescore" / "boltz2" / "jobs.json").exists()


def test_multitarget_with_skip_ph(run_dir: Path, tmp_path: Path, capsys):
    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    assert main(["multitarget", str(run_dir), "--skip-ph"]) == 0
    out = capsys.readouterr().out
    assert "conservation: 0 design(s)" in out


def test_export_without_a_ranked_table_stops(run_dir: Path, capsys):
    assert main(["export", str(run_dir)]) == 1
    assert "no ranked table" in capsys.readouterr().out


def test_rank_reports_a_policy_problem(run_dir: Path, tmp_path: Path, capsys):
    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    with pytest.raises(ValueError):
        main(["rank", str(run_dir), "--ph-mode", "target"])
    assert "ph_target" in capsys.readouterr().out


def test_engines_command_lists_supported_and_unsupported(capsys):
    assert main(["engines"]) == 0
    out = capsys.readouterr().out
    assert "bindcraft-v1" in out
    assert "documented as unsupported" in out


def test_doctor_command_runs(capsys):
    assert main(["doctor"]) == 0
    assert "orthobinder environment doctor" in capsys.readouterr().out


def test_policy_show_prints_the_defaults(run_dir: Path, capsys):
    assert main(["policy", str(run_dir), "--show"]) == 0
    out = capsys.readouterr().out
    assert '"weights"' in out
    assert '"top"' in out


def test_policy_set_writes_run_yaml_and_rank_uses_it(run_dir: Path, tmp_path: Path, capsys):
    import yaml

    assert main(["policy", str(run_dir), "--set", "top=5", "--set", "min_ipsae=0.4"]) == 0
    data = yaml.safe_load((run_dir / "run.yaml").read_text())
    assert data["ranking"]["top"] == 5
    assert data["ranking"]["min_ipsae"] == 0.4

    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    assert main(["rank", str(run_dir)]) == 0
    assert "ranked 1 design" in capsys.readouterr().out

    # A gate stricter than the design must stop the ranking, not silently pass.
    assert main(["policy", str(run_dir), "--set", "min_ipsae=0.95"]) == 0
    with pytest.raises(ValueError, match="no design passed"):
        main(["rank", str(run_dir)])


def test_policy_rejects_an_unknown_key(run_dir: Path, capsys):
    assert main(["policy", str(run_dir), "--set", "bogus=1"]) == 2
    assert "unknown ranking key" in capsys.readouterr().out


def test_policy_rejects_a_malformed_pair(run_dir: Path, capsys):
    assert main(["policy", str(run_dir), "--set", "top"]) == 2
    assert "expected key=value" in capsys.readouterr().out


def test_policy_rejects_an_invalid_value(run_dir: Path, capsys):
    assert main(["policy", str(run_dir), "--set", "identity=1.5"]) == 2
    assert "identity" in capsys.readouterr().out


def test_init_records_variants(tmp_path: Path):
    import yaml

    target = _target(tmp_path / "t.pdb")
    variant = _target(tmp_path / "v.pdb")
    assert main(
        [
            "init",
            str(tmp_path / "r"),
            "--target",
            str(target),
            "--name",
            "d",
            "--variants",
            str(variant),
        ]
    ) == 0
    data = yaml.safe_load((tmp_path / "r" / "run.yaml").read_text())
    assert data["variants"] == [str(variant)]


def test_slurm_backend_dry_run_writes_scripts(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    from orthobinder.engines import registry

    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Adapter())
    assert main(
        [
            "rescore",
            str(run_dir),
            "--model",
            "boltz2",
            "--top",
            "1",
            "--backend",
            "slurm",
            "--slurm-partition",
            "normal",
            "--slurm-time",
            "00:20:00",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "wrote 1 batch script(s)" in out
    assert "nothing was submitted" in out
    scripts = sorted((run_dir / "slurm").glob("*.sbatch"))
    assert len(scripts) == 1
    text = scripts[0].read_text()
    assert "#SBATCH --partition=normal" in text
    assert "#SBATCH --time=00:20:00" in text
    # SLURM owns the devices, so the plan must not pin one.
    assert "CUDA_VISIBLE_DEVICES" not in text


def test_slurm_backend_execute_submits(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    from orthobinder.engines import registry
    from orthobinder.scheduler import slurm

    class _Result:
        returncode = 0
        stdout = "987;cluster"
        stderr = ""

    monkeypatch.setattr(slurm.subprocess, "run", lambda *a, **k: _Result())
    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Adapter())
    assert main(
        ["rescore", str(run_dir), "--model", "boltz2", "--top", "1", "--backend", "slurm", "--execute"]
    ) == 0
    assert "submitted" in capsys.readouterr().out


def test_slurm_options_come_from_run_yaml(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    import yaml

    from orthobinder.engines import registry

    data = yaml.safe_load((run_dir / "run.yaml").read_text())
    data["slurm"] = {"partition": "debug", "time": "00:05:00", "gpus_per_job": 2}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    table = _designs(run_dir, tmp_path)
    table.to_csv(run_dir / "tables" / "designs.csv")
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Adapter())
    assert main(["rescore", str(run_dir), "--model", "boltz2", "--top", "1", "--backend", "slurm"]) == 0
    script = sorted((run_dir / "slurm").glob("*.sbatch"))[0].read_text()
    assert "#SBATCH --partition=debug" in script
    assert "#SBATCH --gres=gpu:2" in script


def test_sequence_plans_one_job_per_backbone(run_dir: Path, tmp_path: Path, monkeypatch, capsys):
    from orthobinder.engines import registry

    backbones = run_dir / "design" / "rfdiffusion1" / "shard0"
    backbones.mkdir(parents=True)
    (backbones / "des_0.pdb").write_text("ATOM\n")
    (backbones / "des_1.pdb").write_text("ATOM\n")
    # Trajectory files are intermediate output and must be skipped.
    (backbones / "des_0_Xt-1_traj.pdb").write_text("ATOM\n")

    adapter = _Adapter()
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: adapter)
    assert main(
        [
            "sequence",
            str(run_dir),
            "--backbones",
            str(backbones),
            "--num-seqs",
            "4",
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "2 backbone(s)" in out
    assert "nothing was started" in out
    assert [r.backbone_pdb.name for r in adapter.requests] == ["des_0.pdb", "des_1.pdb"]
    assert adapter.requests[0].num_seqs == 4
    # Absolute, because a job runs with its own working directory.
    assert all(r.backbone_pdb.is_absolute() for r in adapter.requests)
    # One output directory per backbone: sharing one would make two jobs
    # overwrite each other, and the scheduler refuses that plan.
    assert len({str(r.workdir) for r in adapter.requests}) == 2
    assert (run_dir / "design" / "proteinmpnn" / "jobs.json").exists()


def test_sequence_without_backbones_stops(run_dir: Path, tmp_path: Path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["sequence", str(run_dir), "--backbones", str(empty)]) == 1
    assert "no backbone structures" in capsys.readouterr().out
