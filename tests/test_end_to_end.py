"""End-to-end golden path: one synthetic run through every stage.

Each stage is tested on its own elsewhere. This test exists because the bugs
that actually bit were *between* stages: a relative path that only breaks
when a job runs in its own directory, a table that gets overwritten by an
empty merge, a design key that comes back with an adapter suffix. None of
those show up in a unit test of a single stage.

No GPU, no network, no engine: the two adapters are stubs and the structures
are synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("biotite")

from orthobinder.core.table import DesignsTable
from orthobinder.engines.base import DesignRecord, Job
from orthobinder.pipeline.collect import collect_run
from orthobinder.pipeline.export import export
from orthobinder.pipeline.jobs import save_jobs
from orthobinder.pipeline.prep import prepare
from orthobinder.pipeline.rank import RankingPolicy, rank
from orthobinder.pipeline.rescore import collect_rescore
from orthobinder.pipeline.score import score_run
from orthobinder.run import Hotspot, Run, RunConfig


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


def _write_target(path: Path) -> Path:
    lines: list[str] = []
    serial = 1
    for index in range(1, 5):
        lines += _residue(serial, "ALA", "A", 17 + index, 3.8 * (index - 1))
        serial += 5
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_complex(path: Path) -> Path:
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


class _Generator:
    def __init__(self, structure: Path):
        self.structure = structure

    def parse(self, job: Job) -> list[DesignRecord]:
        return [
            DesignRecord(
                design_id="d1",
                engine="stub-generator",
                sequence="ACD",
                structure_path=self.structure,
                target_chains=("A",),
                binder_chains=("B",),
                self_metrics={"Model": 1, "Length": 3, "i_pTM": 0.82, "pLDDT": 88.0},
            )
        ]


class _Rescorer:
    def __init__(self, name: str):
        self.name = name

    def parse(self, job: Job) -> list[DesignRecord]:
        # The adapter echoes our key back with its own suffix, as Boltz does.
        return [
            DesignRecord(
                design_id=f"{self.name}_model1",
                engine="stub-rescorer",
                sequence=None,
                self_metrics={"boltz_iptm": 0.91},
            )
        ]


def test_golden_path(tmp_path: Path, monkeypatch):
    from orthobinder.engines import registry

    target = _write_target(tmp_path / "target.pdb")
    complex_path = _write_complex(tmp_path / "design.pdb")

    run = Run.create(
        tmp_path / "run",
        RunConfig(
            name="golden",
            target_pdb=str(target),
            target_chains=["A"],
            binder_chains=["B"],
            hotspots=[Hotspot("A", 19)],
            generators=["stub-generator"],
            rescorers=["boltz2"],
            seeds=[1],
        ),
    )

    # 1. prep
    prep = prepare(run)
    assert prep.chains == ["A"]
    facts = json.loads((run.target_dir / "target.json").read_text())
    assert facts["chain_ranges"]["A"] == [18, 21]

    # 2. design output exists, so collect it
    generator_dir = run.engine_dir("stub-generator")
    save_jobs(generator_dir, [Job(engine="stub-generator", workdir=generator_dir, argv=("true",))])
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Generator(complex_path))
    collected = collect_run(run)
    assert collected.per_engine["stub-generator"] == 1
    table = collected.table
    assert len(table) == 1
    assert table.rows[0]["Sequence"] == "ACD"
    table.to_csv(run.designs_table)

    # 3. independent rescoring, with a PAE matrix the collector can score
    rescore_dir = run.engine_dir("boltz2", kind="rescore")
    save_jobs(rescore_dir, [Job(engine="boltz2", workdir=rescore_dir, argv=("true",))])
    pae = np.full((7, 7), 2.0)
    pae[:4, :4] = 1.0
    pae[4:, 4:] = 1.0
    np.savez(rescore_dir / "pae_d1_model1.npz", pae=pae)
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Rescorer("d1"))
    rescored = collect_rescore(run, "boltz2", table=table)
    table = rescored.table
    assert rescored.n_merged == 1
    row = table.rows[0]
    # The key came back with an adapter suffix and still resolved to d1/model 1.
    assert row["Design"] == "d1"
    assert row["ipsae_min_worst"] is not None
    assert row["boltz_iptm_worst"] == pytest.approx(0.91)

    # 4. model-free geometry
    scored = score_run(run, table)
    table = scored.table
    assert scored.n_scored == 1
    assert table.rows[0]["interface_area"] > 0
    assert table.rows[0]["missing_pdb"] is False
    table.to_csv(run.designs_table)

    # 5. rank: independent evidence exists, so the default policy accepts it
    ranked = rank(table, RankingPolicy(top=5), base_dir=run.root)
    assert [r["Rank"] for r in ranked.rows] == [1]
    assert ranked.rows[0]["composite_score"] is not None

    # 6. export
    result = export(run, ranked, RankingPolicy(top=5))
    assert result.fasta is not None and result.fasta.exists()
    assert ">1_d1" in result.fasta.read_text()
    assert len(result.structures) == 1
    config = json.loads(result.config_json.read_text())
    assert "ipsae_min_worst" in config["provenance"]["rescorer"]
    assert config["n_designs"] == 1


def test_golden_path_refuses_to_rank_without_rescoring(tmp_path: Path, monkeypatch):
    from orthobinder.engines import registry

    target = _write_target(tmp_path / "target.pdb")
    complex_path = _write_complex(tmp_path / "design.pdb")
    run = Run.create(
        tmp_path / "run",
        RunConfig(
            name="golden",
            target_pdb=str(target),
            generators=["stub-generator"],
        ),
    )
    prepare(run)
    generator_dir = run.engine_dir("stub-generator")
    save_jobs(generator_dir, [Job(engine="stub-generator", workdir=generator_dir, argv=("true",))])
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: _Generator(complex_path))
    table = collect_run(run).table

    with pytest.raises(ValueError, match="refusing to rank"):
        rank(table)


def test_a_failed_merge_leaves_the_table_intact(tmp_path: Path):
    target = _write_target(tmp_path / "target.pdb")
    run = Run.create(
        tmp_path / "run",
        RunConfig(name="golden", target_pdb=str(target), rescorers=["boltz2"]),
    )
    prepare(run)
    table = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "Sequence": "ACD"}])
    table.to_csv(run.designs_table)

    result = collect_rescore(run, "boltz2", table=table)
    assert result.n_merged == 0
    assert len(result.table) == 1
    # And the file on disk still has the design.
    assert len(DesignsTable.from_csv(run.designs_table)) == 1
