"""Tests for design planning. Nothing here ever starts an engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orthobinder.engines.base import DesignRecord, Job
from orthobinder.pipeline.design import build_request, plan_design, plan_sequencing, request_types
from orthobinder.run import Hotspot, Run, RunConfig


@pytest.fixture()
def run(tmp_path: Path) -> Run:
    run = Run.create(
        tmp_path / "run",
        RunConfig(
            name="demo",
            target_pdb="target.pdb",
            target_chains=["A"],
            binder_lengths=[65, 100],
            hotspots=[Hotspot("A", 19)],
            seeds=[7],
        ),
    )
    facts = {
        "chains": ["A"],
        "n_residues": 4,
        "chain_ranges": {"A": [18, 21]},
        "sequences": {"A": "AAAA"},
    }
    (run.target_dir / "target.json").write_text(json.dumps(facts), encoding="utf-8")
    return run


class _StubAdapter:
    def __init__(self):
        self.requests = []

    def plan(self, request):
        self.requests.append(request)
        return [
            Job(
                engine="stub",
                workdir=request.workdir,
                argv=("true",),
                name="job0",
            )
        ]

    def parse(self, job):
        return [DesignRecord(design_id="d1", engine="stub")]


def test_request_types_cover_every_generator(run):
    from orthobinder.engines import registry

    types = request_types()
    generators = {spec.name for spec in registry.list_engines() if spec.role != "rescorer"}
    assert generators <= set(types)


def test_build_request_carries_the_run_configuration(run):
    request = build_request(run, "rfdiffusion1", num_designs=12, gpus=["1"])
    assert request.num_designs == 12
    assert request.target_chains == ("A",)
    assert request.binder_lengths == (65, 100)
    assert request.seed == 7
    assert request.gpus == ("1",)
    assert request.hotspots[0].resnum == 19
    # The contig must use the real numbering recorded by prep.
    assert request.chain_ranges == {"A": (18, 21)}


def test_build_request_maps_rfd4_length_range(run):
    request = build_request(run, "rfd4")
    assert request.binder_length_range == (65, 100)
    assert request.chain_ranges == {"A": (18, 21)}


def test_build_request_rejects_an_unknown_option(run):
    with pytest.raises(ValueError, match="unknown option"):
        build_request(run, "rfdiffusion1", extra={"not_a_field": 1})


def test_build_request_refuses_the_sequencer(run):
    with pytest.raises(ValueError, match="plan_sequencing"):
        build_request(run, "proteinmpnn")


def test_plan_design_uses_the_adapter_without_running_it(run, monkeypatch):
    from orthobinder.engines import registry

    stub = _StubAdapter()
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: stub)
    jobs = plan_design(run, "rfdiffusion1", num_designs=5)
    assert len(jobs) == 1
    assert stub.requests[0].num_designs == 5


def test_plan_sequencing_makes_one_request_per_backbone(run, monkeypatch):
    from orthobinder.engines import registry

    stub = _StubAdapter()
    monkeypatch.setattr(registry, "get_engine", lambda name, env=None: stub)
    jobs = plan_sequencing(run, ["a.pdb", "b.pdb"], num_seqs=8)
    assert len(jobs) == 2
    assert [r.backbone_pdb.name for r in stub.requests] == ["a.pdb", "b.pdb"]
    assert stub.requests[0].num_seqs == 8


def test_plan_sequencing_needs_backbones(run):
    with pytest.raises(ValueError, match="no backbones"):
        plan_sequencing(run, [])


def test_bindcraft2_project_folder_is_left_to_the_adapter(run):
    request = build_request(run, "bindcraft2")
    # The adapter defaults it to <shard>/campaign; a folder outside the shard
    # would make the campaign tables unfindable at parse time.
    assert request.project_folder is None
    assert request.campaign_name == "demo"
