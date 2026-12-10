"""Stage 1b: plan design jobs.

Planning builds input files and command lines and writes them next to where
the engine will write its output. It never starts anything: execution is a
separate, explicit step.

Each engine has its own request type, because the engines genuinely differ
(a contig map, a campaign JSON, a settings file). The mapping from a run to
those requests lives here, in one place, so that adding an engine means adding
one entry rather than teaching every stage about it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from orthobinder.engines.base import DesignRequest, Hotspot, Job
from orthobinder.pipeline.prep import load_target_facts
from orthobinder.run import Run


def request_types() -> dict[str, type[DesignRequest]]:
    """Canonical engine name to request class. Imported lazily."""
    from orthobinder.engines.bindcraft2 import BindCraft2Request
    from orthobinder.engines.bindcraft_v1 import BindCraftRequest
    from orthobinder.engines.boltz2 import Boltz2Request
    from orthobinder.engines.esmfold2 import ESMFold2Request
    from orthobinder.engines.proteinmpnn import ProteinMPNNRequest
    from orthobinder.engines.rfd4 import RFD4Request
    from orthobinder.engines.rfdiffusion1 import RFdiffusion1Request

    return {
        "bindcraft-v1": BindCraftRequest,
        "bindcraft2": BindCraft2Request,
        "rfdiffusion1": RFdiffusion1Request,
        "rfd4-proteina": RFD4Request,
        "proteinmpnn": ProteinMPNNRequest,
        "boltz2": Boltz2Request,
        "esmfold2": ESMFold2Request,
    }


def _common(run: Run, engine: str, num_designs: int, gpus: Sequence[str]) -> dict[str, Any]:
    return {
        "workdir": run.engine_dir(engine),
        "target_pdb": run.target_dir / "target.pdb",
        "target_name": run.config.name,
        "target_chains": tuple(run.config.target_chains),
        "hotspots": tuple(Hotspot(h.chain, h.resnum) for h in run.config.hotspots),
        "binder_lengths": tuple(run.config.binder_lengths),
        "num_designs": num_designs,
        "seed": run.config.seeds[0] if run.config.seeds else None,
        "gpus": tuple(str(g) for g in gpus),
    }


def build_request(
    run: Run,
    engine: str,
    *,
    num_designs: int = 20,
    gpus: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> DesignRequest:
    """Build the request for one generator from the run configuration.

    ``extra`` carries engine-specific overrides; unknown keys are rejected,
    because a silently ignored option is how a campaign ends up designing the
    wrong thing.
    """
    from orthobinder.engines import registry

    canonical = registry.ALIASES.get(engine, engine)
    types = request_types()
    if canonical not in types:
        raise KeyError(f"no request type for engine {engine!r}")
    request_cls = types[canonical]
    known = set(request_cls.__dataclass_fields__)
    options = dict(extra or {})
    unknown = sorted(set(options) - known)
    if unknown:
        raise ValueError(f"unknown option(s) for {canonical}: {unknown}")

    common = _common(run, canonical, num_designs, gpus)
    facts = load_target_facts(run)
    ranges = {chain: tuple(rng) for chain, rng in facts.get("chain_ranges", {}).items()}
    lengths = tuple(run.config.binder_lengths) or (65, 100)

    if canonical == "rfdiffusion1":
        common["chain_ranges"] = ranges
    elif canonical == "rfd4-proteina":
        common["chain_ranges"] = ranges
        options.setdefault("key", run.config.name)
        options.setdefault("binder_length_range", (min(lengths), max(lengths)))
    elif canonical == "bindcraft-v1":
        binder_chains = tuple(run.config.binder_chains)
        if binder_chains:
            options.setdefault("binder_name", binder_chains[0])
    elif canonical == "bindcraft2":
        options.setdefault("campaign_name", run.config.name)
        # project_folder is deliberately left to the adapter: the campaign has
        # to live inside the shard directory, or its tables cannot be found
        # afterwards, and a shard directory only exists once a job is planned.
    elif canonical == "proteinmpnn":
        raise ValueError(
            "proteinmpnn sequences an existing backbone; use plan_sequencing()"
        )

    return request_cls(**common, **options)


def plan_design(
    run: Run,
    engine: str,
    *,
    num_designs: int = 20,
    gpus: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> list[Job]:
    """Plan the jobs of one generator. Nothing is executed."""
    from orthobinder.engines import registry

    adapter = registry.get_engine(engine)
    request = build_request(run, engine, num_designs=num_designs, gpus=gpus, extra=extra)
    return adapter.plan(request)


def plan_sequencing(
    run: Run,
    backbones: Sequence[str | Path],
    *,
    engine: str = "proteinmpnn",
    num_seqs: int = 20,
    gpus: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> list[Job]:
    """Plan sequence design for backbones from a backbone-only engine."""
    from orthobinder.engines import registry

    if not backbones:
        raise ValueError("no backbones to sequence")
    canonical = registry.ALIASES.get(engine, engine)
    request_cls = request_types()[canonical]
    adapter = registry.get_engine(engine)
    jobs: list[Job] = []
    for backbone in backbones:
        path = Path(backbone).resolve()
        common = _common(run, canonical, num_seqs, gpus)
        # One output directory per backbone. Two jobs writing into the same
        # directory overwrite each other, and the scheduler refuses such a plan.
        common["workdir"] = run.engine_dir(canonical) / path.stem
        # Absolute: the job runs with its own working directory.
        common["backbone_pdb"] = path
        common["num_seqs"] = num_seqs
        request = request_cls(**common, **dict(extra or {}))
        jobs.extend(adapter.plan(request))
    return jobs
