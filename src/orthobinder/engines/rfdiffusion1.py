"""RFdiffusion1: diffusion binder generation.  Backbone only.

RFdiffusion is driven by hydra overrides.  The command line this adapter
builds is:

    bash <root>/run.sh design --config a100 --mode fast \
        inference.input_pdb=<target.pdb> \
        contigmap.contigs=[A18-132/0 65-65] \
        ppi.hotspot_res=[A19,A20] \
        inference.output_prefix=<shard>/des \
        inference.num_designs=20 \
        inference.design_startnum=0 \
        inference.deterministic=False

with CUDA_VISIBLE_DEVICES set to the shard's GPU, PATH prefixed with the
environment's bin directory (run.sh installs or checks the optimisation
package with whatever python is on PATH, and picks up conda base otherwise),
and WEIGHTS pointing at the checkpoint directory.

Quirks encoded here, because each of them cost the reference team real time:

* **The contig must use real residue ranges.**  A contig of A1-N is wrong
  whenever the target's residues do not start at 1, and RFdiffusion fails
  with "AssertionError: ('A', 1) is not in pdb file!".  The contig is built
  from the actual chain ranges, and the adapter validates them against the
  target structure before building anything.

* **Hotspots are chain qualified.**  The override takes A19, not 19.  A
  hotspot without a chain is qualified with the first target chain.

* **The output has no sequence.**  RFdiffusion writes N/CA/C/O only, so a
  design it produces is not a design, it is a backbone.  It needs a
  sequencer pass (ProteinMPNN) before it can be rescored, and the parse
  method reports sequence=None so nothing downstream mistakes a backbone for
  a finished design.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .base import (
    Capabilities,
    CheckReport,
    DesignRecord,
    DesignRequest,
    EngineConfig,
    EngineSpec,
    Job,
    read_pdb_chain_residues,
)

__all__ = [
    "ENV_PREFIX",
    "SPEC",
    "RFdiffusion1Request",
    "RFdiffusion1Adapter",
    "build_contig",
]

ENV_PREFIX = "ORTHOBINDER_RFDIFFUSION1"

SPEC = EngineSpec(
    name="rfdiffusion1",
    role="generator",
    capabilities=Capabilities(
        yields_backbone=True,
        yields_sequence=False,
        supports_multichain_target=True,
        needs_msa=False,
        gpu_required=True,
    ),
    upstream_url="https://github.com/RosettaCommons/RFdiffusion",
    licence="BSD-3-Clause",
    citation="Watson et al., De novo design of protein structure and function "
    "with RFdiffusion (2023)",
)


@dataclass(frozen=True)
class RFdiffusion1Request(DesignRequest):
    """An RFdiffusion1 request."""

    chain_ranges: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    config_name: str = "a100"
    mode: str = "fast"
    design_startnum: int = 0
    deterministic: bool = False


class RFdiffusion1Adapter:
    """Adapter for RFdiffusion1."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether RFdiffusion1 could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

        run_sh = self._run_sh()
        if run_sh is None:
            missing.append("root")
        else:
            found["run.sh"] = str(run_sh)
            if not run_sh.exists():
                missing.append(f"run.sh (missing: {run_sh})")

        python = self.config.python
        if python is None:
            missing.append("python")
        else:
            found["python"] = str(python)
            if not Path(python).exists():
                missing.append(f"python (missing: {python})")

        if self.config.weights is None:
            missing.append("weights")
        else:
            found["weights"] = str(self.config.weights)
            if not Path(self.config.weights).exists():
                missing.append(f"weights (missing: {self.config.weights})")

        return CheckReport(
            ok=not missing,
            missing=tuple(missing),
            found=found,
            notes=(
                "Both checkpoints are required: Base_ckpt.pt and "
                "Complex_base_ckpt.pt. Missing one fails in load_checkpoint.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: RFdiffusion1Request) -> list[Job]:
        """Build one job per (GPU, binder length)."""
        run_sh = self._run_sh()
        if run_sh is None:
            raise ValueError(
                "RFdiffusion1 is not configured: set ORTHOBINDER_RFDIFFUSION1_ROOT "
                "to the kit directory that contains run.sh"
            )
        if request.target_pdb is None:
            raise ValueError("RFdiffusion1 needs a target structure")
        if not request.chain_ranges:
            raise ValueError(
                "RFdiffusion1 needs the real chain ranges of the target "
                "(chain_ranges). A contig built as A1-N fails with "
                "'AssertionError: (\'A\', 1) is not in pdb file!' when the "
                "target's residues do not start at 1."
            )
        self._validate_ranges(request)

        gpus = request.gpus or (None,)
        lengths = request.binder_lengths or (0,)
        jobs: list[Job] = []
        for gpu in gpus:
            for length in lengths:
                if gpu is None:
                    shard_name = f"len{length}"
                else:
                    shard_name = f"gpu{gpu}_len{length}"
                shard_dir = Path(request.workdir) / shard_name
                shard_dir.mkdir(parents=True, exist_ok=True)

                overrides = [
                    f"inference.input_pdb={request.target_pdb}",
                    f"contigmap.contigs={build_contig(request.chain_ranges, length)}",
                ]
                hotspot_arg = self._hotspot_override(request)
                if hotspot_arg:
                    overrides.append(hotspot_arg)
                overrides += [
                    f"inference.output_prefix={shard_dir / 'des'}",
                    f"inference.num_designs={int(request.num_designs)}",
                    f"inference.design_startnum={int(request.design_startnum)}",
                    f"inference.deterministic={'True' if request.deterministic else 'False'}",
                ]

                argv = (
                    "bash",
                    str(run_sh),
                    "design",
                    "--config",
                    request.config_name,
                    "--mode",
                    request.mode,
                    *overrides,
                )
                log_dir = Path(request.workdir) / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                jobs.append(
                    Job(
                        engine=SPEC.name,
                        workdir=shard_dir,
                        argv=argv,
                        env=self._env_for(request, gpu),
                        gpu=gpu,
                        log_path=log_dir / f"{shard_name}.log",
                        name=shard_name,
                        shard=shard_name,
                    )
                )
        return jobs

    def _hotspot_override(self, request: RFdiffusion1Request) -> str | None:
        """Chain-qualified hotspot override, or None when there are no hotspots."""
        if not request.hotspots:
            return None
        default_chain = request.target_chains[0] if request.target_chains else None
        rendered = ",".join(h.qualified(default_chain) for h in request.hotspots)
        return f"ppi.hotspot_res=[{rendered}]"

    def _rfd_root(self) -> str | None:
        """The RFdiffusion checkout that run.sh resolves against.

        run.sh takes RFD_ROOT from the environment, so a plan that omits it
        fails at the first probe. An explicit RFD_ROOT wins; otherwise a kit
        that carries exactly one stock checkout is unambiguous.
        """
        explicit = os.environ.get("RFD_ROOT")
        if explicit:
            return explicit
        if self.config.root is None:
            return None
        stock = Path(self.config.root) / "stock"
        if not stock.is_dir():
            return None
        candidates = sorted(p for p in stock.iterdir() if p.is_dir())
        return str(candidates[0]) if len(candidates) == 1 else None

    def _env_for(self, request: RFdiffusion1Request, gpu: str | None) -> dict[str, str]:
        env: dict[str, str] = {}
        python = self.config.python
        if python is not None:
            # run.sh installs or checks the optimisation package with the
            # python on PATH; without this it lands on conda base.
            env["PATH"] = f"{Path(python).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        if self.config.weights is not None:
            env["WEIGHTS"] = str(self.config.weights)
        rfd_root = self._rfd_root()
        if rfd_root is not None:
            env["RFD_ROOT"] = rfd_root
        # Determinism is a hydra override in the argv, never an environment
        # variable: setting it in both places contradicts itself, and which one
        # wins is not something a caller should have to guess. The request seed
        # is deliberately not used here - RFdiffusion is controlled by
        # inference.deterministic and inference.design_startnum.
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        return env

    def _validate_ranges(self, request: RFdiffusion1Request) -> None:
        """Check the contig ranges against the target structure's numbering."""
        if request.target_pdb is None:
            return
        path = Path(request.target_pdb)
        if path.suffix.lower() not in (".pdb", ".ent"):
            return
        residues = read_pdb_chain_residues(path)
        if not residues:
            return
        problems: list[str] = []
        for chain, (start, _end) in request.chain_ranges.items():
            present = residues.get(chain)
            if present and start not in present:
                problems.append(
                    f"{chain}{start} (chain {chain} starts at {min(present)})"
                )
        if problems:
            raise ValueError(
                f"RFdiffusion1: contig range(s) {', '.join(problems)} are not in "
                f"{path}. The contig must use the target's real residue "
                "numbering."
            )

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the generated backbones.

        Trajectory files (des_0_p0_traj.pdb and friends) are excluded: they
        are intermediate frames, not designs.  Sequence is None because
        RFdiffusion writes backbone atoms only.
        """
        records: list[DesignRecord] = []
        for pdb in sorted(Path(job.workdir).rglob("des_*.pdb")):
            if "traj" in pdb.name:
                continue
            records.append(
                DesignRecord(
                    design_id=pdb.stem,
                    engine=SPEC.name,
                    sequence=None,
                    structure_path=pdb,
                    target_chains=(),
                    binder_chains=(),
                    self_metrics={"backbone_only": True},
                )
            )
        return records

    def _run_sh(self) -> Path | None:
        if self.config.root is None:
            return None
        return Path(self.config.root) / "run.sh"


def build_contig(
    chain_ranges: Mapping[str, tuple[int, int]],
    binder_length: int,
) -> str:
    """Build the RFdiffusion contig string.

    One segment per target chain (with a chain break "/0" after each), then
    the binder segment of the requested length.  The target segments use the
    real residue numbering of the structure.
    """
    segments: list[str] = []
    for chain, (start, end) in chain_ranges.items():
        segments.append(f"{chain}{int(start)}-{int(end)}/0")
    if binder_length:
        segments.append(f"{int(binder_length)}-{int(binder_length)}")
    return "[" + " ".join(segments) + "]"
