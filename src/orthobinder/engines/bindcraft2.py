"""BindCraft2 (PacesaLab): campaign-based binder design.

BindCraft2 takes one campaign JSON file and writes a campaign folder with a
stage directory per phase (1_Trajectories, 2_Refolded, 3_Ranked).

The command line this adapter builds is:

    [taskset -c <cpus>] <bindcraft> design <campaign.json>

with CUDA_VISIBLE_DEVICES set to the shard's GPU.  taskset is optional but
recommended: XLA builds a CPU thread pool from the number of visible cores
(392 threads on a 128-core host) and the cgroup pids limit is nearly
exhausted, so pthread_create fails with EAGAIN and the run dies at startup.

Quirks encoded here, because each of them cost the reference team real time:

* **forced_targeting must be false.**  With it on, every trajectory collapses
  during the harden stage: i_pTM is 0.79-0.85 after annealing but drops to
  0.10-0.23 once the wild-type target side chains are restored.  The
  upstream shipped example behaves the same way.  Whole-protein perception is
  enforced by the contact-fraction filters instead, so the adapter forces
  forced_targeting to False and refuses a campaign that asks for True.

* **binder_lengths must be an explicit list.**  Upstream accepts a
  [min, max] range, but on this host a campaign once parsed the range into an
  empty list and died with "Binder length must be positive".  Listing the
  lengths explicitly avoids that branch entirely.

* **The confidence gates are relaxed.**  Upstream's defaults (i_pTM >= 0.7,
  i_pAE <= 0.35, ...) reject the large majority of trajectories on the binder
  pLDDT gate even when the interface itself is fine.  Since an independent
  rescoring pass decides what survives, these gates only cost compute, so
  the adapter writes relaxed values.

* **Hotspots are structure-file residue numbers.**  They refer to the
  numbering of the target structure that is handed to BindCraft2, so a
  target whose residues were renumbered upstream must be renumbered *before*
  the hotspots are written.  The adapter validates every hotspot against the
  target file and refuses to build a campaign whose hotspots do not exist.

* **The candidate pool is the whole Refolded table.**  Every MPNN candidate
  is kept, including the ones BindCraft2 rejected.  Its acceptance test
  re-folds the design under a template, which is not the evaluation setting.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    "RELAXED_GATES",
    "SITE_RULES",
    "SPEC",
    "BindCraft2Request",
    "BindCraft2Adapter",
]

ENV_PREFIX = "ORTHOBINDER_BINDCRAFT2"

SPEC = EngineSpec(
    name="bindcraft2",
    role="generator",
    capabilities=Capabilities(
        yields_backbone=True,
        yields_sequence=True,
        supports_multichain_target=True,
        needs_msa=False,
        gpu_required=True,
    ),
    upstream_url="https://github.com/PacesaLab/BindCraft2",
    licence="Apache-2.0",
    citation="PacesaLab BindCraft2 (2025)",
)

#: Confidence gates, relaxed: the independent rescoring pass decides what
#: survives, so these only decide how much compute is spent.
RELAXED_GATES: dict[str, float] = {
    "min_plddt_screen": 0.50,
    "min_plddt_refine": 0.50,
    "min_plddt_anneal": 0.50,
    "min_plddt_harden": 0.50,
    "min_plddt_final": 0.50,
    "min_iptm_anneal": 0.40,
    "min_iptm_harden": 0.40,
    "min_iptm_mutate": 0.40,
    "min_iptm_final": 0.40,
    "max_ipae_final": 0.90,
    "min_monomer_plddt_final": 0.50,
    "min_ptm_final": 0.40,
}

#: Site rules: touch the hotspot, do not touch the rest of the epitope, do
#: not touch the coldspots.  This is what replaces forced_targeting.
SITE_RULES: dict[str, Any] = {
    "forced_targeting": False,
    "min_hotspot_contact_final": 0.50,
    "max_off_epitope_contact_final": 0.30,
    "max_coldspot_contact_final": 0.05,
    "min_epitope_residues_contacted_final": 3,
}

#: BindCraft2 column -> the name this package uses for it.
COLUMN_MAP: dict[str, str] = {
    "Binder_Sequence": "Sequence",
    "Binder_pLDDT": "plddt",
    "pLDDT": "plddt",
    "pTM": "ptm",
    "i_pTM": "iptm",
    "i_pAE": "ipae",
    "i_pLDDT": "iplddt",
    "ss_pLDDT": "ss_plddt",
    "Binder_RMSD": "binder_rmsd",
    "PAE_Interface_Residues": "interface_pae",
    "Shape_Complementarity": "shape_complementarity",
    "Interface_Area": "interface_area",
    "Binder_Energy_Score": "binder_energy",
    "Surface_Hydrophobicity": "surface_hydrophobicity",
    "Hotspot_Contact_Fraction": "hotspot_fraction",
    "Coldspot_Contact_Fraction": "coldspot_fraction",
    "Unrelaxed_Clashes": "clashes",
}

#: The three stage tables, in the order they are searched.
REFOLDED_TABLE = ("2_Refolded", "!_Refolded.csv")
RANKED_TABLE = ("3_Ranked", "!_Ranked.csv")
TRAJECTORY_TABLE = ("1_Trajectories", "!_Trajectories.csv")

_SUFFIX = re.compile(r"_(candidate\d+|seq\d+)$")


@dataclass(frozen=True)
class BindCraft2Request(DesignRequest):
    """A BindCraft2 campaign request."""

    campaign_name: str = "campaign"
    coldspots: tuple[str, ...] = ()
    max_trajectories: int = 120
    number_of_final_designs: int = 40
    design_models: tuple[str, ...] = (
        "model_1_multimer_v3",
        "model_2_multimer_v3",
        "model_3_multimer_v3",
    )
    validation_model: str = "multimer"
    validation_models: tuple[str, ...] = (
        "model_4_multimer_v3",
        "model_5_multimer_v3",
    )
    design_workers: int = 2
    sequence_candidates: int = 10
    enough_passing_sequences: int = 1
    kept_sequences: int = 3
    cpu_affinity: str | None = None
    project_folder: Path | None = None
    campaign_overrides: Mapping[str, Any] = field(default_factory=dict)


class BindCraft2Adapter:
    """Adapter for BindCraft2."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether BindCraft2 could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

        binary = self.config.binary
        if binary is None:
            missing.append("binary")
        else:
            found["binary"] = str(binary)
            if not Path(binary).exists():
                missing.append(f"binary (missing: {binary})")

        if self.config.root is None:
            missing.append("root")
        else:
            found["root"] = str(self.config.root)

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
                "BindCraft2 needs jax 0.5.3 and cuDNN 9.5; newer releases are "
                "manylinux_2_28 wheels that a glibc 2.17 host cannot load.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: BindCraft2Request) -> list[Job]:
        """Write the campaign JSON and build one job per GPU.

        The campaign JSON is identical for every shard; only the GPU and the
        project folder differ, so one campaign per shard is written to keep
        each card in its own folder.
        """
        if not self.config.binary:
            raise ValueError(
                "BindCraft2 is not configured: set ORTHOBINDER_BINDCRAFT2_BIN to "
                "the bindcraft console script"
            )
        if request.target_pdb is None:
            raise ValueError("BindCraft2 needs a target structure")
        self._validate_hotspots(request)

        gpus = request.gpus or (None,)
        jobs: list[Job] = []
        for gpu in gpus:
            shard_name = f"gpu{gpu}" if gpu is not None else "cpu"
            shard_dir = Path(request.workdir) / shard_name
            shard_dir.mkdir(parents=True, exist_ok=True)
            project = request.project_folder
            if project is None:
                project = shard_dir / "campaign"
            elif not str(Path(project).resolve()).startswith(str(shard_dir.resolve())):
                # The parse step finds the campaign tables by walking the job
                # directory, so the campaign has to live inside it.
                raise ValueError(
                    f"BindCraft2: the project folder {project} is outside the "
                    f"shard directory {shard_dir}; the campaign tables could "
                    "not be found afterwards"
                )
            campaign_path = shard_dir / f"{request.campaign_name}.json"
            campaign_path.write_text(
                json.dumps(self._campaign_for(request, project), indent=2) + "\n",
                encoding="utf-8",
            )
            argv: list[str] = []
            if request.cpu_affinity:
                argv += ["taskset", "-c", request.cpu_affinity]
            argv += [str(self.config.binary), "design", str(campaign_path)]
            log_dir = Path(request.workdir) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            jobs.append(
                Job(
                    engine=SPEC.name,
                    workdir=shard_dir,
                    argv=tuple(argv),
                    env={} if gpu is None else {"CUDA_VISIBLE_DEVICES": gpu},
                    gpu=gpu,
                    log_path=log_dir / f"{shard_name}.log",
                    name=shard_name,
                    shard=shard_name,
                    target_chains=tuple(request.target_chains),
                )
            )
        return jobs

    def _campaign_for(self, request: BindCraft2Request, project: Path) -> dict[str, Any]:
        """Build the campaign mapping."""
        lengths = sorted(set(int(x) for x in request.binder_lengths))
        if not lengths:
            raise ValueError(
                "BindCraft2 needs an explicit binder_lengths list; upstream "
                "once parsed a [min, max] range into an empty list and died "
                "with 'Binder length must be positive'"
            )

        hotspots = ",".join(
            h.qualified(request.target_chains[0] if request.target_chains else None)
            for h in request.hotspots
        )
        campaign: dict[str, Any] = {
            "campaign_name": request.campaign_name,
            "project_folder": str(project),
            "modality": "binder",
            "targets": [
                {
                    "name": request.target_name or "target",
                    "target_path": str(request.target_pdb),
                    "chains": ",".join(request.target_chains),
                    "hotspots": hotspots,
                    "coldspots": ",".join(request.coldspots),
                }
            ],
            # An explicit list, never a range: see the module docstring.
            "binder_lengths": lengths,
            "number_of_final_designs": int(request.number_of_final_designs),
            "max_trajectories": int(request.max_trajectories),
            "design_models": list(request.design_models),
            "validation_model": request.validation_model,
            "validation_models": list(request.validation_models),
            "design_workers": int(request.design_workers),
            "sequence_candidates": int(request.sequence_candidates),
            "enough_passing_sequences": int(request.enough_passing_sequences),
            "kept_sequences": int(request.kept_sequences),
            # Reproducible, and so that autotuning cannot move our hotspots.
            "autotune": False,
            "desperation": False,
            "aa_bias": {"C": 0},
        }
        campaign.update(RELAXED_GATES)
        campaign.update(SITE_RULES)
        if request.seed is not None:
            campaign["campaign_seed"] = int(request.seed)
        campaign.update(request.campaign_overrides)

        if campaign.get("forced_targeting"):
            raise ValueError(
                "BindCraft2: forced_targeting must be false. With it on every "
                "trajectory collapses during harden (i_pTM 0.79-0.85 -> "
                "0.10-0.23); the contact-fraction filters enforce whole-protein "
                "perception instead."
            )
        return campaign

    def _validate_hotspots(self, request: BindCraft2Request) -> None:
        """Check every hotspot against the target structure's numbering.

        Hotspots are structure-file residue numbers, so a target that was
        renumbered upstream needs its hotspots renumbered with it.  Catching
        that here is cheaper than a campaign that silently designs against
        the wrong epitope.
        """
        if not request.hotspots or request.target_pdb is None:
            return
        path = Path(request.target_pdb)
        if path.suffix.lower() not in (".pdb", ".ent"):
            return
        residues = read_pdb_chain_residues(path)
        if not residues:
            return
        missing: list[str] = []
        for hotspot in request.hotspots:
            chain = hotspot.chain or (request.target_chains[0] if request.target_chains else None)
            present = residues.get(chain or "", set())
            if present and hotspot.resnum not in present:
                missing.append(f"{hotspot.qualified(chain)}")
        if missing:
            raise ValueError(
                f"BindCraft2: hotspot residue(s) {', '.join(missing)} are not "
                f"present in {path}. Hotspots are structure-file residue "
                "numbers: renumber the target structure (and its hotspots) "
                "before building the campaign."
            )

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the full candidate pool out of the campaign folder."""
        root = self._campaign_root(job)
        if root is None:
            return []

        refolded = self._read_table(root / REFOLDED_TABLE[0] / REFOLDED_TABLE[1])
        ranked = self._read_table(root / RANKED_TABLE[0] / RANKED_TABLE[1])
        source = refolded if refolded else ranked
        if not source:
            return []

        accepted = set()
        if ranked and "design" in ranked[0]:
            accepted = {_strip_suffix(row.get("design", "")) for row in ranked}

        records: list[DesignRecord] = []
        seen_sequences: set[str] = set()
        for row in source:
            sequence = (row.get("Binder_Sequence") or "").strip()
            if not sequence or "/" in sequence or sequence.lower() == "nan":
                # A "/" means the binder is more than one chain: not a design
                # this pipeline can score as a single binder.
                continue
            design = (row.get("design") or row.get("Design") or "").strip()
            if not design or design.lower() == "nan":
                continue
            if sequence in seen_sequences:
                continue
            seen_sequences.add(sequence)

            metrics: dict[str, Any] = {"bc2_accepted": _strip_suffix(design) in accepted}
            for source_name, target_name in COLUMN_MAP.items():
                if source_name in row:
                    value = (row.get(source_name) or "").strip()
                    if value and value != "nan":
                        metrics[target_name] = _maybe_float(value)
            metrics["Length"] = len(sequence)

            records.append(
                DesignRecord(
                    design_id=design,
                    engine=SPEC.name,
                    sequence=sequence,
                    structure_path=self._find_structure(root, design),
                    target_chains=tuple(job.target_chains),
                    binder_chains=(),
                    self_metrics=metrics,
                )
            )
        return records

    def _campaign_root(self, job: Job) -> Path | None:
        """Find the campaign folder: it is the parent of the stage tables."""
        workdir = Path(job.workdir)
        candidates = [workdir / "campaign", workdir]
        for candidate in candidates:
            if (candidate / REFOLDED_TABLE[0]).is_dir() or (candidate / RANKED_TABLE[0]).is_dir():
                return candidate
        for candidate in sorted(workdir.rglob(REFOLDED_TABLE[1])):
            return candidate.parent.parent
        for candidate in sorted(workdir.rglob(RANKED_TABLE[1])):
            return candidate.parent.parent
        return None

    def _read_table(self, path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []
        with path.open("r", newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _find_structure(self, root: Path, design: str) -> Path | None:
        """Locate the design structure, if BindCraft2 wrote one.

        BindCraft2 writes both a binder monomer and the complex. Only the complex
        can be scored as an interface, and a plain glob returns the monomer first
        because its directory sorts earlier - which silently turns every design
        into "no interface".
        """
        candidates: list[Path] = []
        for pattern in (f"{design}*.cif", f"{design}*.pdb"):
            candidates.extend(sorted(root.rglob(pattern)))
        if not candidates:
            return None

        def rank(path: Path) -> tuple[int, str]:
            is_monomer = path.name.endswith("_monomer.cif") or "BinderMonomer" in path.parts
            if is_monomer:
                return (2, str(path))
            if "Complexes" in path.parts:
                return (0, str(path))
            return (1, str(path))

        return sorted(candidates, key=rank)[0]


def _strip_suffix(name: str) -> str:
    """Drop the candidate/seq suffix BindCraft2 adds to a design name."""
    return _SUFFIX.sub("", str(name))


def _maybe_float(value: str) -> Any:
    try:
        return float(value)
    except ValueError:
        return value
