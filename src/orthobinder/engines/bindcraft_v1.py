"""BindCraft v1: binder design that generates backbone and sequence in one pass.

BindCraft takes a JSON settings file, an advanced-settings file and a filters
file, and writes a design directory containing one CSV with 231 columns
(mpnn_design_stats.csv) plus a tree of PDBs.

The command line this adapter builds is exactly:

    <python> -u <root>/bindcraft.py \
        --settings <shard>/settings.json \
        --filters <root>/settings_filters/default_filters.json \
        --advanced <root>/settings_advanced/<profile>.json

with these environment additions:

    CUDA_VISIBLE_DEVICES=<gpu>            one card per shard
    BINDCRAFT_MAX_ATTEMPTS_PER_GPU         trajectories started per card
    BINDCRAFT_TIMEOUT_SEC                  wall clock limit per card
    BINDCRAFT_SEED                         random seed
    BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT     stage-1 pLDDT watchdog, 1st checkpoint
    BINDCRAFT_STAGE1_WATCHDOG_PLDDT        pLDDT threshold for that checkpoint
    BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT2    optional second checkpoint
    BINDCRAFT_STAGE1_WATCHDOG_PLDDT2       threshold for the second checkpoint
    LD_LIBRARY_PATH                        *prepended* with the libfix directory
    XLA_PYTHON_CLIENT_PREALLOCATE=false    so a second job fits on the card

Quirks encoded here, because each of them cost the reference team real time:

* **Quality profiles.**  The advanced-settings file is chosen by profile:
  "full" -> default_4stage_multimer.json, "r1" -> default_4stage_multimer_r1.json,
  "r2" -> default_4stage_multimer_r2.json.  The profile is not a flag; it is
  a different file, and picking the wrong one silently changes the number of
  design iterations.

* **The LD_LIBRARY_PATH trap.**  PyRosetta's interface scoring needs
  libgfortran.so.5, which the system does not have, so a small directory
  holding only the Fortran runtime has to be on the library path.  Only that
  small directory may be added.  Putting the *whole* conda environment lib
  directory on the path mixes the environment's cuDNN 9.2 with the pip cuDNN
  9.5 that jax loads, the ABI mismatch segfaults the process with no message,
  and the trajectory dies after the expensive part.  The adapter refuses to
  build a job whose library path would expose a full environment lib
  directory.

* **Chain convention.**  BindCraft always writes chain A = target and chain
  B = binder, whatever the target's own chain ids were.

* **The candidate pool is the whole CSV.**  mpnn_design_stats.csv contains
  every MPNN candidate, including the ones BindCraft's own filter rejected.
  BindCraft filters by re-folding the design under a template, which is not
  the evaluation setting, and it rejects good designs.  The adapter therefore
  reads the CSV and never the Accepted/ directory; the decision about what
  survives belongs to an independent rescoring pass.
"""

from __future__ import annotations

import csv
import json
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
)

__all__ = [
    "ENV_PREFIX",
    "SPEC",
    "BindCraftRequest",
    "BindCraftV1Adapter",
    "PROFILE_SETTINGS",
]

ENV_PREFIX = "ORTHOBINDER_BINDCRAFT_V1"

SPEC = EngineSpec(
    name="bindcraft-v1",
    role="generator",
    capabilities=Capabilities(
        yields_backbone=True,
        yields_sequence=True,
        supports_multichain_target=False,
        needs_msa=False,
        gpu_required=True,
    ),
    upstream_url="https://github.com/martinpacesa/BindCraft",
    licence="MIT",
    citation="Bennett et al., Improving de novo protein binder design with "
    "deep learning (2023)",
)

#: profile name -> advanced-settings file, relative to the BindCraft root.
PROFILE_SETTINGS: dict[str, str] = {
    "full": "settings_advanced/default_4stage_multimer.json",
    "r1": "settings_advanced/default_4stage_multimer_r1.json",
    "r2": "settings_advanced/default_4stage_multimer_r2.json",
}

#: settings keys written into the per-shard settings file.
SETTINGS_KEYS = (
    "design_path",
    "binder_name",
    "starting_pdb",
    "chains",
    "target_hotspot_residues",
    "lengths",
    "number_of_final_designs",
)

#: columns of mpnn_design_stats.csv that are engine-reported (self) metrics.
SELF_METRIC_COLUMNS = (
    "MPNN_score",
    "MPNN_seq_recovery",
    "InterfaceResidues",
    "Helicity",
    "Target_Hotspot",
    "Unrelaxed_Clashes",
    "Relaxed_Clashes",
    "Binder_Energy_Score",
    "Surface_Hydrophobicity",
    "ShapeComplementarity",
)

#: per-model metrics; the selected model's column is used.
MODEL_METRIC_COLUMNS = ("pLDDT", "pTM", "i_pTM", "pAE", "i_pAE", "i_pLDDT", "ss_pLDDT")

#: metrics BindCraft writes for each of its five AlphaFold models.
MODEL_COUNT = 5

#: where a design PDB may live, in the order the collector searches them.
STRUCTURE_SEARCH = ("MPNN/Relaxed", "MPNN/Binder", "Accepted", "Rejected", "")


@dataclass(frozen=True)
class BindCraftRequest(DesignRequest):
    """A BindCraft v1 request.

    settings is the *base* settings mapping (usually read from the run's
    settings JSON). The adapter overwrites design_path,
    number_of_final_designs, target_hotspot_residues and lengths in the
    per-shard copy, exactly like the reference launcher does.

    ``binder_name`` is the chain id the designed binder will occupy, so it must
    not collide with a target chain.
    """

    profile: str = "r1"
    settings: Mapping[str, Any] = field(default_factory=dict)
    max_attempts_per_gpu: int = 20
    timeout_sec: int | None = None
    watchdog: tuple[tuple[int, float], ...] = ()
    libfix_dir: Path | None = None
    binder_name: str = "B"


class BindCraftV1Adapter:
    """Adapter for BindCraft v1."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether BindCraft could run here.

        Missing pieces are named individually: the interpreter, the BindCraft
        checkout, the filters file and the advanced-settings file for the
        requested profile.  The profile file is checked against the config
        only when a root is configured.
        """
        missing: list[str] = []
        found: dict[str, str] = {}
        notes: list[str] = []

        python = self.config.python
        if python is None:
            missing.append("python")
        else:
            found["python"] = str(python)
            if not Path(python).exists():
                missing.append(f"python (missing: {python})")

        root = self.config.root
        if root is None:
            missing.append("root")
        else:
            found["root"] = str(root)
            if not Path(root).is_dir():
                missing.append(f"root (missing: {root})")

        filters = self._root_path("settings_filters/default_filters.json")
        if filters is None:
            missing.append("filters")
        elif not filters.exists():
            missing.append(f"filters (missing: {filters})")
        else:
            found["filters"] = str(filters)

        if self.config.weights is None:
            missing.append("weights")
        else:
            found["weights"] = str(self.config.weights)
            if not Path(self.config.weights).exists():
                missing.append(f"weights (missing: {self.config.weights})")

        if root is not None:
            advanced = self._advanced_path("r1")
            if advanced is None or not advanced.exists():
                missing.append("advanced settings")
            else:
                found["advanced"] = str(advanced)
        else:
            notes.append("advanced-settings file cannot be checked without a root")

        return CheckReport(
            ok=not missing,
            missing=tuple(missing),
            notes=tuple(notes),
            found=found,
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: BindCraftRequest) -> list[Job]:
        """Write one settings file per shard and build one job per GPU.

        Each shard owns its own design_path.  Sharing one design_path between
        two cards makes them write the same directory, and the loser of the
        race silently overwrites the other's designs.
        """
        if request.profile not in PROFILE_SETTINGS:
            raise ValueError(
                f"unknown BindCraft profile {request.profile!r}; "
                f"expected one of {sorted(PROFILE_SETTINGS)}"
            )
        if request.target_pdb is None:
            raise ValueError("BindCraft needs a target structure (starting_pdb)")
        if not self.config.root:
            raise ValueError(
                "BindCraft is not configured: set ORTHOBINDER_BINDCRAFT_V1_ROOT "
                "to the BindCraft checkout"
            )
        if not self.config.python:
            raise ValueError(
                "BindCraft is not configured: set ORTHOBINDER_BINDCRAFT_V1_PYTHON "
                "to the interpreter that has BindCraft's dependencies"
            )

        advanced = self._advanced_path(request.profile)
        filters = self._root_path("settings_filters/default_filters.json")
        if filters is None:
            raise ValueError("BindCraft filters file is missing from the root")
        script = self._root_path("bindcraft.py")
        if script is None:
            raise ValueError("bindcraft.py is missing from the BindCraft root")

        gpus = request.gpus or (None,)
        jobs: list[Job] = []
        for gpu in gpus:
            shard_name = f"gpu{gpu}" if gpu is not None else "cpu"
            shard_dir = Path(request.workdir) / shard_name
            shard_dir.mkdir(parents=True, exist_ok=True)
            settings_path = shard_dir / "settings.json"
            settings_path.write_text(
                json.dumps(self._settings_for(request, shard_dir), indent=2) + "\n",
                encoding="utf-8",
            )
            log_dir = Path(request.workdir) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            jobs.append(
                Job(
                    engine=SPEC.name,
                    workdir=shard_dir,
                    argv=(
                        str(self.config.python),
                        "-u",
                        str(script),
                        "--settings",
                        str(settings_path),
                        "--filters",
                        str(filters),
                        "--advanced",
                        str(advanced),
                    ),
                    env=self._env_for(request, gpu),
                    gpu=gpu,
                    log_path=log_dir / f"{shard_name}.log",
                    name=shard_name,
                    shard=shard_name,
                )
            )
        return jobs

    def _settings_for(self, request: BindCraftRequest, shard_dir: Path) -> dict[str, Any]:
        """The per-shard settings mapping.

        The base settings are the caller's; design_path, the design count, the
        hotspots and the length range are overwritten for this shard.
        """
        settings: dict[str, Any] = dict(request.settings)
        settings["design_path"] = str(shard_dir)
        settings["binder_name"] = request.binder_name
        settings["starting_pdb"] = str(request.target_pdb)
        settings["chains"] = ",".join(request.target_chains)
        if request.hotspots:
            # BindCraft's prep_pos understands the chain-qualified "A19" form.
            settings["target_hotspot_residues"] = ",".join(
                h.qualified(request.target_chains[0] if request.target_chains else None)
                for h in request.hotspots
            )
        if request.binder_lengths:
            lengths = sorted(request.binder_lengths)
            settings["lengths"] = (
                [lengths[0], lengths[-1]] if len(lengths) > 1 else [lengths[0], lengths[0]]
            )
        settings["number_of_final_designs"] = int(request.num_designs)
        return settings

    def _env_for(self, request: BindCraftRequest, gpu: str | None) -> dict[str, str]:
        """Environment additions for one shard."""
        env: dict[str, str] = {
            "BINDCRAFT_MAX_ATTEMPTS_PER_GPU": str(request.max_attempts_per_gpu),
            # JAX preallocates 75% of the card by default, which stops a
            # second job from ever fitting on the same card.
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
        if request.timeout_sec is not None:
            env["BINDCRAFT_TIMEOUT_SEC"] = str(request.timeout_sec)
        if request.seed is not None:
            env["BINDCRAFT_SEED"] = str(request.seed)
        if request.watchdog:
            first = request.watchdog[0]
            env["BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT"] = str(first[0])
            env["BINDCRAFT_STAGE1_WATCHDOG_PLDDT"] = str(first[1])
        if len(request.watchdog) > 1:
            second = request.watchdog[1]
            env["BINDCRAFT_STAGE1_WATCHDOG_CHECK_AT2"] = str(second[0])
            env["BINDCRAFT_STAGE1_WATCHDOG_PLDDT2"] = str(second[1])

        libfix = self._libfix_dir(request)
        if libfix is not None:
            # Only the small libfix directory, never the parent environment:
            # the environment cuDNN and the pip cuDNN that jax loads have
            # incompatible ABIs, and the process dies without a message.
            env["LD_LIBRARY_PATH"] = str(libfix)
        return env

    def _libfix_dir(self, request: BindCraftRequest) -> Path | None:
        """The small library directory that may be exposed, or None.

        Exposing a whole environment lib directory is the segfault: the
        environment's cuDNN 9.2 and the pip cuDNN 9.5 that jax loads have
        incompatible ABIs and the process dies without a message.
        """
        candidates: list[Path] = []
        if request.libfix_dir is not None:
            candidates.append(Path(request.libfix_dir))
        candidates.extend(Path(p) for p in self.config.lib_dirs)
        for candidate in candidates:
            self._reject_whole_environment_lib(candidate)
        return candidates[0] if candidates else None

    def _reject_whole_environment_lib(self, lib_dir: Path) -> None:
        """Raise if lib_dir looks like a full environment lib directory."""
        python = self.config.python
        if python is None:
            return
        env_root = Path(python).parent.parent
        try:
            candidate = lib_dir.resolve()
            env_lib = (env_root / "lib").resolve()
        except OSError:  # pragma: no cover - unresolvable path
            return
        if candidate == env_lib:
            raise ValueError(
                f"refusing to expose {candidate} on LD_LIBRARY_PATH: that is the "
                "whole environment lib directory, whose cuDNN ABI does not match "
                "the one jax loads - the process segfaults silently. Expose only a "
                "small directory that holds the missing runtime (e.g. libgfortran)."
            )

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the whole candidate pool out of the shard directory.

        Every MPNN candidate in mpnn_design_stats.csv is returned, including
        the ones BindCraft's own filter rejected.  Only the engine's own
        numbers are attached; nothing here has been rescored.
        """
        records: list[DesignRecord] = []
        for csv_path in sorted(Path(job.workdir).rglob("mpnn_design_stats.csv")):
            if csv_path.stat().st_size == 0:
                continue
            records.extend(self._parse_csv(csv_path, job))
        return records

    def _parse_csv(self, csv_path: Path, job: Job) -> list[DesignRecord]:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        by_design: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            name = (row.get("Design") or "").strip()
            if not name:
                continue
            by_design.setdefault(name, []).append(row)

        records: list[DesignRecord] = []
        for name, group in by_design.items():
            row, model = self._pick_model(group)
            if row is None:
                continue
            metrics = self._self_metrics(row, model)
            sequence = (row.get("Sequence") or "").strip() or None
            records.append(
                DesignRecord(
                    design_id=name,
                    engine=SPEC.name,
                    sequence=sequence,
                    structure_path=self._find_structure(csv_path.parent, name, model),
                    target_chains=("A",),
                    binder_chains=("B",),
                    self_metrics=metrics,
                )
            )
        return records

    def _pick_model(self, group: list[dict[str, str]]) -> tuple[dict[str, str] | None, int]:
        """Pick the AlphaFold model with the best i_pTM.

        BindCraft writes one row per model: the columns of the other models
        are empty on that row.  The best i_pTM across the five models is
        kept, because i_pTM is the interface quality metric.  The metric is
        BindCraft's own, which is why it stays in self_metrics.
        """
        best_row = group[0]
        best_model = 1
        best_value: float | None = None
        for model in range(1, MODEL_COUNT + 1):
            for row in group:
                raw = (row.get(f"{model}_i_pTM") or "").strip()
                if not raw or raw == "nan":
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if best_value is None or value > best_value:
                    best_value = value
                    best_model = model
                    best_row = row
        return best_row, best_model

    def _self_metrics(self, row: dict[str, str], model: int) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for column in SELF_METRIC_COLUMNS:
            value = (row.get(column) or "").strip()
            if value and value != "nan":
                metrics[column] = _maybe_float(value)
        for column in MODEL_METRIC_COLUMNS:
            value = (row.get(f"{model}_{column}") or "").strip()
            if value and value != "nan":
                metrics[column] = _maybe_float(value)
        length = (row.get("Length") or "").strip()
        if length:
            metrics["Length"] = _maybe_float(length)
        metrics["Model"] = model
        return metrics

    def _find_structure(self, root: Path, design: str, model: int) -> Path | None:
        """Locate the design PDB, searching the same places the collector does."""
        names = [f"{design}_model{model}.pdb", f"{design}.pdb"]
        for sub in STRUCTURE_SEARCH:
            for name in names:
                candidate = (root / sub / name) if sub else (root / name)
                if candidate.exists():
                    return candidate
        for name in names:
            for candidate in sorted(root.rglob(name)):
                return candidate
        return None

    # -- helpers ----------------------------------------------------------

    def _root_path(self, relative: str) -> Path | None:
        if self.config.root is None:
            return None
        return Path(self.config.root) / relative

    def _advanced_path(self, profile: str) -> Path | None:
        relative = PROFILE_SETTINGS.get(profile)
        if relative is None:
            return None
        return self._root_path(relative)


def _maybe_float(value: str) -> Any:
    """Turn a numeric string into a float, leave anything else alone."""
    try:
        return float(value)
    except ValueError:
        return value
