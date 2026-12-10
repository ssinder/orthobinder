"""Boltz-2: an independent rescoring engine.

Boltz-2 predicts a complex from a YAML file and reports a confidence JSON
and a PAE matrix.  It is used here to rescore designs produced by a
*different* model, which is the whole point: a generator that scores its own
output is evidence of self-consistency, not of quality.

The command line this adapter builds is:

    <boltz> predict <inputs_dir> \
        --out_dir <out> --cache <cache> --devices 1 \
        --recycling_steps 5 --sampling_steps 200 --diffusion_samples 1 \
        --seed 1

with CUDA_VISIBLE_DEVICES set to the shard's GPU and BOLTZ_CACHE pointing at
the checkpoint directory.

Quirks encoded here, because each of them cost the reference team real time:

* **One YAML per design.**  Boltz takes a directory of YAML files, and the
  pipeline writes one file per design so that a failure names the design.

* **Target chains first, binder last.**  Boltz indexes chains by the order
  they appear in the sequences list, and the confidence JSON reports
  pair_chains_iptm with those indices.  The binder has to be the last entry
  for the interface numbers to mean what they look like they mean.

* **The binder chain id is the first free letter of a reverse alphabet**
  (Z, Y, X, ... A).  It has to differ from the target chain ids, and it
  should not collide with them by accident; taking from the end of the
  alphabet keeps the binder id stable as long as the targets are A, B, C.

* **The binder gets msa: empty.**  The designed sequence has no homologs;
  giving the target an MSA and the binder none is the evaluation setting.
  The target's MSA path is written verbatim into the YAML.
"""

from __future__ import annotations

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
    "REVERSE_ALPHABET",
    "SPEC",
    "Boltz2Request",
    "Boltz2Adapter",
    "build_input_yaml",
    "pick_binder_chain_id",
]

ENV_PREFIX = "ORTHOBINDER_BOLTZ2"

SPEC = EngineSpec(
    name="boltz2",
    role="rescorer",
    capabilities=Capabilities(
        yields_backbone=False,
        yields_sequence=False,
        supports_multichain_target=True,
        needs_msa=True,
        gpu_required=True,
    ),
    upstream_url="https://github.com/jwohlwend/boltz",
    licence="MIT",
    citation="Wohlwend et al., Boltz-2: Towards Accurate and Efficient "
    "Structure Prediction (2025)",
)

#: The binder chain id is taken from the end of the alphabet, so that a
#: target using A, B, C always ends up with a predictable binder id.
REVERSE_ALPHABET = "ZYXWVUTSRQPONMLKJIHGFEDCBA"

DEFAULT_RECYCLING_STEPS = 5
DEFAULT_SAMPLING_STEPS = 200
DEFAULT_DIFFUSION_SAMPLES = 1


@dataclass(frozen=True)
class Boltz2Request(DesignRequest):
    """A Boltz-2 rescoring request.

    target_sequences maps a chain id to the target sequence (the chains
    come first in the YAML, in mapping order).  design_sequences maps a
    design id to the binder sequence.  msa_paths maps a chain id to the
    MSA file to use for that chain; chains without an entry get msa: empty.
    """

    target_sequences: Mapping[str, str] = field(default_factory=dict)
    design_sequences: Mapping[str, str] = field(default_factory=dict)
    msa_paths: Mapping[str, Path] = field(default_factory=dict)
    recycling_steps: int = DEFAULT_RECYCLING_STEPS
    sampling_steps: int = DEFAULT_SAMPLING_STEPS
    diffusion_samples: int = DEFAULT_DIFFUSION_SAMPLES
    seeds: tuple[int, ...] = (1,)


class Boltz2Adapter:
    """Adapter for Boltz-2."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether Boltz-2 could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

        binary = self.config.binary
        if binary is None:
            missing.append("binary")
        else:
            found["binary"] = str(binary)
            if not Path(binary).exists():
                missing.append(f"binary (missing: {binary})")

        if self.config.cache is None:
            missing.append("cache")
        else:
            found["cache"] = str(self.config.cache)
            if not Path(self.config.cache).exists():
                missing.append(f"cache (missing: {self.config.cache})")

        return CheckReport(
            ok=not missing,
            missing=tuple(missing),
            found=found,
            notes=(
                "Boltz-2 needs the checkpoint directory twice: as --cache and "
                "as the BOLTZ_CACHE environment variable.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: Boltz2Request) -> list[Job]:
        """Write one YAML per design and build one job per seed."""
        if not self.config.binary:
            raise ValueError(
                "Boltz-2 is not configured: set ORTHOBINDER_BOLTZ2_BIN to the "
                "boltz console script"
            )
        if not request.target_sequences:
            raise ValueError("Boltz-2 needs the target sequence")
        if not request.design_sequences:
            raise ValueError("Boltz-2 needs at least one design sequence")

        binder_chain = pick_binder_chain_id(tuple(request.target_sequences))
        inputs_dir = Path(request.workdir) / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)

        for design_id, sequence in request.design_sequences.items():
            name = f"{design_id}_model1"
            (inputs_dir / f"{name}.yaml").write_text(
                build_input_yaml(
                    name=name,
                    target_sequences=dict(request.target_sequences),
                    binder_sequence=sequence,
                    binder_chain=binder_chain,
                    msa_paths=dict(request.msa_paths),
                ),
                encoding="utf-8",
            )

        jobs: list[Job] = []
        for seed in request.seeds:
            out_dir = Path(request.workdir) / f"pred_seed{seed}"
            argv = (
                str(self.config.binary),
                "predict",
                str(inputs_dir),
                "--out_dir",
                str(out_dir),
                "--cache",
                str(self.config.cache) if self.config.cache else "",
                "--devices",
                "1",
                "--recycling_steps",
                str(int(request.recycling_steps)),
                "--sampling_steps",
                str(int(request.sampling_steps)),
                "--diffusion_samples",
                str(int(request.diffusion_samples)),
                "--seed",
                str(int(seed)),
            )
            jobs.append(
                Job(
                    engine=SPEC.name,
                    workdir=out_dir,
                    argv=argv,
                    env=self._env_for(request),
                    gpu=request.gpus[0] if request.gpus else None,
                    log_path=Path(request.workdir) / "logs" / f"boltz2_seed{seed}.log",
                    name=f"seed{seed}",
                    shard=f"seed{seed}",
                    target_chains=tuple(request.target_sequences),
                    binder_chains=(binder_chain,),
                )
            )
        return jobs

    def _env_for(self, request: Boltz2Request) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.config.cache is not None:
            env["BOLTZ_CACHE"] = str(self.config.cache)
        if request.gpus:
            env["CUDA_VISIBLE_DEVICES"] = request.gpus[0]
        return env

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the confidence JSON, the PAE matrix and the structure."""
        out_dir = Path(job.workdir)
        records: list[DesignRecord] = []
        for conf_path in sorted(out_dir.rglob("confidence_*_model_0.json")):
            name = conf_path.name[len("confidence_") : -len("_model_0.json")]
            try:
                conf = json.loads(conf_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            metrics = parse_confidence(conf)
            structure = _find_structure(out_dir, name)
            records.append(
                DesignRecord(
                    design_id=name,
                    engine=SPEC.name,
                    sequence=None,
                    structure_path=structure,
                    target_chains=tuple(job.target_chains),
                    binder_chains=tuple(job.binder_chains),
                    self_metrics=metrics,
                )
            )
        return records


def pick_binder_chain_id(target_chains: tuple[str, ...]) -> str:
    """First unused letter of the reverse alphabet.

    The binder has to have an id of its own, and taking it from the end of
    the alphabet keeps it out of the way of the usual A, B, C target chains.
    """
    used = set(target_chains)
    for letter in REVERSE_ALPHABET:
        if letter not in used:
            return letter
    raise ValueError(
        f"no free chain id left: the target uses every letter in {REVERSE_ALPHABET}"
    )


def build_input_yaml(
    name: str,
    target_sequences: Mapping[str, str],
    binder_sequence: str,
    binder_chain: str,
    msa_paths: Mapping[str, Path] | None = None,
) -> str:
    """Render one Boltz input YAML.

    The target chains come first and the binder last, because Boltz numbers
    chains by the order of the sequences list and the confidence JSON uses
    those numbers.
    """
    msa_paths = msa_paths or {}
    lines = ["version: 1", "sequences:"]
    for chain, sequence in target_sequences.items():
        msa = msa_paths.get(chain)
        lines += [
            "  - protein:",
            f"      id: {chain}",
            f"      sequence: {sequence}",
            f"      msa: {msa if msa else 'empty'}",
        ]
    lines += [
        "  - protein:",
        f"      id: {binder_chain}",
        f"      sequence: {binder_sequence}",
        # A designed sequence has no homologs: no MSA.
        "      msa: empty",
    ]
    return "\n".join(lines) + "\n"


def parse_confidence(conf: Mapping[str, Any]) -> dict[str, Any]:
    """Pull the interface numbers out of a Boltz confidence JSON.

    pair_chains_iptm is keyed by chain index; the binder is the last chain,
    so its row is the interface between the binder and every other chain.
    """
    out: dict[str, Any] = {}
    pairs = conf.get("pair_chains_iptm") or {}
    if pairs:
        last = str(len(pairs) - 1)
        row = pairs.get(last, {}) or {}
        values = [float(v) for k, v in row.items() if k != last]
        out["boltz_iptm"] = max(values) if values else None
    for source, target in (
        ("protein_iptm", "boltz_protein_iptm"),
        ("complex_plddt", "boltz_plddt"),
        ("complex_iplddt", "boltz_iplddt"),
    ):
        if source in conf:
            out[target] = conf[source]
    return out


def _find_structure(root: Path, name: str) -> Path | None:
    """Locate the predicted structure of one design."""
    for pattern in (f"{name}_model_0.cif", f"{name}.cif", f"{name}_model_0.pdb"):
        for candidate in sorted(root.rglob(pattern)):
            return candidate
    return None
