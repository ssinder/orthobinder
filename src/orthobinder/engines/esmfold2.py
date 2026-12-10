"""ESMFold2: an independent rescoring engine that runs offline.

ESMFold2 predicts a complex from a JSON input and returns a PAE matrix, a
pLDDT and an ipTM.  It is used here as the second opinion on designs that
another model produced.

The command line this adapter builds is:

    <python> -m orthobinder.engines.esmfold2 \
        --input <design>.json --out-dir <dir> --seed 1

with the offline Hugging Face environment set:

    HF_HOME=<weights dir>  HF_HUB_OFFLINE=1  TRANSFORMERS_OFFLINE=1
    TOKENIZERS_PARALLELISM=false

Quirks encoded here, because each of them cost the reference team real time:

* **Every chain entry needs id, sequence and type.**  The upstream
  deserializer reads those three keys directly and raises KeyError when one
  is missing - there is no default and no helpful message.

* **The PAE is atom-expanded, so residue indices need a token-pick map.**
  The predicted PAE matrix is indexed by *token*, and a residue can own
  several tokens (one per atom).  A residue-level score therefore has to
  pick one token per residue first.  Mixing the two index spaces is not a
  rounding error: indexing a token-sized matrix with residue indices, or a
  residue-sized matrix with token indices, either silently scores the wrong
  pairs or raises a shape mismatch.  resolve_residue_pae() refuses to guess:
  it only uses the residue-sized matrix when the shape actually matches the
  residue count, and otherwise applies the token picks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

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
    "ESMFold2Request",
    "ESMFold2Adapter",
    "build_input",
    "residue_token_picks",
    "resolve_residue_pae",
    "token_picks_from_chain_infos",
    "build_parser",
    "main",
]

ENV_PREFIX = "ORTHOBINDER_ESMFOLD2"

#: pae_<design>_seed<seed>.npz -> the design id in between.
_SEED_SUFFIX = re.compile(r"^pae_(?P<name>.+)_seed\d+$")

SPEC = EngineSpec(
    name="esmfold2",
    role="rescorer",
    capabilities=Capabilities(
        yields_backbone=False,
        yields_sequence=False,
        supports_multichain_target=True,
        needs_msa=True,
        gpu_required=True,
    ),
    upstream_url="https://github.com/biohub-esm/ESMFold2",
    licence="MIT",
    citation="ESMFold2 (biohub-esm, 2025)",
)


@dataclass(frozen=True)
class ESMFold2Request(DesignRequest):
    """An ESMFold2 rescoring request.

    target_sequences maps a chain id to the target sequence; the binder
    sequence comes from design_sequences.  msa_paths maps a chain id to the
    a3m file for that chain; the binder never gets one.
    """

    target_sequences: Mapping[str, str] = field(default_factory=dict)
    design_sequences: Mapping[str, str] = field(default_factory=dict)
    msa_paths: Mapping[str, Path] = field(default_factory=dict)
    seeds: tuple[int, ...] = (1,)


class ESMFold2Adapter:
    """Adapter for ESMFold2."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether ESMFold2 could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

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
                "The model is used offline: HF_HUB_OFFLINE and "
                "TRANSFORMERS_OFFLINE are set, so the weights have to be in "
                "HF_HOME already.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: ESMFold2Request) -> list[Job]:
        """Write one input JSON per design and build one job per design and seed."""
        if not self.config.python:
            raise ValueError(
                "ESMFold2 is not configured: set ORTHOBINDER_ESMFOLD2_PYTHON to "
                "the interpreter that has the esm package"
            )
        if not request.target_sequences:
            raise ValueError("ESMFold2 needs the target sequence")
        if not request.design_sequences:
            raise ValueError("ESMFold2 needs at least one design sequence")

        inputs_dir = Path(request.workdir) / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)

        jobs: list[Job] = []
        for design_id, sequence in request.design_sequences.items():
            payload = build_input(
                name=design_id,
                target_sequences=dict(request.target_sequences),
                binder_sequence=sequence,
            )
            input_path = inputs_dir / f"{design_id}.json"
            input_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            for seed in request.seeds:
                out_dir = Path(request.workdir) / design_id / f"seed{seed}"
                argv = (
                    str(self.config.python),
                    "-m",
                    "orthobinder.engines.esmfold2",
                    "--input",
                    str(input_path),
                    "--out-dir",
                    str(out_dir),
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
                        log_path=Path(request.workdir)
                        / "logs"
                        / f"{design_id}_seed{seed}.log",
                        name=f"{design_id}_seed{seed}",
                        shard=f"{design_id}_seed{seed}",
                        target_chains=tuple(request.target_sequences),
                    )
                )
        return jobs

    def _env_for(self, request: ESMFold2Request) -> dict[str, str]:
        env: dict[str, str] = {
            # Offline by design: the compute host cannot reach the hub.
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        if self.config.weights is not None:
            env["HF_HOME"] = str(self.config.weights)
        if self.config.python_paths:
            # The job runs "python -m orthobinder.engines.esmfold2" in another
            # interpreter, so the package has to be importable there.
            env["PYTHONPATH"] = os.pathsep.join(str(p) for p in self.config.python_paths)
        if request.gpus:
            env["CUDA_VISIBLE_DEVICES"] = request.gpus[0]
        return env

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the saved PAE matrix and the predicted structure."""
        out_dir = Path(job.workdir)
        records: list[DesignRecord] = []
        for npz_path in sorted(out_dir.rglob("pae_*.npz")):
            name = npz_path.stem
            match = _SEED_SUFFIX.search(name)
            if match:
                name = match.group("name")
            design_id = name[len("pae_") :] if name.startswith("pae_") else name
            try:
                with np.load(npz_path) as data:
                    pae = np.asarray(data["pae"], dtype=float)
            except (OSError, KeyError, ValueError):
                continue
            if pae.ndim == 3:
                pae = pae[0]
            records.append(
                DesignRecord(
                    design_id=design_id,
                    engine=SPEC.name,
                    sequence=None,
                    structure_path=_find_structure(out_dir, design_id),
                    target_chains=tuple(job.target_chains),
                    binder_chains=(),
                    self_metrics={
                        "pae_shape": tuple(int(x) for x in pae.shape),
                    },
                )
            )
        return records


def build_input(
    name: str,
    target_sequences: Mapping[str, str],
    binder_sequence: str,
) -> dict[str, Any]:
    """Build the ESMFold2 input mapping.

    Every chain entry carries type, id and sequence: the upstream
    deserializer reads those keys directly and raises KeyError when one of
    them is missing.
    """
    sequences = [
        {"type": "protein", "id": chain, "sequence": sequence}
        for chain, sequence in target_sequences.items()
    ]
    binder_chain = chr(ord("A") + len(target_sequences))
    sequences.append({"type": "protein", "id": binder_chain, "sequence": binder_sequence})
    return {"id": name, "sequences": sequences}


def residue_token_picks(tokens: Iterable[tuple[int, int]]) -> list[int]:
    """Pick one token per residue: the first token of each residue.

    tokens is an iterable of (residue_index, token_index) pairs.  The result
    is the token index of every residue, ordered by residue index - the map
    from residue position to row of the atom-expanded PAE matrix.
    """
    by_residue: dict[int, int] = {}
    for residue_index, token_index in tokens:
        residue = int(residue_index)
        if residue not in by_residue:
            by_residue[residue] = int(token_index)
    return [by_residue[residue] for residue in sorted(by_residue)]


def resolve_residue_pae(
    pae: np.ndarray,
    n_residues: int | None = None,
    token_picks: Sequence[int] | None = None,
) -> tuple[np.ndarray, bool]:
    """Return the residue-level PAE matrix and whether it was already one.

    The predicted PAE is indexed by token, and a residue may own several
    tokens.  Two cases:

    * the matrix already has one row per residue (its size equals the
      residue count) - it is used unchanged;
    * otherwise the token picks select one row per residue.

    When neither applies the input is returned unchanged and the second
    return value is False, so the caller can tell that the index space was
    not resolved rather than silently scoring the wrong pairs.
    """
    matrix = np.asarray(pae, dtype=float)
    if matrix.ndim == 3:
        matrix = matrix[0]
    if n_residues is not None and matrix.shape[0] == int(n_residues):
        return matrix, True
    if token_picks:
        picks = list(token_picks)
        if picks and max(picks) < matrix.shape[0]:
            return matrix[np.ix_(picks, picks)], False
    return matrix, False


def _find_structure(root: Path, design_id: str) -> Path | None:
    """Locate the predicted structure of one design."""
    for pattern in (f"pred_{design_id}_seed*.cif", f"{design_id}*.cif"):
        for candidate in sorted(root.rglob(pattern)):
            return candidate
    return None


def token_picks_from_chain_infos(chain_infos: Iterable[Any]) -> list[int]:
    """One representative token per residue, chain by chain.

    The predicted PAE is indexed by token, and a residue can own several of
    them. Taking the first token of every residue turns it into a
    residue-level matrix. The iteration is per chain on purpose: residue
    indices restart inside each chain, so a global sort would collapse
    chains onto each other.
    """
    picks: list[int] = []
    for info in chain_infos:
        by_residue: dict[int, int] = {}
        for token in getattr(info, "tokens", ()):
            residue = int(token.residue_index)
            by_residue.setdefault(residue, int(token.token_index))
        picks.extend(by_residue[residue] for residue in sorted(by_residue))
    return picks


def build_parser() -> argparse.ArgumentParser:
    """The command line the adapter plans for."""
    parser = argparse.ArgumentParser(
        prog="python -m orthobinder.engines.esmfold2",
        description="Fold one complex with ESMFold2 and save structure and PAE",
    )
    parser.add_argument("--input", required=True, type=Path, help="input JSON")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-loops", type=int, default=20)
    parser.add_argument("--sampling-steps", type=int, default=200)
    parser.add_argument("--msa-max-depth", type=int, default=1024)
    parser.add_argument("--model", default="biohub/ESMFold2")
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Fold the complex described by --input and write the outputs.

    The heavy imports happen inside the function so that planning, parsing
    and testing this module never need torch or the model.
    """
    args = build_parser().parse_args(argv)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    name = str(payload["id"])

    from esm.models.esmfold2.processor import ESMFold2InputBuilder
    from esm.utils.structure.input_builder import (
        deserialize_structure_prediction_input,
    )
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    model = ESMFold2Model.from_pretrained(args.model).to(args.device).eval()
    builder = ESMFold2InputBuilder()
    spi = deserialize_structure_prediction_input(payload)
    _, chain_infos = builder.prepare_input(spi, seed=0, device=model.device)
    result = builder.fold(
        model,
        spi,
        seed=int(args.seed),
        complex_id=name,
        num_loops=int(args.num_loops),
        num_sampling_steps=int(args.sampling_steps),
        num_diffusion_samples=1,
        msa_max_depth=int(args.msa_max_depth),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    complex_ = getattr(result, "complex", None)
    if complex_ is not None and hasattr(complex_, "to_mmcif"):
        (out_dir / f"pred_{name}_seed{args.seed}.cif").write_text(
            complex_.to_mmcif(), encoding="utf-8"
        )

    pae = getattr(result, "pae", None)
    if pae is not None:
        matrix = np.asarray(
            pae.detach().cpu() if hasattr(pae, "detach") else pae, dtype=float
        )
        if matrix.ndim == 3:
            matrix = matrix[0]
        picks = token_picks_from_chain_infos(chain_infos)
        # The picks travel with the matrix so the collector can resolve the
        # token index space without re-running the model.
        np.savez_compressed(
            out_dir / f"pae_{name}_seed{args.seed}.npz",
            pae=matrix,
            residue_token_picks=np.asarray(picks, dtype=int),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
