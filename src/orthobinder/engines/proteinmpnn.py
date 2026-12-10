"""ProteinMPNN: sequence design for a backbone that has none.

RFdiffusion produces backbone only.  ProteinMPNN is the sequencer that turns
a backbone into a design.  It runs *in process* through ColabDesign's JAX
implementation - there is no ProteinMPNN binary on the compute host, the
weights live inside the ColabDesign checkout, and BindCraft uses the very
same code path.

The command line this adapter builds is:

    <python> -m orthobinder.engines.proteinmpnn \
        --backbone <backbone.pdb> --out-dir <dir> \
        --num-seqs 20 --temp 0.1 --noise 0.0 \
        --model v_48_020 --weights soluble --omit-aa C \
        --target-chains A,B

with PYTHONPATH pointing at the ColabDesign checkout so that
"import colabdesign.mpnn" resolves.

Quirks encoded here, because each of them cost the reference team real time:

* **The target chains are fixed, the binder is designed.**  The target keeps
  its native sequence (fix_pos); only the binder chain is sampled.  A
  backbone that has already been given a target sequence must not have it
  re-sampled.

* **rm_aa="C" and the soluble weights.**  Cysteine is excluded and the
  soluble weight set is used, matching the production BindCraft path.

* **Temperature 0.1.**  Low temperature: the binder has to keep the
  backbone it was given.

* **ColabDesign joins the chain sequences with "/".**  The returned string
  holds one sequence per design chain, in the order the chains were passed
  in, separated by "/".  The binder is the trailing part, so the design
  sequence is everything after the target chains.  Splitting on "/" and
  taking the wrong end silently designs the target instead of the binder.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    "ProteinMPNNRequest",
    "ProteinMPNNAdapter",
    "split_colabdesign_sequences",
]

ENV_PREFIX = "ORTHOBINDER_PROTEINMPNN"

SPEC = EngineSpec(
    name="proteinmpnn",
    role="sequencer",
    capabilities=Capabilities(
        yields_backbone=False,
        yields_sequence=True,
        supports_multichain_target=True,
        needs_msa=False,
        gpu_required=False,
    ),
    upstream_url="https://github.com/dauparas/ProteinMPNN",
    licence="MIT",
    citation="Dauparas et al., Robust deep learning-based protein sequence "
    "design using ProteinMPNN (2022)",
)

#: Default model, weights and sampling settings of the production path.
DEFAULT_MODEL = "v_48_020"
DEFAULT_WEIGHTS = "soluble"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_OMIT_AA = "C"


@dataclass(frozen=True)
class ProteinMPNNRequest(DesignRequest):
    """A ProteinMPNN request.

    target_chains names the chains whose sequence is fixed; every other chain
    in the backbone is designed.
    """

    backbone_pdb: Path | None = None
    num_seqs: int = 20
    temperature: float = DEFAULT_TEMPERATURE
    noise: float = 0.0
    model_name: str = DEFAULT_MODEL
    weights: str = DEFAULT_WEIGHTS
    omit_aa: str = DEFAULT_OMIT_AA


class ProteinMPNNAdapter:
    """Adapter for ProteinMPNN (through ColabDesign)."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether ProteinMPNN could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

        python = self.config.python
        if python is None:
            missing.append("python")
        else:
            found["python"] = str(python)
            if not Path(python).exists():
                missing.append(f"python (missing: {python})")

        # A path only counts when it actually contains the ColabDesign package.
        # The registry always appends this package's own root to the search
        # path, so "some path exists" would report a false all-clear.
        colabdesign = None
        for path in self.config.python_paths:
            candidate = Path(path)
            if (candidate / "colabdesign").is_dir():
                colabdesign = candidate
                break
        if colabdesign is None:
            missing.append(
                "colabdesign (no configured path contains a colabdesign package; "
                "set ORTHOBINDER_PROTEINMPNN_PYTHONPATH)"
            )
        else:
            found["colabdesign"] = str(colabdesign)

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
                "The MPNN weights are the soluble set (v_48_020) inside the "
                "ColabDesign checkout; they are not a separate download.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: ProteinMPNNRequest) -> list[Job]:
        """Build one job per backbone."""
        if request.backbone_pdb is None:
            raise ValueError("ProteinMPNN needs a backbone structure")
        if not self.config.python:
            raise ValueError(
                "ProteinMPNN is not configured: set ORTHOBINDER_PROTEINMPNN_PYTHON "
                "to the interpreter that has ColabDesign's JAX dependencies"
            )

        out_dir = Path(request.workdir) / "mpnn"
        out_dir.mkdir(parents=True, exist_ok=True)
        argv = (
            str(self.config.python),
            "-m",
            "orthobinder.engines.proteinmpnn",
            "--backbone",
            str(request.backbone_pdb),
            "--out-dir",
            str(out_dir),
            "--num-seqs",
            str(int(request.num_seqs)),
            "--temp",
            str(request.temperature),
            "--noise",
            str(request.noise),
            "--model",
            request.model_name,
            "--weights",
            request.weights,
            "--omit-aa",
            request.omit_aa,
            "--target-chains",
            ",".join(request.target_chains),
        )
        log_dir = Path(request.workdir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return [
            Job(
                engine=SPEC.name,
                workdir=out_dir,
                argv=argv,
                env=self._env_for(),
                gpu=None,
                log_path=log_dir / f"{request.backbone_pdb.stem}.log",
                name=request.backbone_pdb.stem,
                shard="mpnn",
                target_chains=tuple(request.target_chains),
            )
        ]

    def _env_for(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.config.python_paths:
            env["PYTHONPATH"] = os.pathsep.join(str(p) for p in self.config.python_paths)
        if self.config.lib_dirs:
            # Only the configured directories: mixing in an environment lib
            # directory is the silent cuDNN ABI segfault.
            env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in self.config.lib_dirs)
        return env

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the designed sequences out of the FASTA files.

        The backbone each sequence was designed for is recovered from the
        job argv, so a record carries both the new sequence and the structure
        it belongs to - a sequence without its backbone cannot be scored.
        """
        backbone = _backbone_from_argv(job.argv)
        binder_chains = _binder_chains(backbone, job.target_chains)
        records: list[DesignRecord] = []
        for fa in sorted(Path(job.workdir).rglob("*.fa")):
            for name, sequence, score in _read_fasta(fa):
                records.append(
                    DesignRecord(
                        design_id=name,
                        engine=SPEC.name,
                        sequence=sequence,
                        structure_path=backbone,
                        target_chains=tuple(job.target_chains),
                        binder_chains=binder_chains,
                        self_metrics={"MPNN_score": score},
                    )
                )
        return records


def split_colabdesign_sequences(
    sequences: Sequence[str],
    n_target_chains: int,
) -> list[str]:
    """Split ColabDesign's "/"-joined chain sequences into binder sequences.

    ColabDesign returns one string per design containing the sequence of
    every design chain in order, separated by "/".  The target chains come
    first and are fixed; the binder is everything after them.
    """
    out: list[str] = []
    for raw in sequences:
        parts = str(raw).split("/")
        if len(parts) <= n_target_chains:
            continue
        out.append("".join(parts[n_target_chains:]))
    return out


def _binder_chains(backbone: Path | None, target_chains: Sequence[str]) -> tuple[str, ...]:
    """Chains of the backbone that are not the target.

    A backbone generator may write the binder before the target, so the chain
    order carries no information; membership does.
    """
    if backbone is None or not backbone.exists():
        return ()
    chains = read_pdb_chain_residues(backbone)
    target = set(target_chains)
    return tuple(chain for chain in chains if chain not in target)


def _backbone_from_argv(argv: Sequence[str]) -> Path | None:
    """The --backbone argument of a planned job, if it has one."""
    for index, token in enumerate(argv):
        if token == "--backbone" and index + 1 < len(argv):
            return Path(argv[index + 1])
    return None


def _read_fasta(path: Path) -> list[tuple[str, str, float | None]]:
    """Read the FASTA files this adapter writes.

    Each record is ">{design_id}_seq{index},{score:.4f}" followed by the
    sequence.  The score is the engine's own, so it belongs in
    self_metrics.
    """
    records: list[tuple[str, str, float | None]] = []
    header: str | None = None
    chunks: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append(_fasta_record(header, "".join(chunks)))
            header = line[1:]
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records.append(_fasta_record(header, "".join(chunks)))
    return records


def _fasta_record(header: str, sequence: str) -> tuple[str, str, float | None]:
    """Split "name_seq3,0.1234" into (name, sequence, score)."""
    name, _, score_text = header.partition(",")
    score: float | None
    try:
        score = float(score_text)
    except ValueError:
        score = None
    return name.strip(), sequence.strip(), score


# --------------------------------------------------------------------------
# The in-process ColabDesign call
# --------------------------------------------------------------------------


def design_backbone(
    backbone: Path,
    target_chains: Sequence[str],
    *,
    num_seqs: int = 20,
    temperature: float = DEFAULT_TEMPERATURE,
    noise: float = 0.0,
    model_name: str = DEFAULT_MODEL,
    weights: str = DEFAULT_WEIGHTS,
    omit_aa: str = DEFAULT_OMIT_AA,
) -> list[tuple[str, float]]:
    """Sample binder sequences for one backbone, in process.

    Returns a list of (binder sequence, score) pairs.  The target chains are
    fixed at their native sequence; every other chain is designed.
    """
    from colabdesign.mpnn import mk_mpnn_model

    model = mk_mpnn_model(model_name=model_name, weights=weights, backbone_noise=noise)

    all_chains = _read_backbone_chains(backbone)
    binder_chains = [c for c in all_chains if c not in set(target_chains)]
    if not binder_chains:
        raise ValueError(
            f"{backbone}: no chain outside the target chains {list(target_chains)} "
            "to design"
        )
    design_chains = list(target_chains) + binder_chains

    model.prep_inputs(
        pdb_filename=str(backbone),
        chain=",".join(design_chains),
        fix_pos=",".join(target_chains),
        rm_aa=omit_aa,
    )
    samples = model.sample(temperature=temperature, num=1, batch=num_seqs)

    raw_seqs = list(samples["seq"]) if "seq" in samples else []
    scores = list(samples["score"]) if "score" in samples else []
    binders = split_colabdesign_sequences(raw_seqs, len(target_chains))
    out: list[tuple[str, float]] = []
    for index, sequence in enumerate(binders):
        score = float(scores[index]) if index < len(scores) else 0.0
        out.append((sequence, score))
    return out


def _read_backbone_chains(path: Path) -> list[str]:
    """Chain ids of a backbone PDB, in file order."""
    from .base import read_pdb_chain_residues

    return list(read_pdb_chain_residues(path))


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point: sequence one backbone and write a FASTA."""
    parser = argparse.ArgumentParser(description="ProteinMPNN sequence design")
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--num-seqs", type=int, default=20)
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--omit-aa", default=DEFAULT_OMIT_AA)
    parser.add_argument("--target-chains", default="A")
    args = parser.parse_args(argv)

    target_chains = [c.strip() for c in args.target_chains.split(",") if c.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = design_backbone(
        args.backbone,
        target_chains,
        num_seqs=args.num_seqs,
        temperature=args.temp,
        noise=args.noise,
        model_name=args.model,
        weights=args.weights,
        omit_aa=args.omit_aa,
    )

    name = args.backbone.stem
    fasta_path = args.out_dir / f"{name}.fa"
    with fasta_path.open("w", encoding="utf-8") as handle:
        for index, (sequence, score) in enumerate(results):
            handle.write(f">{name}_seq{index},{score:.4f}\n{sequence}\n")
    (args.out_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "design": name,
                "target_chains": target_chains,
                "sequences": [seq for seq, _ in results],
                "scores": [score for _, score in results],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{name}: {len(results)} sequences -> {fasta_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
