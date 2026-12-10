"""RFD4-Proteina: condition-guided binder design.

RFD4-Proteina is driven by a *condition spec*: a YAML file that names the
target structure, the contig, and three kinds of condition.

    C_CRDGRP  the target is one rigid group of internal coordinates: its
              relative geometry is known, its overall pose is free.
    C_SEQ     the target sequence is fixed.
    C_HOT     the hotspot atoms.

The command line this adapter builds is:

    <python> <generate.py> inputs=<spec>.yaml out_dir=<out> \
        num_replicates=<n> batch_size=<n> seed=<n> hf_ckpt_revision=null ~metrics

with CUDA_VISIBLE_DEVICES, PROJECT_ROOT, HF_HOME, HF_ENDPOINT, DATA_PATH and
TOKENIZERS_PARALLELISM set in the environment.

Quirks encoded here, because each of them cost the reference team real time:

* **The binder is the longest non-target chain.**  Expandable segments can
  split the designed binder into more than one chain, so "the chain that is
  not the target" is not a safe rule.  The longest non-target chain is.

* **Hotspot selections are residue numbers in the target file.**  They are
  written as sel('A/*/[58,59]') and refer to the numbering of the structure
  that is handed to RFD4, so the target has to be renumbered before the
  spec is written if it was renumbered upstream.

* **The contig uses the real residue ranges**, like RFdiffusion, and ends
  with the binder segment E1:<lo>-<hi>.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .base import (
    Capabilities,
    CheckReport,
    DesignRecord,
    DesignRequest,
    EngineConfig,
    EngineSpec,
    Hotspot,
    Job,
    read_cif_chain_sequences,
)

__all__ = [
    "ENV_PREFIX",
    "SPEC",
    "RFD4Request",
    "RFD4Adapter",
    "build_condition_spec",
]

ENV_PREFIX = "ORTHOBINDER_RFD4"

SPEC = EngineSpec(
    name="rfd4-proteina",
    role="generator",
    capabilities=Capabilities(
        yields_backbone=True,
        yields_sequence=True,
        supports_multichain_target=True,
        needs_msa=False,
        gpu_required=True,
    ),
    upstream_url="https://github.com/nvidia/RFD4-Proteina",
    licence="Apache-2.0",
    citation="NVIDIA RFD4-Proteina (2025)",
)

#: The backbone atoms that make up the rigid coordinate group.
CRDGRP_ATOMS = "N,CA,C,O"


@dataclass(frozen=True)
class RFD4Request(DesignRequest):
    """An RFD4-Proteina request."""

    key: str = "design"
    binder_length_range: tuple[int, int] = (40, 100)
    num_replicates: int = 1
    batch_size: int = 1
    seed: int = 42
    chain_ranges: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    generate_script: Path | None = None


class RFD4Adapter:
    """Adapter for RFD4-Proteina."""

    spec = SPEC
    env_prefix = ENV_PREFIX

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    # -- check -----------------------------------------------------------

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether RFD4-Proteina could run here."""
        missing: list[str] = []
        found: dict[str, str] = {}

        python = self.config.python
        if python is None:
            missing.append("python")
        else:
            found["python"] = str(python)
            if not Path(python).exists():
                missing.append(f"python (missing: {python})")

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

        if self.config.cache is None:
            missing.append("cache")
        else:
            found["cache"] = str(self.config.cache)

        return CheckReport(
            ok=not missing,
            missing=tuple(missing),
            found=found,
            notes=(
                "RFD4-Proteina pins torch>=2.11 upstream; on a glibc 2.17 host "
                "that has to be downgraded to 2.6 with four API patches.",
            ),
        )

    # -- plan ------------------------------------------------------------

    def plan(self, request: RFD4Request) -> list[Job]:
        """Write the condition spec and build one job per GPU."""
        script = request.generate_script or self._generate_script()
        if script is None:
            raise ValueError(
                "RFD4-Proteina is not configured: set ORTHOBINDER_RFD4_ROOT and "
                "ORTHOBINDER_RFD4_BIN to the generate entry point"
            )
        if request.target_pdb is None:
            raise ValueError("RFD4-Proteina needs a target structure")

        gpus = request.gpus or (None,)
        jobs: list[Job] = []
        for gpu in gpus:
            shard_name = f"gpu{gpu}" if gpu is not None else "cpu"
            shard_dir = Path(request.workdir) / shard_name
            shard_dir.mkdir(parents=True, exist_ok=True)

            cif_path = shard_dir / f"{request.key}.cif"
            _convert_target_to_cif(
                Path(request.target_pdb), cif_path, request.target_chains
            )
            spec_path = shard_dir / f"{request.key}.yaml"
            spec_path.write_text(
                build_condition_spec(
                    key=request.key,
                    cif_path=cif_path,
                    chain_ranges=request.chain_ranges,
                    hotspots=request.hotspots,
                    binder_length_range=request.binder_length_range,
                ),
                encoding="utf-8",
            )

            argv = (
                str(self.config.python),
                str(script),
                f"inputs={spec_path}",
                f"out_dir={shard_dir}",
                f"num_replicates={int(request.num_replicates)}",
                f"batch_size={int(request.batch_size)}",
                f"seed={int(request.seed)}",
                "hf_ckpt_revision=null",
                "~metrics",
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
                    target_chains=tuple(request.target_chains),
                )
            )
        return jobs

    def _env_for(self, request: RFD4Request, gpu: str | None) -> dict[str, str]:
        env: dict[str, str] = {"TOKENIZERS_PARALLELISM": "false"}
        if self.config.root is not None:
            env["PROJECT_ROOT"] = str(self.config.root)
        if self.config.cache is not None:
            env["HF_HOME"] = str(self.config.cache)
        if self.config.weights is not None:
            env["DATA_PATH"] = str(self.config.weights)
        endpoint = os.environ.get("HF_ENDPOINT", "").strip()
        if endpoint:
            env["HF_ENDPOINT"] = endpoint
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        return env

    def _generate_script(self) -> Path | None:
        if self.config.root is None:
            return None
        candidate = Path(self.config.root) / "rfd4_generate.py"
        return candidate if candidate.exists() else None

    # -- parse ------------------------------------------------------------

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the generated complexes.

        The binder is the longest chain that is not a target chain: an
        expandable segment can split the binder into several chains.
        """
        records: list[DesignRecord] = []
        for cif in sorted(Path(job.workdir).rglob("*_generated.cif")):
            sequences = read_cif_chain_sequences(cif)
            if not sequences:
                continue
            binders = {c: s for c, s in sequences.items() if c not in self._target_chains(job)}
            if not binders:
                continue
            binder_chain = max(binders, key=lambda c: len(binders[c]))
            records.append(
                DesignRecord(
                    design_id=cif.stem.replace("_generated", ""),
                    engine=SPEC.name,
                    sequence=binders[binder_chain],
                    structure_path=cif,
                    target_chains=tuple(sorted(self._target_chains(job))),
                    binder_chains=(binder_chain,),
                    self_metrics={
                        "n_chains": len(sequences),
                        "binder_chain": binder_chain,
                    },
                )
            )
        return records

    def _target_chains(self, job: Job) -> set[str]:
        return set(job.target_chains or ())


def build_condition_spec(
    key: str,
    cif_path: Path,
    chain_ranges: Mapping[str, tuple[int, int]],
    hotspots: Sequence[Hotspot],
    binder_length_range: tuple[int, int],
) -> str:
    """Render the RFD4-Proteina condition spec.

    The selections use RFD4's hierarchical syntax: a chain, then a residue,
    then an atom.  C_CRDGRP picks the backbone atoms of the target (one
    rigid group), C_SEQ fixes the target sequence and C_HOT marks the
    hotspot residues.
    """
    ranges = dict(chain_ranges)
    contig_parts = [
        f"{chain}{int(ranges[chain][0])}-{int(ranges[chain][1])}, /0" for chain in ranges
    ]
    lo, hi = binder_length_range
    contig = ", ".join(contig_parts) + f", E1:{int(lo)}-{int(hi)}"

    crd = "\n".join(
        f'        - select: "sel(\'{chain}/*/*/[{CRDGRP_ATOMS}]\')"' for chain in ranges
    )
    seq = "\n".join(f'        - select: "sel(\'{chain}\')"' for chain in ranges)

    hot_lines: list[str] = []
    for chain in ranges:
        numbers = sorted({h.resnum for h in hotspots if (h.chain or chain) == chain})
        if not numbers:
            continue
        joined = ",".join(str(n) for n in numbers)
        hot_lines.append(f'        - select: "sel(\'{chain}/*/[{joined}]\')"')
    hot = "\n".join(hot_lines)

    return (
        f"# RFD4-Proteina condition spec: {key}\n"
        f"{key}:\n"
        f"  input: {Path(cif_path).resolve()}\n"
        f'  contig: "{contig}"\n'
        f"  conditions:\n"
        f"    C_CRDGRP:\n"
        f"      1:\n"
        f"{crd}\n"
        f"    C_SEQ:\n"
        f"      true:\n"
        f"{seq}\n"
        f"    C_HOT:\n"
        f"      true:\n"
        f"{hot}\n"
    )


# --------------------------------------------------------------------------
# Target conversion
# --------------------------------------------------------------------------


def _convert_target_to_cif(
    pdb_path: Path,
    cif_path: Path,
    chains: Sequence[str],
) -> Path:
    """Write the target as mmCIF, keeping only the requested chains.

    biotite is used when it is installed, because that is what the reference
    uses and its output is what RFD4 was validated against.  Without
    biotite a small pure-python writer produces the same atom_site
    columns, so the engines layer stays importable in a minimal install.
    """
    if pdb_path.suffix.lower() in (".cif", ".mmcif"):
        # Already mmCIF: copy it, filtered by chain if we can.
        return _copy_cif(pdb_path, cif_path, chains)
    try:
        import biotite.structure.io.pdb as pdb_io
        import biotite.structure.io.pdbx as pdbx_io
    except ImportError:
        return _write_cif_from_pdb(pdb_path, cif_path, chains)

    atoms = pdb_io.PDBFile.read(str(pdb_path)).get_structure(model=1)
    if chains:
        import numpy as np

        atoms = atoms[np.isin(atoms.chain_id, list(chains))]
    handle = pdbx_io.CIFFile()
    pdbx_io.set_structure(handle, atoms)
    handle.write(str(cif_path))
    return cif_path


def _copy_cif(src: Path, dst: Path, chains: Sequence[str]) -> Path:
    """Copy an mmCIF target into the shard directory.

    The chain filter is not applied here: the condition spec already names
    the chains explicitly in its C_SEQ and C_CRDGRP selections.
    """
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


_CIF_COLUMNS = (
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "auth_seq_id",
    "auth_asym_id",
    "pdbx_PDB_model_num",
    "auth_comp_id",
    "auth_atom_id",
)


def _write_cif_from_pdb(pdb_path: Path, cif_path: Path, chains: Sequence[str]) -> Path:
    """Pure-python PDB to mmCIF conversion for the columns RFD4 selects on."""
    rows: list[str] = []
    serial = 0
    with open(pdb_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line[:6] not in ("ATOM  ", "HETATM"):
                continue
            chain = line[21:22].strip()
            if chains and chain not in chains:
                continue
            serial += 1
            name = line[12:16].strip()
            altloc = line[16:17].strip() or "."
            resname = line[17:20].strip()
            resseq = line[22:26].strip()
            icode = line[26:27].strip() or "?"
            x = line[30:38].strip() or "0.0"
            y = line[38:46].strip() or "0.0"
            z = line[46:54].strip() or "0.0"
            occ = line[54:60].strip() or "1.00"
            bfac = line[60:66].strip() or "0.00"
            element = line[76:78].strip() or name[:1]
            rows.append(
                " ".join(
                    (
                        "ATOM",
                        str(serial),
                        element,
                        name,
                        altloc,
                        resname,
                        chain,
                        chain,
                        resseq,
                        icode,
                        x,
                        y,
                        z,
                        occ,
                        bfac,
                        resseq,
                        chain,
                        "1",
                        resname,
                        name,
                    )
                )
            )

    out = [f"data_{cif_path.stem}", "#", "loop_"]
    out.extend(f"_atom_site.{column}" for column in _CIF_COLUMNS)
    out.extend(rows)
    cif_path.parent.mkdir(parents=True, exist_ok=True)
    cif_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return cif_path
