"""Engine adapters: the seam between orthobinder and the external design engines.

Every engine lives in its own environment on the compute host, with its own
checkpoint directory, its own command-line flags and its own idea of what a
"design" looks like on disk.  This module defines the vocabulary the rest of
the package uses to talk about all of them:

EngineSpec      what an engine is and what it can do.
EngineConfig    where an engine lives (every path comes from the environment).
Job             a command line that has been *planned* but not run.
DesignRecord    what an engine produced, including the numbers it reports
                about itself.
Adapter         the three-method protocol every engine implements.

Two rules shape the whole design:

1. **Planning never executes.**  Adapter.plan writes input files and builds
   argument vectors and returns them; it never runs an engine.  A plan is
   therefore a first-class, testable object, and a dry run is honest because
   it is the same code path the real run uses.
2. **Self-reported numbers are not rescored numbers.**  A generator that
   scores its own output with the same model that produced it is telling you
   what it wants to hear.  DesignRecord.self_metrics holds exactly the
   engine's own numbers and nothing else.  Independently computed scores live
   in a separate type (ScoredDesign) and are never merged into the engine's
   own metric dict, so a ranking pass cannot accidentally mix the two.

The module depends on nothing but the standard library: it must import in a
minimal install, with no biotite and no engine present.  Structure parsing
here is therefore done by a small pure-python PDB/mmCIF reader - enough to
validate hotspot numbering and contig ranges, not enough to score anything.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "Adapter",
    "Capabilities",
    "CheckReport",
    "DesignRecord",
    "DesignRequest",
    "EngineConfig",
    "EngineRole",
    "EngineSpec",
    "Hotspot",
    "Job",
    "ScoredDesign",
    "is_adapter",
    "read_cif_chain_sequences",
    "read_pdb_chain_ranges",
    "read_pdb_chain_residues",
]

EngineRole = Literal["generator", "rescorer", "sequencer"]


@dataclass(frozen=True)
class Capabilities:
    """What an engine can and cannot do.

    needs_msa means the engine wants an MSA for the *target* (the designed
    binder never has one - it is new sequence by definition).
    """

    yields_backbone: bool = False
    yields_sequence: bool = False
    supports_multichain_target: bool = False
    needs_msa: bool = False
    gpu_required: bool = True


@dataclass(frozen=True)
class EngineSpec:
    """Static description of one engine.

    role separates the three kinds of engine that appear in a campaign:
    "generator" (proposes binders), "sequencer" (gives a backbone a sequence)
    and "rescorer" (predicts a complex and scores it with a model that did
    not generate it).
    """

    name: str
    role: EngineRole
    capabilities: Capabilities
    upstream_url: str = ""
    licence: str = ""
    citation: str = ""

    def __post_init__(self) -> None:
        if self.role not in ("generator", "rescorer", "sequencer"):
            raise ValueError(
                f"engine {self.name!r}: role must be generator|rescorer|sequencer, "
                f"got {self.role!r}"
            )


@dataclass(frozen=True)
class EngineConfig:
    """Where an engine lives.

    Nothing here has a default path: an interpreter, a binary, a weights
    directory and a cache directory all have to be supplied by the caller or
    read from the environment.  from_env() reads them from PREFIX_ROOT,
    PREFIX_PYTHON, PREFIX_BIN, PREFIX_WEIGHTS, PREFIX_CACHE, PREFIX_LIB and
    PREFIX_PYTHONPATH.
    """

    root: Path | None = None
    python: Path | None = None
    binary: Path | None = None
    weights: Path | None = None
    cache: Path | None = None
    lib_dirs: tuple[Path, ...] = ()
    python_paths: tuple[Path, ...] = ()

    @classmethod
    def from_env(
        cls,
        prefix: str,
        env: Mapping[str, str] | None = None,
    ) -> EngineConfig:
        """Build a config from environment variables.

        env defaults to os.environ.  Missing variables become None - they
        are reported by Adapter.check() rather than guessed at.
        """
        env = os.environ if env is None else env

        def one(name: str) -> Path | None:
            raw = env.get(f"{prefix}_{name}", "").strip()
            return Path(raw).expanduser() if raw else None

        def many(name: str) -> tuple[Path, ...]:
            raw = env.get(f"{prefix}_{name}", "").strip()
            if not raw:
                return ()
            return tuple(Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip())

        return cls(
            root=one("ROOT"),
            python=one("PYTHON"),
            binary=one("BIN"),
            weights=one("WEIGHTS"),
            cache=one("CACHE"),
            lib_dirs=many("LIB"),
            python_paths=many("PYTHONPATH"),
        )

    def missing(self) -> list[str]:
        """Names of the fields that were not configured.  Human readable."""
        out = []
        for name in ("root", "python", "binary", "weights", "cache"):
            if getattr(self, name) is None:
                out.append(name)
        return out


@dataclass(frozen=True)
class CheckReport:
    """Result of asking "could this engine run here?".

    missing names the concrete things that are absent (an interpreter, a
    checkpoint directory, ...); notes carries softer information such as
    version hints.  A report is truthy when the engine looks runnable.
    """

    ok: bool
    missing: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    found: Mapping[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def describe(self) -> str:
        parts = ["ok" if self.ok else "not ready"]
        if self.missing:
            parts.append("missing: " + ", ".join(self.missing))
        if self.notes:
            parts.append("notes: " + "; ".join(self.notes))
        return " | ".join(parts)


@dataclass(frozen=True)
class Hotspot:
    """One target residue that the binder is supposed to touch.

    chain may be None for single-chain targets; adapters that need a
    chain-qualified residue (RFdiffusion) fill it in.
    """

    chain: str | None
    resnum: int

    def qualified(self, default_chain: str | None = None) -> str:
        """Render as A19; falls back to default_chain when unset."""
        chain = self.chain or default_chain
        return f"{chain}{self.resnum}" if chain else str(self.resnum)

    @classmethod
    def parse(cls, text: str) -> Hotspot:
        """Parse "A19" or "19" into a hotspot.

        Ranges are not accepted here - expand them before calling.
        """
        raw = str(text).strip()
        if not raw:
            raise ValueError("empty hotspot")
        if raw[0].isalpha():
            digits = "".join(ch for ch in raw if ch.isdigit())
            chain = raw[: len(raw) - len(digits)]
            if not digits:
                raise ValueError(f"cannot parse hotspot {text!r}")
            return cls(chain=chain or None, resnum=int(digits))
        if not raw.isdigit():
            raise ValueError(f"cannot parse hotspot {text!r}")
        return cls(chain=None, resnum=int(raw))


@dataclass(frozen=True)
class DesignRequest:
    """What a caller asks an engine to design.

    Subclasses add engine-specific fields; the common ones live here so the
    scheduler and the registry can stay generic.
    """

    workdir: Path
    target_pdb: Path | None = None
    target_name: str = ""
    target_chains: tuple[str, ...] = ("A",)
    hotspots: tuple[Hotspot, ...] = ()
    binder_lengths: tuple[int, ...] = ()
    num_designs: int = 20
    seed: int | None = None
    gpus: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Job:
    """A command line that has been planned but not executed.

    env holds *additions* to the environment of the child process, not a
    full replacement, so a caller can still export its own variables.  gpu is
    the value for CUDA_VISIBLE_DEVICES (None = leave it alone).  shard names
    the output sub-directory this job owns: two jobs sharing a shard on one
    GPU would write into the same directory, which is the classic way a
    multi-GPU campaign silently loses half its designs.
    """

    engine: str
    workdir: Path
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    gpu: str | None = None
    log_path: Path | None = None
    name: str = ""
    shard: str = "shard0"
    target_chains: tuple[str, ...] = ()
    binder_chains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.argv:
            raise ValueError("a job needs a non-empty argv")

    def describe(self) -> str:
        """Human readable summary, for dry runs and logs."""
        head = f"{self.engine}"
        if self.name:
            head += f" {self.name}"
        if self.gpu is not None:
            head += f" (gpu {self.gpu})"
        lines = [head, f"  workdir: {self.workdir}"]
        if self.log_path is not None:
            lines.append(f"  log:     {self.log_path}")
        lines.append("  argv:    " + shlex.join(self.argv))
        if self.env:
            rendered = " ".join(f"{k}={v}" for k, v in sorted(self.env.items()))
            lines.append("  env:     " + rendered)
        return "\n".join(lines)

    def command_env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """Full environment for the child process (base + this job's additions)."""
        env = dict(os.environ if base is None else base)
        env.update(self.env)
        if self.gpu is not None:
            env.setdefault("CUDA_VISIBLE_DEVICES", self.gpu)
        return env


@dataclass(frozen=True)
class DesignRecord:
    """One design, as produced by one engine.

    self_metrics holds *only* what the engine said about this design - its
    own pLDDT, its own i_pTM, its own MPNN score.  Those numbers are reported
    by the same model that produced the structure and are therefore evidence
    of self-consistency, not of quality.  Independently rescored numbers are
    kept out of this type on purpose; see ScoredDesign.
    """

    design_id: str
    engine: str
    sequence: str | None = None
    structure_path: Path | None = None
    target_chains: tuple[str, ...] = ()
    binder_chains: tuple[str, ...] = ()
    self_metrics: Mapping[str, Any] = field(default_factory=dict)

    def self_metric(self, name: str, default: Any = None) -> Any:
        """One self-reported metric, or default."""
        return self.self_metrics.get(name, default)

    def with_rescore(self, scored: ScoredDesign) -> ScoredDesign:
        """Pair this record with independently obtained scores."""
        return ScoredDesign(record=self, scorer=scored.scorer, metrics=scored.metrics)


@dataclass(frozen=True)
class ScoredDesign:
    """A design plus scores obtained from a model that did not create it.

    Keeping this a separate type is the point: the self-reported numbers of
    DesignRecord and the rescored numbers here are never mixed into one
    dict, so a ranking pass has to say which of the two it is using.
    """

    record: DesignRecord
    scorer: str
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def rescored_metric(self, name: str, default: Any = None) -> Any:
        """One rescored metric, or default."""
        return self.metrics.get(name, default)

    @property
    def design_id(self) -> str:
        return self.record.design_id


@runtime_checkable
class Adapter(Protocol):
    """The three-method protocol every engine adapter implements."""

    spec: EngineSpec

    def check(self, env: Mapping[str, str]) -> CheckReport:
        """Report whether the engine could run here, and what is missing."""

    def plan(self, request: DesignRequest) -> list[Job]:
        """Build inputs and command lines.  Never executes anything."""

    def parse(self, job: Job) -> list[DesignRecord]:
        """Read the engine's output files back into design records."""


def is_adapter(obj: Any) -> bool:
    """True when obj implements the adapter protocol.

    runtime_checkable protocols only check for methods, so the spec
    attribute is verified separately.
    """
    return isinstance(obj, Adapter) and isinstance(getattr(obj, "spec", None), EngineSpec)


# --------------------------------------------------------------------------
# Minimal structure readers.
#
# The engines layer must import (and be testable) without biotite, and the
# only structural facts an adapter needs are residue numbering and chain
# membership.  These two readers cover that and nothing else; scoring and
# geometry belong to orthobinder.core.
#


def read_pdb_chain_residues(path: str | Path) -> dict[str, set[int]]:
    """Residue numbers present per chain, read from a PDB file.

    Only the first model is considered and insertion codes are ignored, so
    the result is "which residue numbers does this chain contain".
    """
    residues: dict[str, set[int]] = {}
    seen_model = False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            record = line[:6]
            if record == "MODEL ":
                if seen_model:
                    break
                seen_model = True
                continue
            if record not in ("ATOM  ", "HETATM"):
                continue
            chain = line[21:22].strip() or "_"
            raw = line[22:26].strip()
            try:
                resnum = int(raw)
            except ValueError:
                continue
            residues.setdefault(chain, set()).add(resnum)
    return residues


def read_pdb_chain_ranges(path: str | Path) -> dict[str, tuple[int, int]]:
    """First and last residue number per chain, read from a PDB file."""
    residues = read_pdb_chain_residues(path)
    return {chain: (min(ids), max(ids)) for chain, ids in residues.items()}


def _cif_tokens(line: str) -> list[str]:
    """Split one mmCIF data line into values, honouring single/double quotes."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n and line[i] != quote:
                i += 1
            out.append(line[start:i])
            i += 1
            continue
        start = i
        while i < n and not line[i].isspace():
            i += 1
        out.append(line[start:i])
    return out


def read_cif_chain_sequences(path: str | Path) -> dict[str, str]:
    """One-letter sequences per chain, read from an mmCIF file.

    Author numbering (auth_asym_id / auth_seq_id) wins over label numbering
    when present, which is what biotite and every downstream consumer of
    these files use.  Residues are ordered by author sequence id.  Unknown
    residue names become X.
    """
    from orthobinder.core.structure import THREE_TO_ONE

    # Only the first _atom_site loop is used. Real files carry several loops,
    # and a parser that keeps whichever loop came last silently returns nothing.
    atom_tags: list[str] = []
    atom_rows: list[list[str]] = []
    atom_done = False
    tags: list[str] = []
    in_loop = False
    in_atom_site = False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("loop_"):
                if in_atom_site and atom_tags:
                    atom_done = True
                in_loop = True
                in_atom_site = False
                tags = []
                continue
            if in_loop and stripped.startswith("_atom_site."):
                in_atom_site = True
                tags.append(stripped.split(".", 1)[1])
                if not atom_done:
                    atom_tags = list(tags)
                continue
            if in_loop and tags and stripped and not stripped.startswith("_"):
                if in_atom_site and not atom_done:
                    atom_rows.append(_cif_tokens(stripped))
                continue
            if stripped.startswith("_") or stripped.startswith("data_"):
                if in_atom_site and atom_tags:
                    atom_done = True
                in_loop = False
                in_atom_site = False
                tags = []
                continue
    if not atom_tags:
        return {}
    tags = atom_tags
    rows = atom_rows

    index = {name: i for i, name in enumerate(tags)}

    def pick(row: list[str], *names: str) -> str | None:
        for name in names:
            i = index.get(name)
            if i is None or i >= len(row):
                continue
            value = row[i]
            if value not in (".", "?"):
                return value
        return None

    residues: dict[str, dict[int, str]] = {}
    for row in rows:
        comp = pick(row, "label_comp_id", "auth_comp_id")
        if comp is None:
            continue
        chain = pick(row, "auth_asym_id", "label_asym_id")
        if chain is None:
            continue
        seq = pick(row, "auth_seq_id", "label_seq_id")
        try:
            order = int(float(seq)) if seq is not None else len(residues.setdefault(chain, {}))
        except ValueError:
            order = len(residues.setdefault(chain, {}))
        residues.setdefault(chain, {}).setdefault(order, comp)

    out: dict[str, str] = {}
    for chain, by_order in residues.items():
        out[chain] = "".join(
            THREE_TO_ONE.get(name.strip().upper(), "X")
            for _, name in sorted(by_order.items())
        )
    return out


def format_hotspots(hotspots: Iterable[Hotspot], default_chain: str | None = None) -> str:
    """Comma-separated A19,B20 rendering of a hotspot list."""
    return ",".join(h.qualified(default_chain) for h in hotspots)
