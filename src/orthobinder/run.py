"""A run: one target, one campaign, one directory.

The layout is deliberately boring and fully inspectable:

    <run>/
    |-- run.yaml              the configuration, machine-read and versioned
    |-- target/               cleaned target structure and its variants
    |-- design/<engine>/      raw output of each generator, untouched
    |-- rescore/<model>/      raw output of each independent rescorer
    |-- tables/               designs.csv plus side tables
    |-- submit/               ranked output and exported structures
    `-- logs/                 one log per job

Two rules this layout enforces:

* Generator output is never modified in place. A rescorer writes to its own
  directory and its own table, so a design can always be re-scored by another
  model without re-running the expensive part.
* Everything a run needs to be reproducible lives in run.yaml. Nothing is
  inferred from the environment, the hostname or a shell variable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Hotspot:
    """A target residue the binder is supposed to contact."""

    chain: str
    resnum: int
    resname: str | None = None

    @classmethod
    def parse(cls, text: str) -> Hotspot:
        """Parse "A:56" or "A:56:TYR"."""
        parts = [p.strip() for p in text.split(":")]
        if len(parts) == 2:
            chain, resnum = parts
            resname = None
        elif len(parts) == 3:
            chain, resnum, resname = parts
        else:
            raise ValueError(f"hotspot must look like A:56 or A:56:TYR, got {text!r}")
        try:
            return cls(chain=chain, resnum=int(resnum), resname=resname or None)
        except ValueError:
            raise ValueError(f"hotspot residue number must be an integer, got {text!r}") from None

    def __str__(self) -> str:
        return f"{self.chain}:{self.resnum}" + (f":{self.resname}" if self.resname else "")


def parse_hotspots(text: str | None) -> list[Hotspot]:
    """Parse a comma-separated hotspot list; empty input means no hotspots."""
    if not text:
        return []
    return [Hotspot.parse(part) for part in text.split(",") if part.strip()]


@dataclass
class RunConfig:
    """Everything a run needs, and nothing it does not."""

    name: str
    target_pdb: str
    target_chains: list[str] = field(default_factory=lambda: ["A"])
    binder_chains: list[str] = field(default_factory=lambda: ["B"])
    binder_lengths: list[int] = field(default_factory=lambda: [65, 100])
    hotspots: list[Hotspot] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    target_ph: float | None = None
    generators: list[str] = field(default_factory=list)
    rescorers: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [1])
    notes: str = ""
    #: Optional ranking policy, stored with the run so a shortlist can be
    #: reproduced from run.yaml alone. Keys are RankingPolicy fields.
    ranking: dict[str, Any] | None = None
    #: Optional SLURM options for the batch backend. Keys are SlurmOptions fields.
    slurm: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown key(s) in run.yaml: {sorted(unknown)}")
        payload = dict(data)
        payload["hotspots"] = [
            Hotspot(**h) if isinstance(h, dict) else Hotspot.parse(str(h))
            for h in payload.get("hotspots", [])
        ]
        return cls(**payload)


RUN_FILE = "run.yaml"


@dataclass
class Run:
    """A run directory plus its configuration."""

    root: Path
    config: RunConfig

    def __post_init__(self) -> None:
        # A run directory is a location, not a fragment. Engines are started
        # with their own working directory (their output shard), so a relative
        # root would make every path derived from it unresolvable at run time.
        self.root = Path(self.root).resolve()

    # -- directories -----------------------------------------------------

    @property
    def target_dir(self) -> Path:
        return self.root / "target"

    @property
    def design_dir(self) -> Path:
        return self.root / "design"

    @property
    def rescore_dir(self) -> Path:
        return self.root / "rescore"

    @property
    def tables_dir(self) -> Path:
        return self.root / "tables"

    @property
    def submit_dir(self) -> Path:
        return self.root / "submit"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def designs_table(self) -> Path:
        return self.tables_dir / "designs.csv"

    def engine_dir(self, engine: str, kind: str = "design") -> Path:
        """Output directory of one engine; kind is "design" or "rescore"."""
        if kind not in {"design", "rescore"}:
            raise ValueError(f"kind must be design or rescore, got {kind!r}")
        base = self.design_dir if kind == "design" else self.rescore_dir
        return base / engine

    # -- lifecycle -------------------------------------------------------

    @classmethod
    def create(cls, root: str | Path, config: RunConfig) -> Run:
        """Create the directory tree and write run.yaml. Refuses to overwrite."""
        root = Path(root)
        if (root / RUN_FILE).exists():
            raise FileExistsError(f"{root / RUN_FILE} already exists; open the run instead")
        run = cls(root=root, config=config)
        for directory in (
            run.target_dir,
            run.design_dir,
            run.rescore_dir,
            run.tables_dir,
            run.submit_dir,
            run.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        run.save()
        return run

    @classmethod
    def open(cls, root: str | Path) -> Run:
        """Open an existing run."""
        root = Path(root)
        path = root / RUN_FILE
        if not path.exists():
            raise FileNotFoundError(f"no {RUN_FILE} in {root}; run `orthobinder init` first")
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls(root=root, config=RunConfig.from_dict(data))

    def save(self) -> Path:
        path = self.root / RUN_FILE
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config.to_dict(), handle, sort_keys=False, allow_unicode=True)
        return path

    def resolve(self, relative: str | Path) -> Path:
        """Resolve a run-relative path from the configuration."""
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else self.root / candidate
