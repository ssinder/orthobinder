"""pH as a proxy for interface charge.

**Structure predictors do not model pH.**  AlphaFold2, ColabFold and Boltz-2
all take a plain PDB and assign every pH-sensitive residue its default
ionisation state, so a predicted complex carries no pH information at all.
Nothing in this module repairs that: it changes the *protonation states* of
an existing structure and reports how the interface charge moves with them.

What that gives you is a **relative ranking proxy** - "this design's
interface is more pH-sensitive than that one" - and nothing more.  It is
**not** a prediction of pH-dependent binding affinity.  A real affinity
prediction needs explicit solvent MD or a pH-aware scoring function; the
numbers here are charge bookkeeping and must never be reported as delta-G.

The pipeline is:

1. :func:`protonate` runs `pdb2pqr` with PROPKA titration states at a given
   pH and writes a PQR file.
2. :func:`parse_pqr_charges` reads the PQR back and sums the atomic charges
   per residue.
3. :func:`analyze_interface_at_ph` keeps the ionisable residues that sit at
   the interface and reports their charges and the totals.
4. :func:`ph_sensitivity` compares two pH states of the same complex.

The interpreter that runs `pdb2pqr` is never hard-coded: pass it as an
argument or point the :data:`PDB2PQR_ENV_VAR` environment variable at it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

try:  # biotite is an optional extra: the package must import without it.
    import biotite.structure as struc

    _HAVE_BIOTITE = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    struc = None  # type: ignore[assignment]
    _HAVE_BIOTITE = False

from .interface import buried_binder_residues, interface_residue_keys
from .structure import read_structure, require_biotite, select_chain

__all__ = [
    "CHARGE_CHANGE_THRESHOLD",
    "INTERFACE_CUTOFF",
    "IONIZABLE",
    "PDB2PQR_ENV_VAR",
    "Pdb2PqrError",
    "Pdb2PqrNotAvailableError",
    "Pdb2PqrRunError",
    "PhDelta",
    "PhInterface",
    "PhSensitivity",
    "analyze_interface_at_ph",
    "compare_interface_states",
    "pdb2pqr_available",
    "parse_pqr_charges",
    "ph_sensitivity",
    "protonate",
    "summarize_interface_charges",
]


#: Residues whose protonation state - and therefore whose charge - can change
#: with pH.  The same set the conservation module uses.
IONIZABLE = frozenset({"HIS", "ASP", "GLU", "LYS", "CYS", "TYR", "ARG"})

#: Environment variable holding the Python interpreter that has `pdb2pqr`
#: installed.  There is no default path: a hard-coded interpreter is a
#: hard-coded machine.
PDB2PQR_ENV_VAR = "ORTHOBINDER_PDB2PQR"

#: Cross-side heavy-atom distance below which two residues are at the
#: interface.
INTERFACE_CUTOFF = 5.0

#: Charge change above which a residue counts as "changed" between two pH
#: states.
CHARGE_CHANGE_THRESHOLD = 0.5


class Pdb2PqrError(RuntimeError):
    """Base class for every failure of the protonation step."""


class Pdb2PqrNotAvailableError(Pdb2PqrError):
    """`pdb2pqr` could not be found or could not be imported.

    The message names the interpreter that was tried and the two ways to
    fix it: install `pdb2pqr` into that interpreter, or point
    :data:`PDB2PQR_ENV_VAR` at one that has it.
    """


class Pdb2PqrRunError(Pdb2PqrError):
    """`pdb2pqr` ran but failed."""


@dataclass(frozen=True)
class PhInterface:
    """Charge bookkeeping of the interface residues at one pH.

    Attributes:
        pH: The pH this state was computed at.
        n_interface_ionizable: Number of ionisable interface residues.
        net_charge: Sum of the per-residue charges, in elementary charges.
        per_residue_charge: Charge per interface residue, keyed
            `"chain:resnum:resname"`.
        positive_charge: Sum of the positive per-residue charges.
        negative_charge: Sum of the negative per-residue charges (a
            negative number).
        buried_ionizable: Number of ionisable interface residues that are
            buried in the complex.  A buried ionisable residue keeps its
            charge but shifts its pKa, so it is the residue whose behaviour
            the simple pH proxy gets wrong.
    """

    pH: float
    n_interface_ionizable: int
    net_charge: float
    per_residue_charge: dict[str, float]
    positive_charge: float
    negative_charge: float
    buried_ionizable: int

    def as_dict(self) -> dict[str, object]:
        """Every field as a plain dict."""
        return asdict(self)

    def __getitem__(self, key: str) -> object:
        """Dict-style access, for callers that expect the old dict shape."""
        return self.as_dict()[key]


@dataclass(frozen=True)
class PhDelta:
    """How the interface charge moves between two pH states.

    Attributes:
        d_net_charge: `|net_b - net_a|`, the absolute change of the net
            interface charge.
        n_charged_residues_changed: Number of residues whose charge moved by
            more than the threshold.
        changed_residues: The changed residues, sorted by key, as
            `(key, charge_a, charge_b)` triples.
    """

    d_net_charge: float
    n_charged_residues_changed: int
    changed_residues: tuple[tuple[str, float, float], ...]

    def as_dict(self) -> dict[str, object]:
        """The delta as a plain dict."""
        return {
            "d_net_charge": self.d_net_charge,
            "n_charged_residues_changed": self.n_charged_residues_changed,
            "changed_residues": [
                {"key": key, "charge_a": qa, "charge_b": qb}
                for key, qa, qb in self.changed_residues
            ],
        }


@dataclass(frozen=True)
class PhSensitivity:
    """Two protonation states of one complex and the difference between them.

    Attributes:
        ph_a: The first pH.
        ph_b: The second pH.
        state_a: The interface charge at `ph_a`.
        state_b: The interface charge at `ph_b`.
        delta: The comparison of the two states.
    """

    ph_a: float
    ph_b: float
    state_a: PhInterface
    state_b: PhInterface
    delta: PhDelta

    def as_dict(self) -> dict[str, object]:
        """Both states and the delta as a plain dict.

        The two state keys are `"pH<value>"`, e.g. `"pH5"`, matching the
        column names the pipeline tables use.
        """
        return {
            f"pH{self.ph_a:g}": self.state_a.as_dict(),
            f"pH{self.ph_b:g}": self.state_b.as_dict(),
            "d_net_charge": self.delta.d_net_charge,
            "n_charged_residues_changed": self.delta.n_charged_residues_changed,
            "changed_residues": {
                key: (qa, qb) for key, qa, qb in self.delta.changed_residues
            },
        }

    def __getitem__(self, key: str) -> object:
        """Dict-style access, for callers that expect the old dict shape."""
        return self.as_dict()[key]


# --- pdb2pqr ------------------------------------------------------------


_availability_cache: dict[str, bool] = {}


def _resolve_interpreter(interpreter: str | None) -> str:
    """The interpreter to run `pdb2pqr` with.

    Order: the explicit argument, then the :data:`PDB2PQR_ENV_VAR`
    environment variable, then the interpreter running this package.  The
    last one is the sensible default: `pdb2pqr` is a pip package, so it
    belongs in the environment that runs the pipeline.
    """
    if interpreter:
        return interpreter
    from_env = os.environ.get(PDB2PQR_ENV_VAR)
    if from_env:
        return from_env
    return sys.executable


def _interpreter_exists(interpreter: str) -> bool:
    """Whether the interpreter looks like something that can be executed."""
    if os.sep in interpreter:
        return Path(interpreter).is_file()
    from shutil import which

    return which(interpreter) is not None


def _probe(interpreter: str) -> bool:
    """Whether `pdb2pqr` can be imported by the interpreter."""
    if interpreter in _availability_cache:
        return _availability_cache[interpreter]
    try:
        result = subprocess.run(
            [interpreter, "-c", "import pdb2pqr"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        available = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        available = False
    _availability_cache[interpreter] = available
    return available


def pdb2pqr_available(interpreter: str | None = None) -> bool:
    """Whether `pdb2pqr` can be run, without running it.

    Args:
        interpreter: Interpreter to test.  Defaults to the same resolution
            order as :func:`protonate`.

    Returns:
        True when the interpreter exists and can import `pdb2pqr`.
    """
    resolved = _resolve_interpreter(interpreter)
    if not _interpreter_exists(resolved):
        return False
    return _probe(resolved)


def protonate(
    pdb: str | Path,
    ph: float,
    *,
    interpreter: str | None = None,
    workdir: str | Path | None = None,
) -> Path:
    """Protonate a structure at a given pH and return the PQR file.

    Runs `python -m pdb2pqr --with-ph <ph> --titration-state-method propka
    --keep-chain <pdb> <out>`.  PROPKA assigns the titration states, so the
    result depends on the `pdb2pqr` version and its force field - another
    reason to treat the output as a proxy and not as a prediction.

    Args:
        pdb: Input structure.
        ph: pH to protonate at.
        interpreter: Python interpreter that has `pdb2pqr` installed.
            Defaults to the `ORTHOBINDER_PDB2PQR` environment variable and
            then to the interpreter running this package.
        workdir: Directory for the output file.  A temporary directory is
            created when this is None.

    Returns:
        Path of the written PQR file.

    Raises:
        Pdb2PqrNotAvailableError: `pdb2pqr` is not available for the
            chosen interpreter.
        Pdb2PqrRunError: `pdb2pqr` ran and failed.
    """
    resolved = _resolve_interpreter(interpreter)
    if not _interpreter_exists(resolved):
        raise Pdb2PqrNotAvailableError(
            f"pdb2pqr interpreter {resolved!r} does not exist. "
            f"Pass interpreter=... or set {PDB2PQR_ENV_VAR} to a Python "
            "interpreter that has pdb2pqr installed (pip install pdb2pqr)."
        )
    if not _probe(resolved):
        raise Pdb2PqrNotAvailableError(
            f"pdb2pqr is not importable by {resolved!r}. Install it there "
            f"(pip install pdb2pqr) or set {PDB2PQR_ENV_VAR} to an "
            "interpreter that has it."
        )

    directory = (
        Path(workdir)
        if workdir is not None
        else Path(tempfile.mkdtemp(prefix="orthobinder_ph_"))
    )
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"{Path(pdb).stem}_ph{ph:g}.pqr"

    command = [
        resolved,
        "-m",
        "pdb2pqr",
        "--with-ph",
        f"{ph:g}",
        "--titration-state-method",
        "propka",
        "--keep-chain",
        str(pdb),
        str(out),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        detail = (result.stderr or result.stdout or "").strip()[-300:]
        raise Pdb2PqrRunError(
            f"pdb2pqr failed at pH {ph:g} (exit code {result.returncode}): {detail}"
        )
    return out


# --- PQR parsing --------------------------------------------------------

_RESNUM_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def _parse_resnum(token: str) -> int | None:
    """Residue number of a PQR field, or None when it is not a number.

    PQR residue numbers may carry an insertion code (`"12A"`); the numeric
    part is kept and the code ignored.
    """
    match = _RESNUM_RE.match(token.strip())
    if match is None:
        return None
    return int(match.group(1))


def _parse_pqr_fields(tokens: Sequence[str]) -> tuple[str, int, str, float] | None:
    """Extract (chain, resnum, resname, charge) from split PQR fields.

    The PQR layout is
    `record serial atomName resName [chainID] resSeq X Y Z charge radius`,
    whitespace separated (the APBS format, which is what `pdb2pqr` writes).
    The chain ID is optional, so the record is anchored from the right: the
    trailing numbers are `X Y Z charge` (plus a radius when the file has
    one), and what is left over decides whether a chain ID was present.

    Returns None when the line does not look like a PQR atom record.
    """
    if len(tokens) < 9 or tokens[0] not in ("ATOM", "HETATM"):
        return None
    for tail_size in (5, 4):
        if len(tokens) <= 4 + tail_size:
            continue
        tail = tokens[-tail_size:]
        try:
            numbers = [float(value) for value in tail]
        except ValueError:
            continue
        head = tokens[:-tail_size]
        if len(head) < 5:
            continue
        resname = head[3]
        middle = head[4:]
        if len(middle) == 1:
            chain, resnum = "", _parse_resnum(middle[0])
        elif len(middle) == 2:
            if _parse_resnum(middle[0]) is not None:
                chain, resnum = "", _parse_resnum(middle[0])
            else:
                chain, resnum = middle[0], _parse_resnum(middle[1])
        else:
            continue
        if resnum is None:
            continue
        return chain, resnum, resname, numbers[3]
    return None


def _parse_pqr_columns(line: str) -> tuple[str, int, str, float] | None:
    """Fallback parser for fixed-column PQR files.

    Reads the canonical columns: residue name 18-20, chain ID 22, residue
    number 23-26, charge 55-62.  Used only when the whitespace parse fails.
    """
    if len(line) < 62:
        return None
    resname = line[17:20].strip()
    chain = line[21].strip()
    resnum = _parse_resnum(line[22:26])
    if resnum is None or not resname:
        return None
    try:
        charge = float(line[54:62])
    except ValueError:
        return None
    return chain, resnum, resname, charge


def _parse_pqr_line(line: str) -> tuple[str, int, str, float] | None:
    """Extract (chain, resnum, resname, charge) from one PQR line.

    Both readings of the file are tried: the whitespace split, which every
    PQR writer can produce, and the fixed columns, which is what
    `pdb2pqr` writes by default.  When both succeed they must agree on the
    residue and its charge; only then is the fixed-column chain ID trusted,
    because a blank chain column there is unambiguous while the whitespace
    split cannot tell a blank chain from a missing one.
    """
    by_fields = _parse_pqr_fields(line.split())
    by_columns = _parse_pqr_columns(line)
    if by_columns is None:
        return by_fields
    if by_fields is None:
        return by_columns
    if by_columns[1:] != by_fields[1:]:
        # The two layouts disagree, so they are not two readings of the same
        # record: trust the whitespace split, which is the common format.
        return by_fields
    chain = by_fields[0] or by_columns[0]
    return (chain, by_fields[1], by_fields[2], by_fields[3])


def parse_pqr_charges(pqr: str | Path) -> dict[tuple[str, int, str], float]:
    """Sum the atomic charges of a PQR file per residue.

    Args:
        pqr: Path of the PQR file.

    Returns:
        Mapping `{(chain, resnum, resname): charge}` with the charges of
        the residues summed over their atoms.  Only ATOM and HETATM records
        are read.

    Note:
        The charge is the field before the radius in the PQR layout
        `... X Y Z charge radius`.  The reference implementation indexed the
        radius instead, which made every residue charge positive and the
        whole pH comparison meaningless; this parser reads the charge.
    """
    charges: dict[tuple[str, int, str], float] = {}
    text = Path(pqr).read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        parsed = _parse_pqr_line(line)
        if parsed is None:
            continue
        chain, resnum, resname, charge = parsed
        key = (chain, resnum, resname)
        charges[key] = charges.get(key, 0.0) + charge
    return charges


# --- charge aggregation -------------------------------------------------


def summarize_interface_charges(
    charges: Mapping[tuple[str, int, str], float],
    residues: Iterable[tuple[str, int, str]],
    *,
    ph: float = 0.0,
    ionizable: frozenset[str] = IONIZABLE,
    buried: Iterable[tuple[str, int]] = (),
) -> PhInterface:
    """Charge bookkeeping over a set of interface residues.

    Pure function: it turns a per-residue charge table and a list of
    interface residues into the summary.  No structure and no `pdb2pqr`
    involved, which is what makes the interesting part testable without the
    external tool.

    Args:
        charges: Per-residue charges as returned by
            :func:`parse_pqr_charges`.
        residues: The interface residues as `(chain, resnum, resname)`
            triples, both sides of the interface.
        ph: The pH the charges belong to.
        ionizable: Residue names that count as ionisable.
        buried: The `(chain, resnum)` pairs that are buried in the
            complex.

    Returns:
        A :class:`PhInterface`.
    """
    by_position: dict[tuple[str, int], float] = {}
    for (chain, resnum, _resname), charge in charges.items():
        key = (chain, resnum)
        by_position[key] = by_position.get(key, 0.0) + charge

    buried_positions = {(str(chain), int(resnum)) for chain, resnum in buried}
    buried_keys = {f"{chain}:{resnum}" for chain, resnum in buried_positions}

    per_residue: dict[str, float] = {}
    for chain, resnum, resname in residues:
        if resname not in ionizable:
            continue
        charge = round(by_position.get((chain, resnum), 0.0), 2)
        per_residue[f"{chain}:{resnum}:{resname}"] = charge

    positive = sum(charge for charge in per_residue.values() if charge > 0)
    negative = sum(charge for charge in per_residue.values() if charge < 0)
    buried_count = sum(
        1 for key in per_residue if key.rsplit(":", 1)[0] in buried_keys
    )
    return PhInterface(
        pH=float(ph),
        n_interface_ionizable=len(per_residue),
        net_charge=round(positive + negative, 2),
        per_residue_charge=per_residue,
        positive_charge=round(positive, 2),
        negative_charge=round(negative, 2),
        buried_ionizable=buried_count,
    )


def compare_interface_states(
    state_a: PhInterface,
    state_b: PhInterface,
    *,
    threshold: float = CHARGE_CHANGE_THRESHOLD,
) -> PhDelta:
    """Compare the interface charge of two pH states.

    A residue counts as changed when its charge moves by more than
    `threshold` (0.5 elementary charges by default, i.e. roughly one
    proton).  The changed residues are returned **sorted**, so the result
    does not depend on set iteration order.

    Args:
        state_a: The first state.
        state_b: The second state.
        threshold: Charge change above which a residue counts as changed.

    Returns:
        A :class:`PhDelta`.
    """
    keys = set(state_a.per_residue_charge) | set(state_b.per_residue_charge)
    changed: list[tuple[str, float, float]] = []
    for key in keys:
        charge_a = state_a.per_residue_charge.get(key, 0.0)
        charge_b = state_b.per_residue_charge.get(key, 0.0)
        if abs(charge_b - charge_a) > threshold:
            changed.append((key, charge_a, charge_b))
    changed.sort()
    return PhDelta(
        d_net_charge=round(abs(state_b.net_charge - state_a.net_charge), 2),
        n_charged_residues_changed=len(changed),
        changed_residues=tuple(changed),
    )


# --- interface analysis -------------------------------------------------


def _residue_names(atoms: struc.AtomArray) -> dict[tuple[str, int], str]:
    """Residue name of every residue, keyed by (chain, resnum)."""
    require_biotite()
    names: dict[tuple[str, int], str] = {}
    for start in struc.get_residue_starts(atoms):
        atom = atoms[int(start)]
        key = (str(atom.chain_id), int(atom.res_id))
        names[key] = str(atom.res_name).strip().upper()
    return names


def _default_binder_chains(atoms: struc.AtomArray) -> list[str]:
    """The binder chains when the caller does not name them.

    The lexicographically last chain is taken to be the binder, which is the
    convention of the reference pipeline (BindCraft and RFdiffusion both
    write target first, binder last).  Name the chains explicitly for a
    multi-chain target: a wrong split turns an interface score into a
    self-score.
    """
    require_biotite()
    chains = sorted({str(chain) for chain in struc.get_chains(atoms)})
    return chains[-1:]


def _select(atoms: struc.AtomArray, chains: Sequence[str]) -> struc.AtomArray:
    """Atoms of the given chains."""
    parts = [select_chain(atoms, chain) for chain in chains]
    return parts[0] if len(parts) == 1 else struc.concatenate(parts)


def _interface_residues(
    atoms: struc.AtomArray,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
) -> list[tuple[str, int, str]]:
    """The interface residues of both sides, as (chain, resnum, resname)."""
    require_biotite()
    present = {str(chain) for chain in struc.get_chains(atoms)}
    for chains, role in ((target_chains, "target"), (binder_chains, "binder")):
        missing = [chain for chain in chains if chain not in present]
        if missing:
            raise KeyError(
                f"{role} chain(s) {missing} not present (have: {sorted(present)})"
            )

    target = _select(atoms, target_chains)
    binder = _select(atoms, binder_chains)
    target_keys, binder_keys = interface_residue_keys(
        target, binder, contact_cutoff=INTERFACE_CUTOFF
    )
    names = _residue_names(atoms)
    residues: list[tuple[str, int, str]] = []
    for key in list(target_keys) + list(binder_keys):
        resname = names.get((key.chain, key.res_id))
        if resname is None:
            continue
        residues.append((key.chain, key.res_id, resname))
    return residues


def _buried_positions(
    atoms: struc.AtomArray,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
) -> set[tuple[str, int]]:
    """The (chain, resnum) pairs of the buried binder residues."""
    require_biotite()
    target = _select(atoms, target_chains)
    binder = _select(atoms, binder_chains)
    return {(key.chain, key.res_id) for key in buried_binder_residues(target, binder)}


def analyze_interface_at_ph(
    pdb: str | Path,
    ph: float,
    *,
    binder_chains: Sequence[str] | None = None,
    target_chains: Sequence[str] | None = None,
    interpreter: str | None = None,
    workdir: str | Path | None = None,
    ph_cache: dict[float, dict[tuple[str, int, str], float]] | None = None,
) -> PhInterface:
    """Interface charge of a complex at one pH.

    The complex is protonated at `ph`, the PQR is parsed, and the ionisable
    residues that sit at the interface (both sides, within
    :data:`INTERFACE_CUTOFF`) are reported with their charges and the
    totals.

    **This is a ranking proxy, not an affinity prediction** - see the module
    docstring.

    Args:
        pdb: The complex.
        ph: pH to evaluate at.
        binder_chains: The binder chains.  Defaults to the lexicographically
            last chain of the file.
        target_chains: The target chains.  Defaults to every chain that is
            not a binder chain.
        interpreter: Interpreter that has `pdb2pqr` installed.
        workdir: Directory for the intermediate PQR file.
        ph_cache: Cache of parsed charges per pH.  Pass the same dict to
            several calls to protonate each pH only once.

    Returns:
        A :class:`PhInterface`.
    """
    atoms = read_structure(pdb)
    if binder_chains is None:
        binder_chains = _default_binder_chains(atoms)
    binder_chains = list(binder_chains)
    if target_chains is None:
        present = {str(chain) for chain in struc.get_chains(atoms)}
        target_chains = sorted(present - set(binder_chains))

    if ph_cache is not None and ph in ph_cache:
        charges = ph_cache[ph]
    else:
        pqr = protonate(pdb, ph, interpreter=interpreter, workdir=workdir)
        charges = parse_pqr_charges(pqr)
        if ph_cache is not None:
            ph_cache[ph] = charges

    residues = _interface_residues(atoms, target_chains, binder_chains)
    buried = _buried_positions(atoms, target_chains, binder_chains)
    return summarize_interface_charges(charges, residues, ph=ph, buried=buried)


def ph_sensitivity(
    pdb: str | Path,
    ph_a: float,
    ph_b: float,
    *,
    binder_chains: Sequence[str] | None = None,
    target_chains: Sequence[str] | None = None,
    interpreter: str | None = None,
    workdir: str | Path | None = None,
    ph_cache: dict[float, dict[tuple[str, int, str], float]] | None = None,
) -> PhSensitivity:
    """How much the interface charge moves between two pH values.

    **This is a ranking proxy, not an affinity prediction** - a design whose
    interface charge is stable over the pH range is *more likely* to behave
    consistently, which is not the same as binding more strongly.

    Args:
        pdb: The complex.
        ph_a: The first pH.
        ph_b: The second pH.
        binder_chains: The binder chains.
        target_chains: The target chains.
        interpreter: Interpreter that has `pdb2pqr` installed.
        workdir: Directory for the intermediate PQR files.
        ph_cache: Cache of parsed charges per pH.

    Returns:
        A :class:`PhSensitivity` with both states and the delta.
    """
    cache = ph_cache if ph_cache is not None else {}
    state_a = analyze_interface_at_ph(
        pdb,
        ph_a,
        binder_chains=binder_chains,
        target_chains=target_chains,
        interpreter=interpreter,
        workdir=workdir,
        ph_cache=cache,
    )
    state_b = analyze_interface_at_ph(
        pdb,
        ph_b,
        binder_chains=binder_chains,
        target_chains=target_chains,
        interpreter=interpreter,
        workdir=workdir,
        ph_cache=cache,
    )
    delta = compare_interface_states(state_a, state_b)
    return PhSensitivity(
        ph_a=float(ph_a),
        ph_b=float(ph_b),
        state_a=state_a,
        state_b=state_b,
        delta=delta,
    )
