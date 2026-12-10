"""Interface geometry of a predicted complex.

"Model-independent" means: nothing in here needs a confidence model, a
sequence model or a target database. Give it the coordinates of the target and
of the designed binder and it reports how much surface the two bury in each
other, which residues touch, where the steric conflicts are and whether the
declared hotspots are covered.

Conventions, reproduced from the reference implementation:

* Heavy atoms only. Hydrogens and deuteriums are dropped before anything is
  measured; they are missing from most predicted structures anyway, and their
  radii would make the numbers depend on the modelling program.
* Surface areas come from the Shrake-Rupley algorithm (biotite ``sasa``) with
  a 1.4 A probe radius and element-based van der Waals radii ("Single"). The
  buried area is ``SASA(target) + SASA(binder) - SASA(complex)``.
* A contact is a cross-side heavy-atom distance *strictly below* the cutoff,
  aggregated to residue pairs.
* Chain assignment is always explicit. There is no "the last chain is the
  binder" heuristic here: a wrong split silently turns an interface score into
  a self-score, so the caller names the binder chains.

The surface areas are estimates: biotite samples a fixed set of points on
each atom's expanded sphere, so they carry roughly one percent of noise and
they are not exactly rotation-equivariant. A rotated copy of a complex
therefore reproduces the areas to about one percent, while every
distance-based metric is reproduced exactly.

Two failure modes are surfaced rather than hidden:

* A negative :attr:`InterfaceMetrics.interface_area` means the coordinates
  are broken or the chains were split the wrong way round. The value is
  reported as it is (never clamped to zero) and a
  :class:`NegativeInterfaceAreaWarning` is raised.
* A backbone-only structure (the raw output of a backbone generator) has
  systematically low buried area and no side-chain polar contacts. Such a
  design must be flagged by the caller - see :func:`is_backbone_only` -
  instead of being ranked next to all-atom designs.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

try:  # biotite is an optional extra: the package must import without it.
    import biotite.structure as struc

    _HAVE_BIOTITE = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    struc = None  # type: ignore[assignment]
    _HAVE_BIOTITE = False

from .structure import ResidueKey, is_backbone_only, require_biotite, split_complex

__all__ = [
    "BURIED_ABSOLUTE_SASA",
    "BURIED_RELATIVE_SASA",
    "CLASH_CUTOFF",
    "CONTACT_CUTOFF",
    "HBOND_CUTOFF",
    "HOTSPOT_CUTOFF",
    "POLAR_ATOM_NAMES",
    "SASA_PROBE_RADIUS",
    "VDW_RADII",
    "InterfaceMetrics",
    "NegativeInterfaceAreaWarning",
    "buried_binder_residues",
    "interface_residue_keys",
    "is_backbone_only",
    "residue_sasa",
    "score_complex",
    "score_interface",
]


# Cross-side heavy-atom distance below which two residues count as touching.
CONTACT_CUTOFF = 5.0
# Cross-side heavy-atom distance below which a pair counts as a hard clash.
CLASH_CUTOFF = 2.0
# Cross-side polar-atom distance used as a hydrogen-bond proxy.
HBOND_CUTOFF = 3.5
# Distance below which a binder atom is considered to touch a hotspot residue.
HOTSPOT_CUTOFF = 5.0
# Probe radius of the Shrake-Rupley surface-area calculation.
SASA_PROBE_RADIUS = 1.4
# van der Waals radii of the surface-area calculation: element based.
VDW_RADII = "Single"
# Relative SASA drop (free -> bound) above which a binder residue is buried.
BURIED_RELATIVE_SASA = 0.5
# Absolute bound SASA below which a binder residue is buried regardless.
BURIED_ABSOLUTE_SASA = 1.0
# Atom names treated as polar for the hydrogen-bond proxy.
POLAR_ATOM_NAMES = frozenset({"N", "O", "OXT"})


class NegativeInterfaceAreaWarning(UserWarning):
    """Warned when the buried surface area came out negative.

    That means broken coordinates or a wrong chain split, not a small
    interface. The value is still reported (never clamped), so the caller can
    decide whether to drop the design.
    """


@dataclass(frozen=True)
class InterfaceMetrics:
    """Interface geometry of one predicted complex.

    The ten scalar fields are the ones a design table needs; the two residue
    tuples are the interface itself, for stages that have to act on specific
    residues (design the interface, report contacts, renumber a design).

    Attributes:
        interface_area: Buried surface area in A^2, that is
            ``SASA(target) + SASA(binder) - SASA(complex)``, rounded to one
            decimal. Negative means bad coordinates or a wrong chain split.
        interface_area_frac: ``interface_area`` divided by the free surface
            area of the binder alone, rounded to four decimals. 0 when the
            binder has no surface at all. The ratio can exceed 1 when the two
            sides bury each other as well - the reference formula counts that
            burial too, and it is not clamped.
        n_contact_pairs: Number of distinct (target residue, binder residue)
            pairs with at least one cross-side heavy-atom distance below
            :data:`CONTACT_CUTOFF`.
        n_interface_residues: Number of binder residues that take part in at
            least one such contact.
        frac_binder_buried: Binder residues that are both buried and in
            contact, divided by all binder residues, rounded to four decimals.
            A binder residue counts as buried when its surface drops by at
            least :data:`BURIED_RELATIVE_SASA` relative to the free binder, or
            when its surface in the complex is below
            :data:`BURIED_ABSOLUTE_SASA` A^2; it counts as in contact when it
            has a cross-side heavy-atom pair below :data:`CONTACT_CUTOFF`.
        n_hbonds: Number of cross-side N/O/OXT atom pairs closer than
            :data:`HBOND_CUTOFF`. **This is a distance-only proxy, not a
            hydrogen-bond count** - see the note in
            :func:`score_interface`.
        n_clashes: Number of cross-side heavy-atom pairs closer than
            :data:`CLASH_CUTOFF`. A good design has none.
        hotspot_fraction: Fraction of declared hotspots that were hit,
            rounded to four decimals, or None when no hotspots were declared.
        n_hotspots_hit: Number of declared hotspots that were hit, or None
            when no hotspots were declared.
        n_hotspots_total: Number of declared hotspots, or None when no
            hotspots were declared. This counts *declared* hotspots, including
            ones whose residue is absent from the structure: a typo lowers
            the fraction instead of quietly vanishing.
        target_interface_residues: Target residues that take part in a
            contact, sorted.
        binder_interface_residues: Binder residues that take part in a
            contact, sorted.
    """

    interface_area: float
    interface_area_frac: float
    n_contact_pairs: int
    n_interface_residues: int
    frac_binder_buried: float
    n_hbonds: int
    n_clashes: int
    hotspot_fraction: float | None
    n_hotspots_hit: int | None
    n_hotspots_total: int | None
    target_interface_residues: tuple[ResidueKey, ...] = ()
    binder_interface_residues: tuple[ResidueKey, ...] = ()

    SCALAR_FIELDS: ClassVar[tuple[str, ...]] = (
        "interface_area",
        "interface_area_frac",
        "n_contact_pairs",
        "n_interface_residues",
        "frac_binder_buried",
        "n_hbonds",
        "n_clashes",
        "hotspot_fraction",
        "n_hotspots_hit",
        "n_hotspots_total",
    )

    @property
    def has_negative_area(self) -> bool:
        """True when the buried area came out negative (bad data, not a small
        interface)."""
        return self.interface_area < 0.0

    def as_dict(self) -> dict[str, object]:
        """Every field as a plain dict, residue tuples included."""
        return asdict(self)

    def as_row(self) -> dict[str, object]:
        """Only the scalar metrics, ready to be written into a table row."""
        return {name: getattr(self, name) for name in self.SCALAR_FIELDS}


def _heavy_atoms(atoms: struc.AtomArray) -> struc.AtomArray:
    """Drop hydrogens and deuteriums; keep everything else."""
    if "element" not in atoms.get_annotation_categories():
        raise ValueError(
            "element annotation is required: the surface-area calculation "
            "needs van der Waals radii per element"
        )
    element = np.char.upper(np.asarray(atoms.element, dtype=str))
    keep = ~np.isin(element, ["H", "D"])
    return atoms[keep]


def _atom_residue_keys(atoms: struc.AtomArray) -> list[ResidueKey]:
    """One residue key per atom, in file order."""
    keys: list[ResidueKey] = []
    starts = struc.get_residue_starts(atoms)
    has_ins = "ins_code" in atoms.get_annotation_categories()
    for index, start in enumerate(starts):
        end = int(starts[index + 1]) if index + 1 < len(starts) else len(atoms)
        atom = atoms[start]
        ins_code = str(atom.ins_code).strip() if has_ins else ""
        key = ResidueKey(str(atom.chain_id), int(atom.res_id), ins_code)
        keys.extend([key] * (end - int(start)))
    return keys


def _group_sasa(
    keys: Sequence[ResidueKey],
    per_atom_sasa: np.ndarray,
) -> dict[ResidueKey, float]:
    """Sum per-atom surface areas into per-residue surface areas."""
    grouped: dict[ResidueKey, float] = {}
    for key, value in zip(keys, per_atom_sasa, strict=True):
        grouped[key] = grouped.get(key, 0.0) + float(value)
    return grouped


def _sasa(
    atoms: struc.AtomArray,
    probe_radius: float,
    vdw_radii: str,
) -> np.ndarray:
    """Per-atom solvent-accessible surface area in A^2."""
    try:
        return struc.sasa(atoms, probe_radius=probe_radius, vdw_radii=vdw_radii)
    except ValueError as error:  # pragma: no cover - depends on the input
        raise ValueError(f"surface area calculation failed: {error}") from error


def _combine(target: struc.AtomArray, binder: struc.AtomArray) -> struc.AtomArray:
    """Put both sides into one atom array, for the complex surface area."""
    try:
        return struc.concatenate([target, binder])
    except Exception:  # pragma: no cover - only for foreign atom arrays
        pass
    length = len(target) + len(binder)
    combined = struc.AtomArray(length)
    combined.coord = np.concatenate([target.coord, binder.coord])
    for category, default in (
        ("chain_id", "A"),
        ("res_id", 1),
        ("ins_code", ""),
        ("res_name", "GLY"),
        ("atom_name", "CA"),
        ("element", "C"),
    ):
        parts = []
        for array in (target, binder):
            if category in array.get_annotation_categories():
                parts.append(np.asarray(getattr(array, category)))
            else:
                parts.append(np.full(len(array), default))
        combined.set_annotation(category, np.concatenate(parts))
    combined.hetero = np.zeros(length, dtype=bool)
    return combined


def _distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All-pairs distances between two coordinate sets."""
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _as_residue_key(
    hotspot: ResidueKey | Mapping[str, object] | Sequence[object],
) -> ResidueKey:
    """Read a hotspot declaration.

    Accepted forms: a :class:`~orthobinder.core.structure.ResidueKey`, a mapping
    with ``chain`` and ``resnum`` (or ``res_id``) - the shape used by the
    campaign configuration files - or a ``(chain, res_id)`` /
    ``(chain, res_id, ins_code)`` tuple.
    """
    if isinstance(hotspot, ResidueKey):
        return hotspot
    if isinstance(hotspot, Mapping):
        chain = hotspot.get("chain")
        res_id = hotspot.get("resnum", hotspot.get("res_id"))
        if chain is None or res_id is None:
            raise ValueError(
                f"hotspot {hotspot!r} needs a chain and a residue number"
            )
        ins_code = str(hotspot.get("ins_code", "") or "").strip()
        return ResidueKey(str(chain), int(res_id), ins_code)
    if isinstance(hotspot, (tuple, list)) and 2 <= len(hotspot) <= 3:
        ins_code = str(hotspot[2]).strip() if len(hotspot) == 3 else ""
        return ResidueKey(str(hotspot[0]), int(hotspot[1]), ins_code)
    raise TypeError(f"cannot read a hotspot declaration from {hotspot!r}")


def _residue_mask(atoms: struc.AtomArray, key: ResidueKey) -> np.ndarray:
    """Boolean mask of the atoms of one residue.

    The insertion code is only compared when the declaration carries one:
    a hotspot written without an insertion code must still match the residue
    it names.
    """
    chain = np.array([str(value) for value in atoms.chain_id]) == key.chain
    res_id = np.array([int(value) for value in atoms.res_id]) == key.res_id
    mask = chain & res_id
    if key.ins_code:
        has_ins = "ins_code" in atoms.get_annotation_categories()
        if has_ins:
            ins = np.array([str(value).strip() for value in atoms.ins_code]) == key.ins_code
            mask &= ins
    return mask


def _validate_cutoff(name: str, value: float) -> float:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return float(value)


def residue_sasa(
    atoms: struc.AtomArray,
    *,
    probe_radius: float = SASA_PROBE_RADIUS,
    vdw_radii: str = VDW_RADII,
) -> dict[ResidueKey, float]:
    """Per-residue solvent-accessible surface area in A^2.

    The atoms are measured on their own, that is in the free (unbound) state.
    Use :func:`buried_binder_residues` for the bound state of a binder.
    """
    require_biotite()
    heavy = _heavy_atoms(atoms)
    if len(heavy) == 0:
        return {}
    per_atom = _sasa(heavy, probe_radius, vdw_radii)
    return _group_sasa(_atom_residue_keys(heavy), per_atom)


def interface_residue_keys(
    target: struc.AtomArray,
    binder: struc.AtomArray,
    *,
    contact_cutoff: float = CONTACT_CUTOFF,
) -> tuple[tuple[ResidueKey, ...], tuple[ResidueKey, ...]]:
    """Residues that touch across the interface.

    Returns ``(target_keys, binder_keys)``, each sorted. A residue is in the
    list when any of its heavy atoms is closer than ``contact_cutoff`` to a
    heavy atom of the other side.
    """
    require_biotite()
    _validate_cutoff("contact_cutoff", contact_cutoff)
    tgt = _heavy_atoms(target)
    bnd = _heavy_atoms(binder)
    if len(tgt) == 0 or len(bnd) == 0:
        return ((), ())
    distances = _distance_matrix(np.asarray(tgt.coord), np.asarray(bnd.coord))
    close = distances < contact_cutoff
    if not close.any():
        return ((), ())
    tgt_keys = _atom_residue_keys(tgt)
    bnd_keys = _atom_residue_keys(bnd)
    tgt_index, bnd_index = np.nonzero(close)
    return (
        tuple(sorted({tgt_keys[i] for i in tgt_index})),
        tuple(sorted({bnd_keys[j] for j in bnd_index})),
    )


def buried_binder_residues(
    target: struc.AtomArray,
    binder: struc.AtomArray,
    *,
    buried_relative_sasa: float = BURIED_RELATIVE_SASA,
    buried_absolute_sasa: float = BURIED_ABSOLUTE_SASA,
    probe_radius: float = SASA_PROBE_RADIUS,
    vdw_radii: str = VDW_RADII,
) -> frozenset[ResidueKey]:
    """Binder residues that the target buries in the complex.

    A binder residue is buried when its surface area drops by at least
    ``buried_relative_sasa`` relative to the free binder, or when its surface
    area in the complex is below ``buried_absolute_sasa`` A^2.
    """
    require_biotite()
    tgt = _heavy_atoms(target)
    bnd = _heavy_atoms(binder)
    if len(tgt) == 0 or len(bnd) == 0:
        return frozenset()
    bnd_keys = _atom_residue_keys(bnd)
    per_atom_free = _sasa(bnd, probe_radius, vdw_radii)
    per_atom_bound = _sasa(_combine(tgt, bnd), probe_radius, vdw_radii)[len(tgt) :]
    free_by_residue = _group_sasa(bnd_keys, per_atom_free)
    bound_by_residue = _group_sasa(bnd_keys, per_atom_bound)
    buried: set[ResidueKey] = set()
    for key, free in free_by_residue.items():
        if free <= 0.0:
            continue
        bound = bound_by_residue.get(key, 0.0)
        if (free - bound) / free >= buried_relative_sasa or bound < buried_absolute_sasa:
            buried.add(key)
    return frozenset(buried)


def score_interface(
    target: struc.AtomArray,
    binder: struc.AtomArray,
    hotspots: Sequence[ResidueKey | Mapping[str, object] | Sequence[object]] | None = None,
    *,
    additional_atoms: struc.AtomArray | None = None,
    contact_cutoff: float = CONTACT_CUTOFF,
    clash_cutoff: float = CLASH_CUTOFF,
    hbond_cutoff: float = HBOND_CUTOFF,
    hotspot_cutoff: float = HOTSPOT_CUTOFF,
    buried_relative_sasa: float = BURIED_RELATIVE_SASA,
    buried_absolute_sasa: float = BURIED_ABSOLUTE_SASA,
    probe_radius: float = SASA_PROBE_RADIUS,
    vdw_radii: str = VDW_RADII,
) -> InterfaceMetrics:
    """All interface metrics of one predicted complex.

    Args:
        target: Atoms of the target side of the complex.
        binder: Atoms of the designed binder side of the complex.
        hotspots: Hotspot declarations, one per residue of the target that
            the design is supposed to cover. Each is a
            :class:`~orthobinder.core.structure.ResidueKey`, a mapping with
            ``chain`` and ``resnum``, or a ``(chain, res_id)`` tuple. A
            hotspot counts as hit when the closest binder heavy atom is
            closer than ``hotspot_cutoff`` to any heavy atom of that target
            residue. Declared hotspots whose residue is not in the structure
            count towards the total but can never be hit, so a typo lowers
            ``hotspot_fraction`` instead of disappearing.
        additional_atoms: Atoms that belong to the complex but to neither
            side - a ligand, a cofactor, a third chain. They count towards the
            surface of the complex but not towards the free surfaces of the
            two sides, exactly as in the reference implementation. A complex
            with such atoms can therefore produce a negative interface area:
            that is not a small interface but a chain split that does not
            describe the complex, and the caller has to fix it.
        contact_cutoff: Cross-side heavy-atom distance for a contact, in A.
        clash_cutoff: Cross-side heavy-atom distance for a hard clash, in A.
        hbond_cutoff: Cross-side polar-atom distance for the hydrogen-bond
            proxy, in A.
        hotspot_cutoff: Distance for a hotspot to count as hit, in A.
        buried_relative_sasa: Relative surface-area drop that buries a binder
            residue.
        buried_absolute_sasa: Absolute bound surface area, in A^2, that buries
            a binder residue regardless of the relative drop.
        probe_radius: Probe radius of the surface-area calculation, in A.
        vdw_radii: van der Waals radii of the surface-area calculation.

    Returns:
        An :class:`InterfaceMetrics` with every metric.

    Note:
        ``n_hbonds`` is a distance-only proxy: it counts cross-side N/O/OXT
        atom pairs below the cutoff, with no donor/acceptor typing, no angle
        criterion and no protonation state. It is a rough polar-contact
        count for ranking designs, **not** a hydrogen-bond count. A
        backbone-only structure has no side-chain polar atoms, so it reports
        systematically fewer polar contacts than an all-atom design with the
        same backbone.
    """
    require_biotite()
    _validate_cutoff("contact_cutoff", contact_cutoff)
    _validate_cutoff("clash_cutoff", clash_cutoff)
    _validate_cutoff("hbond_cutoff", hbond_cutoff)
    _validate_cutoff("hotspot_cutoff", hotspot_cutoff)

    tgt = _heavy_atoms(target)
    bnd = _heavy_atoms(binder)
    if len(tgt) == 0:
        raise ValueError("target has no heavy atoms")
    if len(bnd) == 0:
        raise ValueError("binder has no heavy atoms")

    tgt_keys = _atom_residue_keys(tgt)
    bnd_keys = _atom_residue_keys(bnd)

    # --- surface area -------------------------------------------------
    per_atom_target = _sasa(tgt, probe_radius, vdw_radii)
    per_atom_binder = _sasa(bnd, probe_radius, vdw_radii)
    complex_atoms = _combine(tgt, bnd)
    if additional_atoms is not None:
        extra = _heavy_atoms(additional_atoms)
        if len(extra) > 0:
            complex_atoms = _combine(complex_atoms, extra)
    per_atom_complex = _sasa(complex_atoms, probe_radius, vdw_radii)
    binder_free_sasa = float(per_atom_binder.sum())
    free_sasa = float(per_atom_target.sum()) + binder_free_sasa
    bound_sasa = float(per_atom_complex.sum())
    delta = free_sasa - bound_sasa
    if delta < 0.0:
        warnings.warn(
            f"negative interface area ({delta:.1f} A^2): the coordinates are "
            "broken, or the chains were split in a way that does not describe "
            "the complex",
            NegativeInterfaceAreaWarning,
            stacklevel=2,
        )

    # --- buried binder residues ---------------------------------------
    free_by_residue = _group_sasa(bnd_keys, per_atom_binder)
    bound_by_residue = _group_sasa(
        bnd_keys, per_atom_complex[len(tgt) : len(tgt) + len(bnd)]
    )
    buried: set[ResidueKey] = set()
    for key, free in free_by_residue.items():
        if free <= 0.0:
            continue
        bound = bound_by_residue.get(key, 0.0)
        if (free - bound) / free >= buried_relative_sasa or bound < buried_absolute_sasa:
            buried.add(key)
    n_binder_residues = len(free_by_residue)

    # --- contacts ------------------------------------------------------
    distances = _distance_matrix(np.asarray(tgt.coord), np.asarray(bnd.coord))
    close = distances < contact_cutoff
    tgt_index, bnd_index = np.nonzero(close)
    contact_pairs = {
        (tgt_keys[i], bnd_keys[j]) for i, j in zip(tgt_index, bnd_index, strict=True)
    }
    target_residues = tuple(sorted({key for key, _ in contact_pairs}))
    binder_residues = tuple(sorted({key for _, key in contact_pairs}))

    # The metric counts binder residues that are both buried *and* in contact.
    # A residue can lose surface area to target atoms 5-6 A away - the probe
    # radius plus two van der Waals radii reaches further than the contact
    # cutoff - so counting every buried residue would report interface
    # residues the contact definition does not agree with.
    buried_in_contact = buried & set(binder_residues)
    frac_binder_buried = (
        len(buried_in_contact) / n_binder_residues if n_binder_residues else 0.0
    )

    # --- polar contacts and clashes -------------------------------------
    polar_target = np.nonzero(np.isin(_atom_names(tgt), list(POLAR_ATOM_NAMES)))[0]
    polar_binder = np.nonzero(np.isin(_atom_names(bnd), list(POLAR_ATOM_NAMES)))[0]
    if len(polar_target) == 0 or len(polar_binder) == 0:
        n_hbonds = 0
    else:
        polar_distances = distances[np.ix_(polar_target, polar_binder)]
        n_hbonds = int((polar_distances < hbond_cutoff).sum())
    n_clashes = int((distances < clash_cutoff).sum())

    # --- hotspots -------------------------------------------------------
    declared = [_as_residue_key(item) for item in (hotspots or ())]
    if declared:
        nearest_binder = distances.min(axis=1)
        hits = 0
        for key in declared:
            mask = _residue_mask(tgt, key)
            if not mask.any():
                continue
            if float(nearest_binder[mask].min()) < hotspot_cutoff:
                hits += 1
        n_hotspots_total = len(declared)
        n_hotspots_hit = hits
        hotspot_fraction = hits / n_hotspots_total
    else:
        n_hotspots_total = 0
        n_hotspots_hit = 0
        hotspot_fraction = None

    return InterfaceMetrics(
        interface_area=round(delta, 1),
        interface_area_frac=round(delta / binder_free_sasa, 4) if binder_free_sasa else 0.0,
        n_contact_pairs=len(contact_pairs),
        n_interface_residues=len(binder_residues),
        frac_binder_buried=round(frac_binder_buried, 4),
        n_hbonds=n_hbonds,
        n_clashes=n_clashes,
        hotspot_fraction=None if hotspot_fraction is None else round(hotspot_fraction, 4),
        n_hotspots_hit=n_hotspots_hit if n_hotspots_total else None,
        n_hotspots_total=n_hotspots_total if n_hotspots_total else None,
        target_interface_residues=target_residues,
        binder_interface_residues=binder_residues,
    )


def score_complex(
    atoms: struc.AtomArray,
    binder_chains: Sequence[str],
    hotspots: Sequence[ResidueKey | Mapping[str, object] | Sequence[object]] | None = None,
    **kwargs: object,
) -> InterfaceMetrics:
    """Score a whole complex given the atoms and the binder chain ids.

    Every chain that is not named in ``binder_chains`` is the target. The
    binder chains must exist: a missing chain raises instead of quietly
    scoring an empty binder.

    Extra keyword arguments are passed on to :func:`score_interface`.
    """
    require_biotite()
    target, binder = split_complex(atoms, binder_chains)
    return score_interface(target, binder, hotspots, **kwargs)


def _atom_names(atoms: struc.AtomArray) -> np.ndarray:
    """Upper-case atom names, whitespace stripped."""
    return np.array([str(name).strip().upper() for name in atoms.atom_name])