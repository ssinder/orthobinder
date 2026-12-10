"""Conservation across a target's variants: which residues are shared.

A campaign often has to bind several variants of one target - a viral
lineage, a resistance mutation, a species isoform.  A binder only works
across the whole set when its interface sits on residues that are *identical*
in every variant, so the first question is: which reference positions are
conserved, and which of those are exposed on the surface?

Two things this module is deliberately strict about:

* **Positions are mapped by sequence alignment, never by residue number.**
  A variant with an insertion shifts every downstream residue number, so
  numbering-based mapping silently compares the wrong residues.  The
  aligner used here is :func:`orthobinder.core.fold.align_sequences` with
  match 2 / mismatch -1 and affine gaps (open -11, extend -1) - the same
  scoring the reference pipeline used (Biopython `PairwiseAligner` with
  the same numbers).

* **A position that is missing from a variant is skipped, and the skip is
  reported.**  A gap in the alignment means "this variant has no
  counterpart", which is not evidence of conservation.  Dropping such
  positions silently would inflate every identity score, so they are
  reported in :attr:`ConservationResult.skipped` with the reason.

Surface areas come from the package's SASA implementation
(:func:`orthobinder.core.interface.residue_sasa`), so the numbers here
match the interface geometry reported elsewhere in the pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # biotite is an optional extra: the package must import without it.
    import biotite.structure as struc

    _HAVE_BIOTITE = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    struc = None  # type: ignore[assignment]
    _HAVE_BIOTITE = False

from .fold import align_sequences
from .interface import interface_residue_keys, residue_sasa
from .structure import (
    THREE_TO_ONE,
    ResidueKey,
    read_structure,
    require_biotite,
)

__all__ = [
    "ALIGN_GAP_EXTEND",
    "ALIGN_GAP_OPEN",
    "ALIGN_MATCH",
    "ALIGN_MISMATCH",
    "CHARGE_BONUS",
    "ConservedSite",
    "ConservationResult",
    "Hotspot",
    "IDENTITY_THRESHOLD",
    "IONIZABLE",
    "IONIZABLE_BONUS",
    "InterfaceConservation",
    "SkippedSite",
    "SURFACE_SASA_THRESHOLD",
    "conserved_sites",
    "interface_conservation",
    "multi_target_hotspots",
]


# --- defaults -----------------------------------------------------------

#: Residues whose ionisation state changes with pH and whose charge is the
#: most conserved thing about a binding site across variants.
IONIZABLE = frozenset({"HIS", "ASP", "GLU", "LYS", "CYS", "TYR", "ARG"})

#: Default identity threshold: every variant must carry the reference amino
#: acid.  Lower it (0.8) to accept "conserved but not everywhere identical".
IDENTITY_THRESHOLD = 1.0

#: Default surface threshold in A^2.  A residue below this is buried and
#: cannot be reached by a binder.
SURFACE_SASA_THRESHOLD = 10.0

#: Alignment scoring used to map variant positions onto the reference.
ALIGN_MATCH = 2
ALIGN_MISMATCH = -1
ALIGN_GAP_OPEN = -11
ALIGN_GAP_EXTEND = -1

#: Bonus added for an ionisable residue when `prefer_ionizable` is set.
IONIZABLE_BONUS = 0.35

#: Extra bonus for a charged residue, by residue name.  Charged residues are
#: usually the most conserved part of a binding site and form salt bridges
#: more easily than neutral ones.
CHARGE_BONUS: Mapping[str, float] = {
    "ASP": 0.15,
    "GLU": 0.15,
    "LYS": 0.12,
    "ARG": 0.10,
}


# --- data ----------------------------------------------------------------


@dataclass(frozen=True)
class ConservedSite:
    """One reference residue that is conserved across every variant.

    Attributes:
        chain: Chain of the residue in the reference structure.
        resnum: Residue number in the reference structure.
        resname: Residue name in the reference structure.
        ins_code: Insertion code of the residue, empty when it has none.
        n_targets: Number of targets the site was compared against, i.e. the
            reference plus every variant.
        identity: Fraction of variants that carry the reference amino acid
            at this position, in [0, 1].  A site is only reported when this
            reaches `min_identity`, so for the default threshold of 1.0 it
            is always 1.0.
        sasa: Solvent-accessible surface area of the residue in the
            reference structure, in A^2.
        on_surface: True when the surface area reaches the surface
            threshold, i.e. the residue is reachable by a binder.
        is_ionizable: True for residues whose protonation state can change
            with pH.
    """

    chain: str
    resnum: int
    resname: str
    ins_code: str
    n_targets: int
    identity: float
    sasa: float
    on_surface: bool
    is_ionizable: bool

    def as_dict(self) -> dict[str, object]:
        """The site as a plain dict, rounded for reporting."""
        return {
            "chain": self.chain,
            "resnum": self.resnum,
            "resname": self.resname,
            "ins_code": self.ins_code,
            "n_targets": self.n_targets,
            "identity": round(self.identity, 3),
            "sasa": round(self.sasa, 1),
            "on_surface": self.on_surface,
            "is_ionizable": self.is_ionizable,
        }


@dataclass(frozen=True)
class SkippedSite:
    """A reference position that could not be called a conserved site.

    Attributes:
        chain: Chain of the residue in the reference structure.
        resnum: Residue number in the reference structure.
        resname: Residue name in the reference structure.
        ins_code: Insertion code of the residue, empty when it has none.
        reason: Why the position was skipped.  `"missing_in_variant"` means
            at least one variant has no counterpart for the position (an
            alignment gap); `"identity_below_threshold"` means the position
            is present in every variant but not identical enough;
            `"no_variants"` means there was no variant to compare against.
        identity: Identity of the position, when it could be computed.
        missing_in: The variants in which the position is absent.
    """

    chain: str
    resnum: int
    resname: str
    ins_code: str
    reason: str
    identity: float | None = None
    missing_in: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        """The skipped position as a plain dict."""
        return {
            "chain": self.chain,
            "resnum": self.resnum,
            "resname": self.resname,
            "ins_code": self.ins_code,
            "reason": self.reason,
            "identity": None if self.identity is None else round(self.identity, 3),
            "missing_in": list(self.missing_in),
        }


@dataclass(frozen=True)
class ConservationResult:
    """The outcome of comparing a reference structure with its variants.

    Attributes:
        reference: Path of the reference structure.
        variants: Paths of the variant structures, in the order they were
            given.
        sites: Conserved positions, in reference file order.
        skipped: Reference positions that were not called conserved, with
            the reason.  Skipped positions are *not* counted as conserved.
        min_identity: Identity threshold that was applied.
        sasa_threshold: Surface threshold that was applied, in A^2.
    """

    reference: str
    variants: tuple[str, ...]
    sites: tuple[ConservedSite, ...]
    skipped: tuple[SkippedSite, ...]
    min_identity: float
    sasa_threshold: float

    @property
    def n_sites(self) -> int:
        """Number of conserved positions."""
        return len(self.sites)

    @property
    def n_skipped(self) -> int:
        """Number of reference positions that were skipped."""
        return len(self.skipped)

    @property
    def n_variants(self) -> int:
        """Number of variant structures that were compared."""
        return len(self.variants)

    def surface_sites(self) -> tuple[ConservedSite, ...]:
        """The conserved positions that are exposed on the surface."""
        return tuple(site for site in self.sites if site.on_surface)

    def as_dict(self) -> dict[str, object]:
        """Everything as a plain dict, ready for JSON."""
        return {
            "reference": self.reference,
            "variants": list(self.variants),
            "n_variants": self.n_variants,
            "min_identity": self.min_identity,
            "sasa_threshold": self.sasa_threshold,
            "n_sites": self.n_sites,
            "n_skipped": self.n_skipped,
            "sites": [site.as_dict() for site in self.sites],
            "skipped": [site.as_dict() for site in self.skipped],
        }


@dataclass(frozen=True)
class Hotspot:
    """A ranked candidate binding site on the reference structure.

    Attributes:
        chain: Chain of the residue in the reference structure.
        resnum: Residue number in the reference structure.
        resname: Residue name in the reference structure.
        ins_code: Insertion code of the residue, empty when it has none.
        identity: Fraction of variants carrying the reference amino acid.
        sasa: Solvent-accessible surface area in the reference, in A^2.
        is_ionizable: True for residues whose protonation state can change.
        score: The ranking score (see :func:`multi_target_hotspots`).
        sasa_fraction: The surface term of the score, i.e.
            `sasa / max_sasa`.
        ionizable_bonus: The ionisability term of the score.
        charge_bonus: The charged-residue term of the score.
    """

    chain: str
    resnum: int
    resname: str
    ins_code: str
    identity: float
    sasa: float
    is_ionizable: bool
    score: float
    sasa_fraction: float
    ionizable_bonus: float
    charge_bonus: float

    def as_dict(self) -> dict[str, object]:
        """The hotspot as a plain dict, rounded for reporting."""
        return {
            "chain": self.chain,
            "resnum": self.resnum,
            "resname": self.resname,
            "ins_code": self.ins_code,
            "identity": round(self.identity, 3),
            "sasa": round(self.sasa, 1),
            "is_ionizable": self.is_ionizable,
            "score": round(self.score, 4),
            "sasa_fraction": round(self.sasa_fraction, 4),
            "ionizable_bonus": self.ionizable_bonus,
            "charge_bonus": self.charge_bonus,
        }


@dataclass(frozen=True)
class InterfaceConservation:
    """How much of a design's target interface is conserved.

    Attributes:
        n_interface_target_residues: Number of target residues the binder
            actually touches.
        n_conserved: Number of those residues that are conserved across
            every variant.
        conserved_fraction: `n_conserved / n_interface_target_residues`,
            in [0, 1].  A conserved interface is the precondition for
            multi-target binding.
        conserved_residues: The conserved touched residues, formatted as
            `"chain:resnum:resname"` and sorted.
    """

    n_interface_target_residues: int
    n_conserved: int
    conserved_fraction: float
    conserved_residues: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """The summary as a plain dict."""
        return {
            "n_interface_target_residues": self.n_interface_target_residues,
            "n_conserved": self.n_conserved,
            "conserved_fraction": round(self.conserved_fraction, 3),
            "conserved_residues": list(self.conserved_residues),
        }


# --- internals ----------------------------------------------------------


@dataclass(frozen=True)
class _Residue:
    """One residue of a structure, with the letter used for alignment."""

    key: ResidueKey
    resname: str
    letter: str


def _residue_list(atoms: struc.AtomArray) -> list[_Residue]:
    """One entry per residue, in file order."""
    require_biotite()
    has_ins = "ins_code" in atoms.get_annotation_categories()
    out: list[_Residue] = []
    for start in struc.get_residue_starts(atoms):
        atom = atoms[int(start)]
        resname = str(atom.res_name).strip().upper()
        ins_code = str(atom.ins_code).strip() if has_ins else ""
        out.append(
            _Residue(
                key=ResidueKey(str(atom.chain_id), int(atom.res_id), ins_code),
                resname=resname,
                letter=THREE_TO_ONE.get(resname, "X"),
            )
        )
    return out


def _by_chain(residues: Sequence[_Residue]) -> dict[str, list[_Residue]]:
    """Group residues by chain, preserving the order of the chains."""
    out: dict[str, list[_Residue]] = {}
    for residue in residues:
        out.setdefault(residue.key.chain, []).append(residue)
    return out


def _pair_chains(
    reference_chains: Sequence[str],
    variant_chains: Sequence[str],
) -> dict[str, str | None]:
    """Match reference chains to variant chains.

    Chains are matched by id first.  What is left over is matched only when
    exactly one reference chain and exactly one variant chain remain - an
    unambiguous positional match.  Everything else stays unmatched, and the
    positions of that chain are reported as missing rather than compared
    against the wrong chain.
    """
    pairing: dict[str, str | None] = {}
    spare: list[str] = []
    for chain in variant_chains:
        if chain in reference_chains:
            spare.append(chain)
    for chain in reference_chains:
        if chain in spare:
            pairing[chain] = chain
            spare.remove(chain)
        else:
            pairing[chain] = None
    unmatched = [chain for chain in reference_chains if pairing[chain] is None]
    if len(unmatched) == 1 and len(spare) == 1:
        pairing[unmatched[0]] = spare[0]
    return pairing


def _chain_mapping(
    reference: Sequence[_Residue],
    variant: Sequence[_Residue],
) -> dict[int, str]:
    """Map reference residue indices onto the letter of their variant partner.

    The mapping comes from a global alignment of the two chain sequences, so
    an insertion in the variant shifts the numbering without breaking the
    correspondence.  Residues that are aligned against a gap are absent from
    the mapping - that is what "this variant has no counterpart here" means.
    """
    reference_seq = "".join(residue.letter for residue in reference)
    variant_seq = "".join(residue.letter for residue in variant)
    alignment = align_sequences(
        reference_seq,
        variant_seq,
        match_score=ALIGN_MATCH,
        mismatch_score=ALIGN_MISMATCH,
        gap_open=ALIGN_GAP_OPEN,
        gap_extend=ALIGN_GAP_EXTEND,
    )
    return {i: variant[j].letter for i, j in alignment.pairs}


def _select_chains(
    atoms: struc.AtomArray,
    chains: Sequence[str],
    role: str,
) -> struc.AtomArray:
    """Atoms of the given chains; a missing chain is an error."""
    present = {str(chain) for chain in np.asarray(atoms.chain_id, dtype=str)}
    missing = [chain for chain in chains if chain not in present]
    if missing:
        raise KeyError(
            f"{role} chain(s) {missing} not present (have: {sorted(present)})"
        )
    mask = np.isin(np.asarray(atoms.chain_id, dtype=str), list(chains))
    return atoms[mask]


# --- public API ---------------------------------------------------------


def conserved_sites(
    reference: str | Path,
    variants: Sequence[str | Path],
    *,
    min_identity: float = IDENTITY_THRESHOLD,
    sasa_threshold: float = SURFACE_SASA_THRESHOLD,
) -> ConservationResult:
    """Reference positions that are conserved across every variant.

    The reference structure is aligned to each variant by sequence, so
    residue numbers are never used to pair residues - an insertion in a
    variant shifts the numbering and would otherwise compare the wrong
    residues.  Surface areas are measured on the reference structure and a
    position is flagged as exposed when it reaches `sasa_threshold`.

    A reference position that has no counterpart in some variant is *not*
    conserved: there is no evidence about it.  Such positions are reported
    in `ConservationResult.skipped` with the reason
    `"missing_in_variant"`, together with the variants they are missing
    from.  Positions that are present everywhere but differ too often are
    skipped with the reason `"identity_below_threshold"`.

    Args:
        reference: Path of the reference structure (PDB or mmCIF).
        variants: Paths of the variant structures.  An empty list yields a
            result with no sites (there is nothing to be conserved against).
        min_identity: Fraction of variants that must carry the reference
            amino acid, in [0, 1].  The default of 1.0 demands exact
            agreement; 0.8 accepts "conserved but not everywhere identical".
        sasa_threshold: Surface area in A^2 above which a residue counts as
            exposed.

    Returns:
        A :class:`ConservationResult` with the conserved sites and the
        skipped positions.
    """
    reference_atoms = read_structure(reference)
    reference_residues = _residue_list(reference_atoms)
    reference_chains = _by_chain(reference_residues)

    # Surface areas of the reference, measured on the reference as it is.
    sasa = residue_sasa(reference_atoms)

    variant_paths = [str(path) for path in variants]
    variant_mappings: list[tuple[str, dict[str, dict[int, str]]]] = []
    for path, path_str in zip(variants, variant_paths):
        variant_atoms = read_structure(path)
        variant_residues = _residue_list(variant_atoms)
        variant_chains = _by_chain(variant_residues)
        pairing = _pair_chains(list(reference_chains), list(variant_chains))
        mapping: dict[str, dict[int, str]] = {}
        for ref_chain, var_chain in pairing.items():
            if var_chain is None:
                continue
            mapping[ref_chain] = _chain_mapping(
                reference_chains[ref_chain], variant_chains[var_chain]
            )
        variant_mappings.append((path_str, mapping))

    n_targets = 1 + len(variant_paths)
    sites: list[ConservedSite] = []
    skipped: list[SkippedSite] = []

    for chain, chain_residues in reference_chains.items():
        for index, residue in enumerate(chain_residues):
            present: list[str] = []
            letters: list[str] = []
            missing_in: list[str] = []
            for path_str, mapping in variant_mappings:
                partner = mapping.get(chain, {}).get(index)
                if partner is None:
                    missing_in.append(path_str)
                    continue
                present.append(path_str)
                letters.append(partner)
            if missing_in:
                skipped.append(
                    SkippedSite(
                        chain=residue.key.chain,
                        resnum=residue.key.res_id,
                        resname=residue.resname,
                        ins_code=residue.key.ins_code,
                        reason="missing_in_variant",
                        missing_in=tuple(missing_in),
                    )
                )
                continue
            if not present:
                # No variant to compare against: there is no evidence, so
                # the position cannot be called conserved.
                skipped.append(
                    SkippedSite(
                        chain=residue.key.chain,
                        resnum=residue.key.res_id,
                        resname=residue.resname,
                        ins_code=residue.key.ins_code,
                        reason="no_variants",
                    )
                )
                continue
            identity = sum(
                1 for letter in letters if letter == residue.letter
            ) / len(present)
            if identity < min_identity:
                skipped.append(
                    SkippedSite(
                        chain=residue.key.chain,
                        resnum=residue.key.res_id,
                        resname=residue.resname,
                        ins_code=residue.key.ins_code,
                        reason="identity_below_threshold",
                        identity=identity,
                    )
                )
                continue
            area = sasa.get(residue.key, 0.0)
            sites.append(
                ConservedSite(
                    chain=residue.key.chain,
                    resnum=residue.key.res_id,
                    resname=residue.resname,
                    ins_code=residue.key.ins_code,
                    n_targets=n_targets,
                    identity=identity,
                    sasa=area,
                    on_surface=area >= sasa_threshold,
                    is_ionizable=residue.resname in IONIZABLE,
                )
            )

    return ConservationResult(
        reference=str(reference),
        variants=tuple(variant_paths),
        sites=tuple(sites),
        skipped=tuple(skipped),
        min_identity=min_identity,
        sasa_threshold=sasa_threshold,
    )


def multi_target_hotspots(
    reference: str | Path,
    variants: Sequence[str | Path],
    *,
    top_k: int = 20,
    prefer_ionizable: bool = True,
    min_identity: float = IDENTITY_THRESHOLD,
    sasa_threshold: float = SURFACE_SASA_THRESHOLD,
) -> list[Hotspot]:
    """Rank the conserved surface residues as candidate binding hotspots.

    The score of a site is

        score = sasa / max_sasa + ionizable_bonus + charge_bonus

    with `max_sasa` the largest surface area among the candidate sites.
    The surface term rewards accessibility; the two bonus terms reward
    residues that keep their charge across variants and can form salt
    bridges.

    `prefer_ionizable` gates *both* bonus terms.  The reference pipeline
    added the per-residue charge bonus even when `prefer_ionizable` was
    off, which made the flag only half effective: acidic and basic residues
    were still pushed up the ranking, so a caller asking for "surface only"
    did not get it.  Here the flag controls the whole charge preference,
    and the individual terms are reported per hotspot so the difference is
    visible.

    Args:
        reference: Path of the reference structure.
        variants: Paths of the variant structures.
        top_k: Maximum number of hotspots to return.
        prefer_ionizable: Whether ionisable and charged residues get their
            bonus.
        min_identity: Identity threshold for a position to count as
            conserved.
        sasa_threshold: Surface area in A^2 above which a residue counts as
            exposed.

    Returns:
        The hotspots, best first.  Empty when nothing is conserved and
        exposed.
    """
    result = conserved_sites(
        reference,
        variants,
        min_identity=min_identity,
        sasa_threshold=sasa_threshold,
    )
    candidates = result.surface_sites()
    if not candidates:
        return []
    max_sasa = max(site.sasa for site in candidates) or 1.0

    hotspots: list[Hotspot] = []
    for site in candidates:
        sasa_fraction = site.sasa / max_sasa
        ionizable_bonus = IONIZABLE_BONUS if prefer_ionizable and site.is_ionizable else 0.0
        charge_bonus = CHARGE_BONUS.get(site.resname, 0.0) if prefer_ionizable else 0.0
        hotspots.append(
            Hotspot(
                chain=site.chain,
                resnum=site.resnum,
                resname=site.resname,
                ins_code=site.ins_code,
                identity=site.identity,
                sasa=site.sasa,
                is_ionizable=site.is_ionizable,
                score=sasa_fraction + ionizable_bonus + charge_bonus,
                sasa_fraction=sasa_fraction,
                ionizable_bonus=ionizable_bonus,
                charge_bonus=charge_bonus,
            )
        )
    hotspots.sort(key=lambda hotspot: (-hotspot.score, hotspot.chain, hotspot.resnum))
    return hotspots[:top_k]


def interface_conservation(
    design: str | Path,
    target_chains: Sequence[str],
    binder_chains: Sequence[str],
    reference: str | Path,
    variants: Sequence[str | Path],
    *,
    min_identity: float = IDENTITY_THRESHOLD,
    contact_cutoff: float = 5.0,
) -> InterfaceConservation:
    """How much of a design's target interface is conserved across variants.

    The design complex is split into target and binder by chain id, the
    target residues the binder touches are collected, and each of them is
    looked up in the conserved sites of the reference/variant comparison.
    A design that touches conserved residues will bind the whole variant
    set; one that touches a variable residue will lose the interface on the
    variants where that residue differs.

    Insertion codes are ignored when matching a design residue against a
    reference residue: designs are usually renumbered on export, and the
    (chain, number) pair is the stable part.

    Args:
        design: Path of the design complex.
        target_chains: Chains of the target inside the design complex.
        binder_chains: Chains of the binder inside the design complex.
        reference: Path of the reference structure.
        variants: Paths of the variant structures.
        min_identity: Identity threshold for a position to count as
            conserved.
        contact_cutoff: Cross-side heavy-atom distance in A below which two
            residues count as touching.

    Returns:
        An :class:`InterfaceConservation` summary.
    """
    design_atoms = read_structure(design)
    target = _select_chains(design_atoms, target_chains, "target")
    binder = _select_chains(design_atoms, binder_chains, "binder")
    target_keys, _ = interface_residue_keys(target, binder, contact_cutoff=contact_cutoff)

    result = conserved_sites(reference, variants, min_identity=min_identity)
    by_position: dict[tuple[str, int], ConservedSite] = {}
    for site in result.sites:
        by_position.setdefault((site.chain, site.resnum), site)

    conserved: list[str] = []
    for key in target_keys:
        site = by_position.get((key.chain, key.res_id))
        if site is not None:
            conserved.append(f"{key.chain}:{key.res_id}:{site.resname}")

    n_interface = len(target_keys)
    n_conserved = len(conserved)
    fraction = (n_conserved / n_interface) if n_interface else 0.0
    return InterfaceConservation(
        n_interface_target_residues=n_interface,
        n_conserved=n_conserved,
        conserved_fraction=fraction,
        conserved_residues=tuple(sorted(conserved)),
    )
