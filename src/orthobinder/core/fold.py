"""Fold-level and sequence-level deduplication: when are two designs the same?

A submission slot spent on a second copy of an existing scaffold is a slot
wasted; a slot spent on a genuinely new fold is the whole point of the
campaign. This module answers both halves of that question:

* :func:`fold_rmsd` and :func:`fold_clusters` - "do these two designs have
  the same fold?" (C-alpha geometry, Kabsch superposition).
* :func:`dedupe_sequences` - "do these two designs have the same sequence?"
  (global alignment identity).

Guiding principle: prefer under-merging to wrong-merging. Merging two
different folds into one loses a design outright, while counting one fold
twice only wastes a slot. Every threshold here is therefore deliberately
conservative: when the evidence is weak the answer is "not the same", never
a guess.

Two decisions worth stating explicitly, because both look surprising until
you know why:

* **Equal-length designs are paired by index, not by sequence alignment.**
  The variants a sequence model samples from one backbone have the same
  length and the same residue numbering, but their sequences can differ a
  lot - pairing them through an alignment would shuffle the correspondence
  and turn the RMSD into noise. So same length means "same scaffold" and the
  geometry decides.
* **Different-length designs are paired through the aligner**, and only when
  the alignment is long enough and identical enough to be trusted. Otherwise
  the comparison is refused and the RMSD is infinite, i.e. "not the same
  fold" - again the under-merging side of the trade-off.

The aligner is implemented here rather than pulled in from a sequence
package: it is the only piece of alignment the pipeline needs, and the
scoring scheme has to be pinned down anyway.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from orthobinder.core import geometry

# Gap open / gap extend of the affine-gap scheme. A run of L gap columns
# costs gap_open + (L - 1) * gap_extend, so the first gap column pays the
# opening penalty and every further one the extension.
GAP_OPEN = -11
GAP_EXTEND = -1

# Residue scoring. The defaults are the sequence-dedup scheme (match 1,
# mismatch -1); the conservation mapping elsewhere in the pipeline wants
# match 2 / mismatch -1 and passes it explicitly.
MATCH_SCORE = 1
MISMATCH_SCORE = -1


@dataclass(frozen=True)
class Alignment:
    """Result of a global alignment of two sequences.

    Attributes
    ----------
    pairs:
        `(i, j)` index pairs of aligned residues, in alignment order. Gap
        columns have no pair: a residue aligned against a gap is absent.
    alignment_length:
        Number of alignment columns carrying a residue in *both* sequences,
        i.e. `len(pairs)`. This is the denominator of :attr:`identity`.
    columns:
        Full width of the alignment including gap columns
        (`len(seq_a) + len(seq_b) - alignment_length`).
    matches:
        Number of pairs whose two residues are identical.
    score:
        Score of the alignment under the scheme that produced it.
    """

    pairs: tuple[tuple[int, int], ...]
    alignment_length: int
    columns: int
    matches: int
    score: float

    @property
    def identity(self) -> float:
        """Identity over the aligned core: matches / aligned residue pairs.

        This answers "how similar is the part the two sequences share", which is
        what fold comparison needs when it decides whether an unequal-length pair
        may be superposed on its common core.
        """
        if self.alignment_length == 0:
            return 0.0
        return self.matches / self.alignment_length

    @property
    def identity_over_alignment(self) -> float:
        """Identity over the whole alignment, gap columns included.

        This is the conservative measure, and the one deduplication uses: two
        sequences that share a core but differ in length are not the same design,
        and normalising by the paired residues alone would call them identical.
        """
        if self.columns == 0:
            return 0.0
        return self.matches / self.columns


@dataclass(frozen=True)
class FoldDesign:
    """One design, as far as fold-level comparison is concerned.

    `sequence` is the one-letter sequence of the binder and `ca` the
    matching C-alpha coordinates, one row per residue, in the same order.
    The two must describe the same residues: a mismatch between sequence
    length and coordinate rows makes the design undecidable.
    """

    sequence: str
    ca: np.ndarray


def _as_bytes(seq: str) -> np.ndarray:
    """One byte per residue; unknown characters become a single placeholder."""
    return np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)


def _align_dp(
    a: np.ndarray,
    b: np.ndarray,
    match: int,
    mismatch: int,
    gap_open: int,
    gap_extend: int,
) -> tuple[list[tuple[int, int]], int, int, float]:
    """Affine-gap global alignment of two byte arrays.

    Gotoh's three-state recursion: `M` ends on a residue pair, `X` on a
    gap in the second sequence, `Y` on a gap in the first. The row-wise
    recurrences over `M` and `X` are plain numpy expressions; the
    within-row recurrence over `Y` is solved with a running maximum
    (`Y[i][j] = max_t M[i][t-1] + gap_open + (j - t) * gap_extend`), which
    keeps the whole inner loop vectorised.
    """
    n = int(a.shape[0])
    m = int(b.shape[0])
    neg = -np.inf

    mat = np.full((n + 1, m + 1), neg, dtype=np.float64)
    gap_b = np.full((n + 1, m + 1), neg, dtype=np.float64)
    gap_a = np.full((n + 1, m + 1), neg, dtype=np.float64)
    mat[0, 0] = 0.0

    sub = np.where(a[:, None] == b[None, :], float(match), float(mismatch))
    cols = np.arange(m, dtype=np.float64)

    # First row: only gaps in the first sequence are possible.
    for j in range(1, m + 1):
        gap_a[0, j] = max(mat[0, j - 1] + gap_open, gap_a[0, j - 1] + gap_extend)

    for i in range(1, n + 1):
        best_prev = np.maximum(np.maximum(mat[i - 1], gap_b[i - 1]), gap_a[i - 1])
        mat[i, 1:] = best_prev[:-1] + sub[i - 1]
        gap_b[i, :] = np.maximum(mat[i - 1] + gap_open, gap_b[i - 1] + gap_extend)
        # Running maximum turns the within-row gap recurrence into one pass.
        shifted = mat[i, 0:m] + gap_open - cols * gap_extend
        gap_a[i, 1:] = cols * gap_extend + np.maximum.accumulate(shifted)

    # Traceback from the best final state; ties prefer the residue pair.
    state = 0
    score = float(mat[n, m])
    if gap_b[n, m] > score:
        state, score = 1, float(gap_b[n, m])
    if gap_a[n, m] > score:
        state, score = 2, float(gap_a[n, m])

    i, j = n, m
    pairs: list[tuple[int, int]] = []
    matches = 0
    columns = 0
    while i > 0 or j > 0:
        if state == 0:
            i -= 1
            j -= 1
            pairs.append((i, j))
            columns += 1
            if a[i] == b[j]:
                matches += 1
            v_mat, v_b, v_a = mat[i, j], gap_b[i, j], gap_a[i, j]
            if v_mat >= v_b and v_mat >= v_a:
                state = 0
            elif v_b >= v_a:
                state = 1
            else:
                state = 2
        elif state == 1:
            i -= 1
            columns += 1
            # ties go to the residue pair, so the alignment starts as early
            # as the score allows
            state = 1 if gap_b[i, j] + gap_extend > mat[i, j] + gap_open else 0
        else:
            j -= 1
            columns += 1
            state = 2 if gap_a[i, j] + gap_extend > mat[i, j] + gap_open else 0

    pairs.reverse()
    return pairs, len(pairs), columns, score


def align_sequences(
    seq_a: str,
    seq_b: str,
    *,
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_open: int = GAP_OPEN,
    gap_extend: int = GAP_EXTEND,
) -> Alignment:
    """Global (Needleman-Wunsch) alignment of two sequences with affine gaps.

    Scoring
    -------
    Two identical residues score `match_score`, two different ones
    `mismatch_score`. A run of `L` consecutive gap columns costs
    `gap_open + (L - 1) * gap_extend`: the first gap column pays the
    opening penalty, every further one the extension.

    The defaults are the sequence-dedup scheme (match 1, mismatch -1, gap
    open -11, gap extend -1). A conservation mapping wants match 2 /
    mismatch -1; pass those explicitly.

    Residues are compared case-sensitively and character by character; any
    character is accepted, unknown ones simply never match each other.

    Cost
    ----
    O(n * m) time and O(n * m) memory for sequences of length n and m: three
    score matrices of shape (n + 1, m + 1). For the 30-300 residue sequences
    a binder design has, that is at most ~90k cells (~2 MB per matrix) and a
    couple of milliseconds per alignment. The inner loop over one sequence
    is vectorised with numpy; the outer loop runs over the rows of the
    other.

    Returns
    -------
    Alignment
        The aligned index pairs, the alignment length, the number of
        matches and the alignment score.
    """
    a = _as_bytes(seq_a)
    b = _as_bytes(seq_b)
    pairs, length, columns, score = _align_dp(
        a, b, match_score, mismatch_score, gap_open, gap_extend
    )
    matches = sum(1 for i, j in pairs if a[i] == b[j])
    return Alignment(
        pairs=tuple(pairs),
        alignment_length=length,
        columns=columns,
        matches=matches,
        score=score,
    )


def aligned_pairs(
    seq_a: str,
    seq_b: str,
    *,
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_open: int = GAP_OPEN,
    gap_extend: int = GAP_EXTEND,
) -> list[tuple[int, int]]:
    """Index pairs of the aligned residues of two sequences.

    Convenience wrapper around :func:`align_sequences` for callers that
    only need the correspondence.
    """
    alignment = align_sequences(
        seq_a,
        seq_b,
        match_score=match_score,
        mismatch_score=mismatch_score,
        gap_open=gap_open,
        gap_extend=gap_extend,
    )
    return list(alignment.pairs)


def sequence_identity(
    seq_a: str,
    seq_b: str,
    *,
    match_score: int = MATCH_SCORE,
    mismatch_score: int = MISMATCH_SCORE,
    gap_open: int = GAP_OPEN,
    gap_extend: int = GAP_EXTEND,
    denominator: str = "columns",
) -> float:
    """Identity of two sequences after global alignment, in [0, 1].

    ``denominator="columns"`` (the default) divides by the full alignment width,
    gap columns included. That is the conservative choice and the one
    deduplication needs: a design and a longer design sharing a core are two
    designs, and normalising by the paired residues alone would score them
    identical.

    ``denominator="pairs"`` divides by the aligned residue pairs only, which
    measures the shared core. Fold comparison uses that measure directly on
    :class:`Alignment`.

    Empty or unalignable sequences score 0.0.
    """
    if denominator not in {"columns", "pairs"}:
        raise ValueError(f"denominator must be columns or pairs, got {denominator!r}")
    alignment = align_sequences(
        seq_a,
        seq_b,
        match_score=match_score,
        mismatch_score=mismatch_score,
        gap_open=gap_open,
        gap_extend=gap_extend,
    )
    return alignment.identity_over_alignment if denominator == "columns" else alignment.identity


def kmer_profile(seq: str, k: int = 3) -> set[str]:
    """Set of all k-mers of `seq` (as a set, so repeats count once)."""
    if k <= 0:
        raise ValueError("k must be positive")
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def kmer_jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two k-mer profiles; 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _as_design(record: object) -> tuple[str, np.ndarray]:
    """Coerce a cluster record into (sequence, C-alpha coordinates)."""
    if isinstance(record, FoldDesign):
        return record.sequence, np.asarray(record.ca, dtype=np.float64)
    if isinstance(record, (tuple, list)) and len(record) == 2:
        seq, ca = record
        if isinstance(seq, str):
            return seq, np.asarray(ca, dtype=np.float64)
    raise TypeError(
        "a fold record must be a FoldDesign or a (sequence, ca_coordinates) pair, "
        f"got {type(record).__name__}"
    )


def fold_rmsd(
    seq_a: str,
    ca_a: np.ndarray,
    seq_b: str,
    ca_b: np.ndarray,
    min_aligned_frac: float = 0.5,
    min_identity: float = 0.6,
) -> float:
    """RMSD (angstrom) between the folds of two designs.

    Same length means the two designs came from one scaffold, so the
    residues are paired **by index** - deliberately, not by sequence
    alignment. Sequence models sample quite different sequences from one
    backbone, and pairing those by alignment would scramble the
    correspondence and turn the RMSD into noise.

    Different lengths have no index correspondence to fall back on, so the
    residues are paired through :func:`align_sequences` and the comparison
    is only made when the alignment is trustworthy:

    * at least `max(3, int(min_aligned_frac * min(len_a, len_b)))` aligned
      pairs, and
    * an identity of at least `min_identity` over those pairs.

    Otherwise the RMSD is `inf`, i.e. "not the same fold". Refusing to
    decide is the cheap mistake; merging two different folds is the
    expensive one.

    Returns `inf` for empty input and for a coordinate/sequence length
    mismatch - a design whose residues cannot be lined up cannot be judged.

    The superposition is a proper rotation (never a reflection); see
    :func:`orthobinder.core.geometry.kabsch`.
    """
    if len(seq_a) == 0 or len(seq_b) == 0:
        return float("inf")

    coords_a = np.asarray(ca_a, dtype=np.float64)
    coords_b = np.asarray(ca_b, dtype=np.float64)
    for coords, seq in ((coords_a, seq_a), (coords_b, seq_b)):
        if coords.ndim != 2 or coords.shape[1] != 3:
            return float("inf")
        if coords.shape[0] != len(seq):
            return float("inf")

    if len(seq_a) == len(seq_b):
        idx_a = np.arange(len(seq_a))
        idx_b = np.arange(len(seq_b))
    else:
        alignment = align_sequences(seq_a, seq_b)
        needed = max(3, int(min_aligned_frac * min(len(seq_a), len(seq_b))))
        if alignment.alignment_length < needed:
            return float("inf")
        if alignment.identity < min_identity:
            return float("inf")
        idx_a = np.array([i for i, _ in alignment.pairs], dtype=int)
        idx_b = np.array([j for _, j in alignment.pairs], dtype=int)

    if len(idx_a) < 3:
        # A rigid-body fit needs three points; fewer than that cannot
        # distinguish a fold from its own mirror image.
        return float("inf")

    _, _, value = geometry.kabsch(coords_b[idx_b], coords_a[idx_a])
    return float(value)


def fold_clusters(
    designs: Iterable[FoldDesign | tuple[str, np.ndarray]],
    rmsd_threshold: float = 2.0,
    min_aligned_frac: float = 0.5,
    min_identity: float = 0.6,
) -> list[int]:
    """Group designs into fold clusters.

    `designs` is a sequence of records, each carrying a sequence and the
    matching C-alpha coordinates: a :class:`FoldDesign` or a plain
    `(sequence, ca_coordinates)` pair.

    The clustering is greedy in the given order: every design is compared
    against the cluster representatives in creation order and joins the
    **first** representative within `rmsd_threshold`; if none matches, it
    becomes a new representative. Cluster numbers are assigned by first
    appearance.

    Two consequences worth knowing: the result depends on the input order
    (a design that joins a cluster does not become its representative), and
    the first matching representative wins even when a later one is closer.

    Returns one cluster number per input design, in input order.
    """
    reps: list[tuple[str, np.ndarray]] = []
    labels: list[int] = []
    for record in designs:
        seq, ca = _as_design(record)
        placed = False
        for index, (rep_seq, rep_ca) in enumerate(reps):
            value = fold_rmsd(
                rep_seq,
                rep_ca,
                seq,
                ca,
                min_aligned_frac=min_aligned_frac,
                min_identity=min_identity,
            )
            if value <= rmsd_threshold:
                labels.append(index)
                placed = True
                break
        if not placed:
            reps.append((seq, ca))
            labels.append(len(reps) - 1)
    return labels


def _record_sequence(record: object) -> str:
    """Extract the sequence of a dedup record."""
    if isinstance(record, str):
        return record
    sequence = getattr(record, "sequence", None)
    if isinstance(sequence, str):
        return sequence
    if isinstance(record, Mapping):
        value = record.get("sequence")
        if isinstance(value, str):
            return value
    raise TypeError(
        f"cannot read a sequence from {type(record).__name__}; expected a string, "
        "an object with a .sequence attribute, or a mapping with a 'sequence' key"
    )


def dedupe_sequences(
    records: Iterable[object],
    identity: float = 0.9,
    k: int = 3,
    jaccard_prefilter: float = 0.3,
) -> list[int]:
    """Greedy sequence deduplication: which records survive?

    `records` is a sequence of things carrying a sequence: a string, an
    object with a `sequence` attribute (a :class:`FoldDesign` qualifies),
    or a mapping with a `"sequence"` key. Records are processed in the
    given order and the first occurrence of every distinct sequence is
    kept, so the result depends on the order - put your best designs first.

    A record is dropped when it is

    * an exact duplicate of an already kept sequence, or
    * at least `identity` identical to an already kept sequence under
      global alignment (see :func:`sequence_identity`).

    The k-mer profile Jaccard is a cheap prefilter: an alignment is only
    attempted when the Jaccard similarity of the two k-mer profiles is at
    least `jaccard_prefilter`. Exact duplicates are recognised before the
    prefilter, so a true duplicate can never be lost to it - but a
    non-identical duplicate can be, if the threshold is set too high. Keep
    the threshold low; the prefilter only trades a missed duplicate (a
    wasted slot) for a faster run, never a wrong merge.

    Empty sequences are always kept: there is nothing to compare them
    against.

    Returns the indices of the records to keep, in input order.
    """
    kept: list[int] = []
    kept_seqs: list[str] = []
    profiles: list[set[str]] = []
    seen: set[str] = set()

    for index, record in enumerate(records):
        seq = _record_sequence(record)
        if not seq:
            kept.append(index)
            continue
        if seq in seen:
            continue
        profile = kmer_profile(seq, k)
        duplicate = False
        for other_profile, other_seq in zip(profiles, kept_seqs, strict=True):
            if kmer_jaccard(profile, other_profile) < jaccard_prefilter:
                continue
            if sequence_identity(seq, other_seq) >= identity:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(index)
        seen.add(seq)
        profiles.append(profile)
        kept_seqs.append(seq)
    return kept
