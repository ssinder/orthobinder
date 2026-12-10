"""Tests for fold-level and sequence-level deduplication.

The properties that matter are the ones that cost a design: a fold that is
wrongly merged into another one disappears from the submission, so every
threshold here is checked on both sides - the merge that should happen and
the merge that must not.
"""

from __future__ import annotations

import numpy as np
import pytest

from orthobinder.core.fold import (
    FoldDesign,
    align_sequences,
    aligned_pairs,
    dedupe_sequences,
    fold_clusters,
    fold_rmsd,
    kmer_jaccard,
    kmer_profile,
    sequence_identity,
)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _trace(rng: np.random.Generator, n: int = 12) -> np.ndarray:
    """A synthetic C-alpha trace: a cloud of points, no biology implied."""
    return rng.normal(scale=4.0, size=(n, 3))


def _shifted_trace(base: np.ndarray, distance: float) -> np.ndarray:
    """Base trace with half of its points displaced along +z.

    The displacement is applied to one half only, so it cannot be absorbed
    by the rigid-body superposition: the RMSD between the base and the
    shifted trace grows with the displacement and stays reproducible.
    """
    out = base.copy()
    out[len(out) // 2 :] += np.array([0.0, 0.0, distance])
    return out


SEQ = "AVLKDGTRPYQW"


# --- aligner --------------------------------------------------------------


def test_identical_sequences_align_position_by_position():
    alignment = align_sequences(SEQ, SEQ)

    assert alignment.pairs == tuple((i, i) for i in range(len(SEQ)))
    assert alignment.alignment_length == len(SEQ)
    assert alignment.columns == len(SEQ)
    assert alignment.matches == len(SEQ)
    assert alignment.identity == pytest.approx(1.0)
    assert alignment.score == pytest.approx(float(len(SEQ)))


def test_a_single_substitution_keeps_the_correspondence():
    altered = SEQ[:-1] + "A"

    alignment = align_sequences(SEQ, altered)

    assert alignment.pairs == tuple((i, i) for i in range(len(SEQ)))
    assert alignment.matches == len(SEQ) - 1
    assert alignment.identity == pytest.approx((len(SEQ) - 1) / len(SEQ))


def test_a_single_gap_shifts_the_index_pairs():
    # one extra residue in the second sequence, at position 3
    gapped = SEQ[:3] + "W" + SEQ[3:]

    alignment = align_sequences(SEQ, gapped)

    assert alignment.pairs[:3] == ((0, 0), (1, 1), (2, 2))
    assert alignment.pairs[3] == (3, 4)
    assert alignment.alignment_length == len(SEQ)
    assert alignment.columns == len(SEQ) + 1
    assert alignment.matches == len(SEQ)


def test_unrelated_sequences_share_no_identity():
    alignment = align_sequences("AAAAAAAAAAAA", "WWWWWWWWWWWW")

    assert alignment.matches == 0
    assert alignment.identity == pytest.approx(0.0)


def test_the_score_follows_the_affine_gap_scheme():
    # 12 matches plus one opened gap: 12 * 1 - 11 = 1
    alignment = align_sequences(SEQ, SEQ[:3] + "W" + SEQ[3:])

    assert alignment.score == pytest.approx(1.0)
    assert alignment.columns == len(SEQ) + 1


def test_the_score_is_symmetric_and_the_scores_are_configurable():
    default = align_sequences(SEQ, SEQ[:-1] + "A")
    reversed_default = align_sequences(SEQ[:-1] + "A", SEQ)
    conserving = align_sequences(SEQ, SEQ[:-1] + "A", match_score=2)

    assert default.score == pytest.approx(reversed_default.score)
    # a match is worth more under the conservation scheme
    assert conserving.score == pytest.approx(default.score + (len(SEQ) - 1))


def test_aligned_pairs_matches_the_alignment_object():
    assert aligned_pairs(SEQ, SEQ) == list(align_sequences(SEQ, SEQ).pairs)


def test_sequence_identity_of_a_short_sequence_inside_a_long_one():
    # Deduplication divides by the full alignment width: a design and a longer
    # design that shares its core are two designs, not one.
    assert sequence_identity("AVLK", "AVLK" + "GGGGGG") == pytest.approx(0.4)
    # The shared-core measure stays available for fold comparison.
    assert sequence_identity("AVLK", "AVLKGGGGGG", denominator="pairs") == pytest.approx(1.0)


def test_a_shared_core_with_different_ends_is_not_a_duplicate():
    from orthobinder.core.fold import dedupe_sequences

    a = "MNPQRSTVWYACDE"
    b = "GHIKLMNPQRSTVWY"
    # The paired residues are all identical, so a pairs-only denominator would
    # call these the same design and silently drop one of them.
    assert sequence_identity(a, b, denominator="pairs") == pytest.approx(1.0)
    assert sequence_identity(a, b) < 0.9
    assert dedupe_sequences([a, b], identity=0.9) == [0, 1]


# --- fold_rmsd ------------------------------------------------------------


def test_a_rigidly_moved_copy_has_zero_rmsd():
    rng = np.random.default_rng(0)
    trace = _trace(rng)
    rotation = _random_rotation(rng)
    moved = trace @ rotation.T + np.array([3.0, -7.5, 2.25])

    value = fold_rmsd(SEQ, trace, SEQ, moved)

    assert value == pytest.approx(0.0, abs=1e-8)


def test_an_unrelated_trace_has_a_large_rmsd():
    rng = np.random.default_rng(1)
    first = _trace(rng)
    second = _trace(rng)

    value = fold_rmsd(SEQ, first, SEQ, second)

    assert value > 5.0


def test_a_mirrored_trace_is_not_the_same_fold():
    # the superposition is a proper rotation, so a mirror image stays apart
    rng = np.random.default_rng(2)
    trace = _trace(rng)
    mirrored = trace * np.array([1.0, 1.0, -1.0])

    value = fold_rmsd(SEQ, trace, SEQ, mirrored)

    assert value > 2.0


def test_equal_length_designs_pair_by_index_and_not_by_sequence():
    # deliberate: two designs of the same length come from one scaffold, so
    # the residues are paired by index even when the sequences have nothing
    # in common
    rng = np.random.default_rng(3)
    trace = _trace(rng)

    value = fold_rmsd(SEQ, trace, "WWWWWWWWWWWW", trace)

    assert value == pytest.approx(0.0, abs=1e-8)


def test_unequal_lengths_merge_when_the_sequences_match():
    rng = np.random.default_rng(4)
    trace = _trace(rng)
    # the second design lost its last residue
    shorter_seq = SEQ[:-1]
    shorter_trace = trace[:-1]

    value = fold_rmsd(SEQ, trace, shorter_seq, shorter_trace)

    assert value == pytest.approx(0.0, abs=1e-8)


def test_unequal_lengths_refuse_a_low_identity_pair():
    rng = np.random.default_rng(5)
    trace = _trace(rng)
    other = _trace(rng)

    value = fold_rmsd("AAAAAAAAAAAA", trace, "WWWWWWWWWWW", other)

    assert value == float("inf")


def test_unequal_lengths_refuse_a_too_short_overlap():
    rng = np.random.default_rng(6)
    trace = _trace(rng)

    # only two residues can ever be aligned, and three are the minimum
    value = fold_rmsd(SEQ, trace, "AW", trace[:2])

    assert value == float("inf")


def test_undecidable_input_returns_infinity():
    rng = np.random.default_rng(7)
    trace = _trace(rng)

    assert fold_rmsd("", trace, SEQ, trace) == float("inf")
    assert fold_rmsd(SEQ, trace, "", trace) == float("inf")
    # coordinates and sequence describe different numbers of residues
    assert fold_rmsd(SEQ, trace[:-1], SEQ, trace) == float("inf")


# --- fold_clusters --------------------------------------------------------


def test_variants_of_one_fold_share_a_cluster():
    rng = np.random.default_rng(8)
    base = _trace(rng)
    variants = [base, _shifted_trace(base, 1.0), _shifted_trace(base, 2.0)]
    distinct = _trace(rng)

    labels = fold_clusters(
        [(SEQ, trace) for trace in variants] + [(SEQ, distinct)], rmsd_threshold=2.0
    )

    assert labels == [0, 0, 0, 1]


def test_cluster_numbers_follow_the_first_appearance():
    rng = np.random.default_rng(9)
    base = _trace(rng)
    distinct = _trace(rng)
    designs = [(SEQ, base), (SEQ, _shifted_trace(base, 1.0)), (SEQ, distinct)]

    assert fold_clusters(designs) == [0, 0, 1]
    # same designs, different order: the cluster numbers move with them
    assert fold_clusters(list(reversed(designs))) == [0, 1, 1]


def test_the_input_order_changes_the_partition():
    # a chain of folds: A and B are close, B and C are close, A and C are not
    rng = np.random.default_rng(20240517)
    base = _trace(rng)
    first = base
    middle = _shifted_trace(base, 3.0)
    last = _shifted_trace(base, 5.0)

    assert fold_rmsd(SEQ, first, SEQ, middle) < 2.0
    assert fold_rmsd(SEQ, middle, SEQ, last) < 2.0
    assert fold_rmsd(SEQ, first, SEQ, last) > 2.0

    assert fold_clusters([(SEQ, first), (SEQ, middle), (SEQ, last)]) == [0, 0, 1]
    assert fold_clusters([(SEQ, last), (SEQ, first), (SEQ, middle)]) == [0, 1, 0]


def test_the_first_matching_representative_wins():
    rng = np.random.default_rng(20240517)
    base = _trace(rng)
    first = base
    last = _shifted_trace(base, 5.0)
    middle = _shifted_trace(base, 3.0)

    # the middle fold is within the threshold of both representatives and
    # closer to the second one, but it joins the first matching cluster
    assert fold_rmsd(SEQ, middle, SEQ, first) < 2.0
    assert fold_rmsd(SEQ, middle, SEQ, last) < 2.0
    assert fold_rmsd(SEQ, middle, SEQ, last) < fold_rmsd(SEQ, middle, SEQ, first)

    assert fold_clusters([(SEQ, first), (SEQ, last), (SEQ, middle)]) == [0, 1, 0]


def test_clusters_accept_both_record_shapes():
    rng = np.random.default_rng(10)
    base = _trace(rng)
    distinct = _trace(rng)

    as_records = fold_clusters(
        [FoldDesign(SEQ, base), FoldDesign(SEQ, distinct)]
    )
    as_tuples = fold_clusters([(SEQ, base), (SEQ, distinct)])

    assert as_records == as_tuples == [0, 1]


def test_a_cluster_record_without_a_sequence_is_rejected():
    with pytest.raises(TypeError):
        fold_clusters([object()])


# --- dedupe_sequences -----------------------------------------------------


def test_exact_duplicates_are_dropped():
    seq = "AVLKDGTRPYQW"

    kept = dedupe_sequences([seq, seq, seq])

    assert kept == [0]


def test_a_ninety_five_percent_variant_is_dropped():
    seq = "AVLKDGTRPYQWASLKDPQG"
    variant = "AVLKDGTRPYQWASLKDPQA"

    assert sequence_identity(seq, variant) == pytest.approx(19 / 20)
    assert dedupe_sequences([seq, variant]) == [0]


def test_unrelated_sequences_are_kept():
    kept = dedupe_sequences(["AVLKDGTRPYQWASLKDP", "WWWWWWWWWWWWWWWWWW"])

    assert kept == [0, 1]


def test_the_kmer_prefilter_cannot_drop_a_true_duplicate():
    seq = "AVLKDGTRPYQWASLKDPQG"
    variant = "AVLKDGTRPYQWASLKDPQA"

    # the prefilter lets this pair through, so the alignment decides
    assert kmer_jaccard(kmer_profile(seq), kmer_profile(variant)) >= 0.3
    assert dedupe_sequences([seq, variant], jaccard_prefilter=0.3) == [0]

    # an exact duplicate is recognised before the prefilter runs, so even a
    # prefilter that rejects everything cannot save it
    assert dedupe_sequences([seq, seq], jaccard_prefilter=1.0) == [0]


def test_dedupe_returns_the_indices_to_keep_in_input_order():
    records = [
        {"sequence": "AVLKDGTRPYQWASLKDPQG"},
        FoldDesign("AVLKDGTRPYQWASLKDPQA", np.zeros((20, 3))),
        "WWWWWWWWWWWWWWWWWW",
    ]

    kept = dedupe_sequences(records)

    assert kept == [0, 2]


def test_empty_sequences_are_kept():
    kept = dedupe_sequences(["", "AVLKDGTRPYQW", ""])

    assert kept == [0, 1, 2]
