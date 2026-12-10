"""Tests for the geometry primitives.

The Kabsch tests are the ones that matter: a silent reflection or a transposed
rotation would corrupt every fold-level deduplication decision downstream.
"""

from __future__ import annotations

import numpy as np
import pytest

from orthobinder.core.geometry import (
    centroid,
    contact_pairs,
    distance_matrix,
    kabsch,
    radius_of_gyration,
    rmsd,
    superpose,
)


def _random_points(rng: np.random.Generator, n: int = 25) -> np.ndarray:
    return rng.normal(scale=4.0, size=(n, 3))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_kabsch_recovers_a_known_rigid_transform():
    rng = np.random.default_rng(0)
    mobile = _random_points(rng)
    rot = _random_rotation(rng)
    shift = np.array([3.0, -7.5, 2.25])
    target = mobile @ rot.T + shift

    fit_rot, fit_shift, fit_rmsd = kabsch(mobile, target)

    assert fit_rmsd == pytest.approx(0.0, abs=1e-8)
    assert np.allclose(fit_rot, rot, atol=1e-8)
    assert np.allclose(fit_shift, shift, atol=1e-8)


def test_kabsch_never_returns_a_reflection():
    rng = np.random.default_rng(1)
    mobile = _random_points(rng)
    mirrored = mobile * np.array([1.0, 1.0, -1.0])

    rot, _, _ = kabsch(mobile, mirrored)

    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-9)


def test_kabsch_rejects_degenerate_input():
    with pytest.raises(ValueError):
        kabsch(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        kabsch(np.zeros((5, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        kabsch(np.zeros((5, 2)), np.zeros((5, 2)))


def test_superpose_fits_on_a_subset_but_transforms_everything():
    rng = np.random.default_rng(2)
    mobile = _random_points(rng, 30)
    rot = _random_rotation(rng)
    target = mobile[:20] @ rot.T + 1.5
    mask = np.zeros(30, dtype=bool)
    mask[:20] = True

    fitted, fit_rmsd = superpose(mobile, target, mask=mask)

    assert fit_rmsd == pytest.approx(0.0, abs=1e-8)
    assert fitted.shape == mobile.shape
    assert np.allclose(fitted[:20], target, atol=1e-8)


def test_superpose_mask_must_match_target_length():
    rng = np.random.default_rng(3)
    mobile = _random_points(rng, 10)
    mask = np.zeros(10, dtype=bool)
    mask[:4] = True
    with pytest.raises(ValueError, match="one-to-one"):
        superpose(mobile, mobile[:5], mask=mask)


def test_rmsd_and_distance_matrix():
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    # point 0 coincides, point 1 differs by (1, -2, 0) -> squared distance 5
    assert rmsd(a, b) == pytest.approx(np.sqrt(5.0 / 2))
    d = distance_matrix(a, b)
    assert d.shape == (2, 2)
    assert d[0, 0] == pytest.approx(0.0)
    assert d[1, 1] == pytest.approx(np.sqrt(5.0))


def test_contact_pairs_are_sorted_and_respect_the_cutoff():
    a = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    b = np.array([[0.5, 0.0, 0.0], [4.0, 0.0, 0.0], [50.0, 0.0, 0.0]])

    i, j, dist = contact_pairs(a, b, cutoff=5.0)

    # a[1] sits 6 A from b[1], so it is outside the 5 A cutoff
    assert list(zip(i.tolist(), j.tolist())) == [(0, 0), (0, 1)]
    assert np.all(np.diff(dist) >= 0)
    assert np.all(dist <= 5.0)


def test_contact_pairs_rejects_a_non_positive_cutoff():
    with pytest.raises(ValueError):
        contact_pairs(np.zeros((1, 3)), np.zeros((1, 3)), cutoff=0.0)


def test_centroid_and_radius_of_gyration():
    pts = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    assert np.allclose(centroid(pts), np.zeros(3))
    assert radius_of_gyration(pts) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        radius_of_gyration(np.zeros((0, 3)))
