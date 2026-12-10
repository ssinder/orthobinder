"""Geometry primitives shared by scoring, deduplication and reporting.

Everything here is plain numpy on (N, 3) float arrays. No structural biology
knowledge, no I/O, no global state - which keeps it trivially testable and
lets the scoring layers above stay thin.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def _as_points(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    return arr


def centroid(points: ArrayLike) -> np.ndarray:
    """Mean position of the given points."""
    pts = _as_points(points, "points")
    if len(pts) == 0:
        raise ValueError("centroid of an empty point set is undefined")
    return pts.mean(axis=0)


def kabsch(mobile: ArrayLike, target: ArrayLike) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimal rigid-body superposition of mobile onto target.

    Returns (rotation, translation, rmsd) such that
    rotation @ mobile[i] + translation best approximates target[i] in the
    least-squares sense, for equally many points in fixed correspondence.

    The rotation is forced to be a proper rotation (determinant +1): a mirror
    image is never an acceptable superposition for a protein, so the smallest
    singular direction is flipped instead of silently returning a reflection.
    """
    mob = _as_points(mobile, "mobile")
    tgt = _as_points(target, "target")
    if mob.shape != tgt.shape:
        raise ValueError(f"shape mismatch: {mob.shape} vs {tgt.shape}")
    if len(mob) < 3:
        raise ValueError("at least 3 points are required for a rigid-body fit")

    c_mob = centroid(mob)
    c_tgt = centroid(tgt)
    p = mob - c_mob
    q = tgt - c_tgt

    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, d])
    rotation = vt.T @ correction @ u.T
    translation = c_tgt - rotation @ c_mob

    fitted = mob @ rotation.T + translation
    rmsd_value = float(np.sqrt(np.mean(np.sum((fitted - tgt) ** 2, axis=1))))
    return rotation, translation, rmsd_value


def superpose(
    mobile: ArrayLike,
    target: ArrayLike,
    mask: ArrayLike | None = None,
) -> tuple[np.ndarray, float]:
    """Superpose mobile on target and return (fitted_all, rmsd_on_mask).

    mask selects the points used for the fit; the returned coordinates are the
    whole mobile set transformed by that fit. This is what fold-level
    deduplication needs: fit on the shared core, then measure.
    """
    mob = _as_points(mobile, "mobile")
    tgt = _as_points(target, "target")
    if mask is None:
        sel = np.ones(len(mob), dtype=bool)
    else:
        sel = np.asarray(mask, dtype=bool)
        if sel.shape != (len(mob),):
            raise ValueError(f"mask must have shape ({len(mob)},), got {sel.shape}")
    if int(sel.sum()) != len(tgt):
        raise ValueError(
            f"mask selects {int(sel.sum())} points but target has {len(tgt)}; "
            "they must correspond one-to-one"
        )
    rotation, translation, fit_rmsd = kabsch(mob[sel], tgt)
    return mob @ rotation.T + translation, fit_rmsd


def rmsd(a: ArrayLike, b: ArrayLike) -> float:
    """Root-mean-square deviation of two equally sized point sets, no fitting."""
    pa = _as_points(a, "a")
    pb = _as_points(b, "b")
    if pa.shape != pb.shape:
        raise ValueError(f"shape mismatch: {pa.shape} vs {pb.shape}")
    if len(pa) == 0:
        raise ValueError("rmsd of empty point sets is undefined")
    return float(np.sqrt(np.mean(np.sum((pa - pb) ** 2, axis=1))))


def distance_matrix(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """All-pairs Euclidean distances, shape (len(a), len(b))."""
    pa = _as_points(a, "a")
    pb = _as_points(b, "b")
    diff = pa[:, None, :] - pb[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def contact_pairs(
    a: ArrayLike,
    b: ArrayLike,
    cutoff: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point pairs within cutoff angstrom.

    Returns (i, j, distance) with i indexing a and j indexing b, sorted by
    ascending distance. The cutoff is a centre-to-centre distance: callers
    that mean "heavy-atom contact" pass atom coordinates and a smaller cutoff
    than callers that mean "residue contact".
    """
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    d = distance_matrix(a, b)
    i, j = np.nonzero(d <= cutoff)
    dist = d[i, j]
    order = np.argsort(dist, kind="stable")
    return i[order], j[order], dist[order]


def radius_of_gyration(points: ArrayLike) -> float:
    """Radius of gyration in angstrom - a cheap compactness proxy for a binder."""
    pts = _as_points(points, "points")
    if len(pts) == 0:
        raise ValueError("radius of gyration of an empty point set is undefined")
    c = centroid(pts)
    return float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1))))
