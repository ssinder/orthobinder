"""Tests for the interface geometry metrics.

Everything here is synthetic: two flat grids of atoms facing each other plus a
few hand-placed atom pairs for the edge cases. No real target structure, no
PDB identifier and no campaign data appear in this file.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("biotite")

import biotite.structure as struc

from orthobinder.core.interface import (
    HOTSPOT_CUTOFF,
    NegativeInterfaceAreaWarning,
    buried_binder_residues,
    interface_residue_keys,
    is_backbone_only,
    residue_sasa,
    score_complex,
    score_interface,
)
from orthobinder.core.structure import ResidueKey


def _atom_array(records):
    """Build an AtomArray from (chain, res_id, atom_name, element, x, y, z)."""
    length = len(records)
    atoms = struc.AtomArray(length)
    atoms.coord = np.array([[r[4], r[5], r[6]] for r in records], dtype=np.float32)
    atoms.chain_id = np.array([r[0] for r in records])
    atoms.res_id = np.array([r[1] for r in records])
    atoms.res_name = np.array(["GLY"] * length)
    atoms.atom_name = np.array([r[2] for r in records])
    atoms.element = np.array([r[3] for r in records])
    atoms.hetero = np.zeros(length, dtype=bool)
    return atoms


def _grid(chain, z, n=6, spacing=3.8):
    """A flat grid of single-atom residues (the selftest synthetic slab)."""
    records = []
    res_id = 1
    for i in range(n):
        for j in range(n):
            records.append((chain, res_id, "CA", "C", i * spacing, j * spacing, z))
            res_id += 1
    return _atom_array(records)


@pytest.fixture()
def facing_grids():
    """Two slabs 3 A apart: the synthetic interface of the reference self-test."""
    return _grid("A", 0.0), _grid("B", -3.0)


def _rotation_z(angle_deg):
    angle = np.deg2rad(angle_deg)
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def _transform(atoms, rotation, shift):
    moved = atoms.copy()
    moved.coord = np.asarray(atoms.coord, dtype=np.float64) @ rotation.T + shift
    return moved


# --- the invariants of the reference self-test ------------------------------


def test_synthetic_interface_buries_surface(facing_grids):
    """dSASA > 0 and dSASA < the free surface area."""
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    assert metrics.interface_area > 0.0

    free = sum(residue_sasa(target).values()) + sum(residue_sasa(binder).values())
    assert metrics.interface_area < free
    # the complex surface is smaller than the two free surfaces
    assert free - metrics.interface_area < free


def test_contacts_are_found_on_both_sides(facing_grids):
    """Contacts are detected and both sides of the interface are non-empty."""
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    assert metrics.n_contact_pairs > 0
    assert len(metrics.target_interface_residues) > 0
    assert len(metrics.binder_interface_residues) > 0
    assert metrics.n_interface_residues == len(metrics.binder_interface_residues)


def test_buried_fraction_is_a_fraction(facing_grids):
    """0 <= frac_binder_buried <= 1."""
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    assert 0.0 <= metrics.frac_binder_buried <= 1.0


def test_hotspot_fields_are_none_without_hotspots(facing_grids):
    """No declared hotspots means no hotspot numbers at all."""
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    assert metrics.hotspot_fraction is None
    assert metrics.n_hotspots_hit is None
    assert metrics.n_hotspots_total is None


def test_empty_hotspot_list_behaves_like_no_hotspots(facing_grids):
    target, binder = facing_grids
    metrics = score_interface(target, binder, hotspots=[])

    assert metrics.hotspot_fraction is None
    assert metrics.n_hotspots_hit is None
    assert metrics.n_hotspots_total is None


# --- edge cases --------------------------------------------------------------


def test_two_chains_far_apart_have_no_interface():
    """Chains that never touch have no contacts, no area and no clashes."""
    target = _grid("A", 0.0, n=3)
    binder = _grid("B", 200.0, n=3)

    metrics = score_interface(target, binder)

    assert metrics.n_contact_pairs == 0
    assert metrics.n_interface_residues == 0
    assert metrics.interface_area == pytest.approx(0.0, abs=0.5)
    assert metrics.interface_area_frac == pytest.approx(0.0, abs=1e-3)
    assert metrics.n_hbonds == 0
    assert metrics.n_clashes == 0
    assert metrics.frac_binder_buried == 0.0
    assert metrics.target_interface_residues == ()
    assert metrics.binder_interface_residues == ()


def test_an_enclosed_binder_residue_counts_as_buried():
    """A binder atom walled in by target atoms is buried and is counted."""
    directions = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
                  (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                directions.append((sx, sy, sz))
    records = []
    for index, direction in enumerate(directions):
        vector = np.asarray(direction, dtype=float)
        vector = vector / np.linalg.norm(vector) * 3.4
        records.append(("A", index + 1, "CA", "C", *vector))
    target = _atom_array(records)
    binder = _atom_array([("B", 1, "CA", "C", 0.0, 0.0, 0.0)])

    metrics = score_interface(target, binder)

    assert metrics.frac_binder_buried == 1.0
    assert buried_binder_residues(target, binder) == {ResidueKey("B", 1)}


def test_hotspot_residue_absent_from_the_structure_is_still_counted():
    """A typo'd hotspot lowers the fraction instead of vanishing."""
    target = _atom_array([("A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    binder = _atom_array([("B", 1, "CA", "C", 0.0, 0.0, 4.0)])

    metrics = score_interface(target, binder, hotspots=[ResidueKey("A", 999)])

    assert metrics.n_hotspots_total == 1
    assert metrics.n_hotspots_hit == 0
    assert metrics.hotspot_fraction == 0.0


def test_hotspot_is_hit_when_any_atom_of_the_residue_is_close():
    """The hit test looks at every atom of the hotspot residue."""
    target = _atom_array(
        [
            ("A", 1, "CA", "C", 0.0, 0.0, 0.0),
            ("A", 1, "CB", "C", 0.0, 0.0, 4.0),
        ]
    )
    binder = _atom_array([("B", 1, "CA", "C", 0.0, 0.0, 7.0)])

    metrics = score_interface(target, binder, hotspots=[ResidueKey("A", 1)])

    # the CA of the hotspot is 7 A away, the CB is 3 A away: the residue is hit
    assert metrics.n_hotspots_total == 1
    assert metrics.n_hotspots_hit == 1
    assert metrics.hotspot_fraction == 1.0


def test_hotspot_cutoff_can_be_overridden():
    """The hotspot distance criterion is a parameter, not a constant."""
    target = _atom_array([("A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    binder = _atom_array([("B", 1, "CA", "C", 0.0, 0.0, 6.0)])
    hotspots = [ResidueKey("A", 1)]

    default = score_interface(target, binder, hotspots=hotspots)
    assert default.n_hotspots_hit == 0
    assert default.hotspot_fraction == 0.0

    loosened = score_interface(target, binder, hotspots=hotspots, hotspot_cutoff=7.0)
    assert loosened.n_hotspots_hit == 1
    assert loosened.hotspot_fraction == 1.0

    tightened = score_interface(target, binder, hotspots=hotspots, hotspot_cutoff=2.0)
    assert tightened.n_hotspots_hit == 0


def test_hotspot_default_cutoff_is_five_angstrom():
    assert HOTSPOT_CUTOFF == 5.0


def test_clash_between_two_atoms_is_counted():
    """Two heavy atoms 1.5 A apart across the interface are one clash."""
    target = _atom_array([("A", 1, "CA", "C", 0.0, 0.0, 0.0)])
    binder = _atom_array([("B", 1, "CA", "C", 1.5, 0.0, 0.0)])

    metrics = score_interface(target, binder)

    assert metrics.n_clashes == 1


def test_rotated_copy_gives_identical_metrics(facing_grids):
    """A rigid transform of the complex rotates both chains.

    Every distance-based metric is reproduced exactly. The surface areas
    come from a sampled estimator (Shrake-Rupley on a fixed set of surface
    points in the global frame), which is not exactly rotation-equivariant,
    so the areas are reproduced to about one percent.
    """
    target, binder = facing_grids
    rotation = _rotation_z(37.0)
    shift = np.array([5.0, -3.0, 2.0])

    original = score_interface(target, binder)
    rotated = score_interface(
        _transform(target, rotation, shift),
        _transform(binder, rotation, shift),
    )

    for name in ("n_contact_pairs", "n_interface_residues", "n_hbonds", "n_clashes"):
        assert getattr(rotated, name) == getattr(original, name), name
    assert rotated.target_interface_residues == original.target_interface_residues
    assert rotated.binder_interface_residues == original.binder_interface_residues
    assert rotated.interface_area == pytest.approx(original.interface_area, rel=0.02)
    assert rotated.interface_area_frac == pytest.approx(
        original.interface_area_frac, rel=0.02
    )
    assert rotated.frac_binder_buried == pytest.approx(
        original.frac_binder_buried, abs=1e-4
    )


def test_negative_interface_area_is_reported_not_clamped():
    """A complex with atoms outside both sides gives a negative area."""
    target = _grid("A", 0.0, n=3)
    binder = _grid("B", -3.0, n=3)
    other = _grid("C", 100.0, n=3)

    with pytest.warns(NegativeInterfaceAreaWarning):
        metrics = score_interface(target, binder, additional_atoms=other)

    assert metrics.interface_area < 0.0
    assert metrics.has_negative_area is True


def test_hotspot_may_be_given_as_a_mapping():
    """The campaign configuration format is accepted as well."""
    target = _atom_array([("A", 7, "CA", "C", 0.0, 0.0, 0.0)])
    binder = _atom_array([("B", 1, "CA", "C", 0.0, 0.0, 3.0)])

    metrics = score_interface(target, binder, hotspots=[{"chain": "A", "resnum": 7}])

    assert metrics.n_hotspots_total == 1
    assert metrics.n_hotspots_hit == 1


def test_score_complex_splits_on_the_named_chains(facing_grids):
    """Chain assignment is explicit; a missing chain is an error, not a guess."""
    target, binder = facing_grids
    complex_atoms = struc.concatenate([target, binder])

    metrics = score_complex(complex_atoms, ["B"])

    assert metrics.n_contact_pairs == score_interface(target, binder).n_contact_pairs
    with pytest.raises(KeyError):
        score_complex(complex_atoms, ["Z"])


def test_interface_residue_keys_helper_agrees_with_the_metrics(facing_grids):
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    target_keys, binder_keys = interface_residue_keys(target, binder)

    assert target_keys == metrics.target_interface_residues
    assert binder_keys == metrics.binder_interface_residues


def test_buried_binder_residues_helper(facing_grids):
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    buried = buried_binder_residues(target, binder)

    assert buried <= set(metrics.binder_interface_residues)
    assert len(buried) / len(residue_sasa(binder)) == pytest.approx(
        metrics.frac_binder_buried, abs=1e-4
    )


def test_per_residue_sasa_covers_every_residue():
    atoms = _atom_array(
        [
            ("A", 1, "CA", "C", 0.0, 0.0, 0.0),
            ("A", 1, "CB", "C", 0.0, 0.0, 1.5),
            ("A", 2, "CA", "C", 3.8, 0.0, 0.0),
        ]
    )

    per_residue = residue_sasa(atoms)

    assert set(per_residue) == {ResidueKey("A", 1), ResidueKey("A", 2)}
    assert per_residue[ResidueKey("A", 1)] > per_residue[ResidueKey("A", 2)]


def test_backbone_only_design_is_flagged_by_the_caller():
    """A backbone-only binder is detected; the numbers are only comparable
    within the same class of designs."""
    target = _atom_array(
        [
            ("A", 1, "N", "N", 0.0, 0.0, 0.0),
            ("A", 1, "CA", "C", 1.5, 0.0, 0.0),
            ("A", 1, "C", "C", 2.5, 1.0, 0.0),
            ("A", 1, "O", "O", 2.5, 2.2, 0.0),
        ]
    )
    binder = _atom_array(
        [
            ("B", 1, "N", "N", 0.0, 0.0, 4.0),
            ("B", 1, "CA", "C", 1.5, 0.0, 4.0),
            ("B", 1, "C", "C", 2.5, 1.0, 4.0),
            ("B", 1, "O", "O", 2.5, 2.2, 4.0),
        ]
    )

    assert is_backbone_only(binder) is True
    assert is_backbone_only(target) is True

    metrics = score_interface(target, binder)

    # the caller is expected to flag this, the module does not change the numbers
    assert metrics.n_hbonds == 0
    assert metrics.interface_area > 0.0


def test_metrics_rows_expose_only_scalars(facing_grids):
    target, binder = facing_grids
    metrics = score_interface(target, binder)

    row = metrics.as_row()

    assert set(row) == set(metrics.SCALAR_FIELDS)
    assert set(metrics.as_dict()) >= set(metrics.SCALAR_FIELDS)
