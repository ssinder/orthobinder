"""Tests for multi-target conservation.

Everything here is synthetic: a short peptide written as PDB text, a few
variants of it, and one design complex.  No real target structure, sequence
or campaign result appears in this file.

The cases that matter:

* a variant that is identical to the reference,
* a variant with one substituted residue (identity drops below 1.0),
* a variant with an inserted residue, which shifts every residue number
  after the insertion - the mapping must survive that,
* a variant that is *missing* a residue the reference has, which must be
  reported as skipped rather than silently counted as conserved.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("biotite")

from orthobinder.core import conservation as cons

ONE_TO_THREE = {
    "A": "ALA",
    "G": "GLY",
    "S": "SER",
    "L": "LEU",
    "D": "ASP",
    "E": "GLU",
    "K": "LYS",
    "R": "ARG",
    "W": "TRP",
    "T": "THR",
}


def _atom(serial: int, name: str, res_name: str, chain: str, res_id: int, xyz, element: str) -> str:
    x, y, z = xyz
    # Fixed-width PDB columns: atom name 13-16, resName 18-20, chain 22,
    # resSeq 23-26, xyz 31-54, element 77-78.
    return (
        f"ATOM  {serial:5d} {name:<4s} {res_name:>3s} {chain}{res_id:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}"
    )


def _chain_lines(
    sequence: str,
    chain: str,
    serial_start: int = 1,
    x0: float = 0.0,
    y0: float = 0.0,
    spacing: float = 10.0,
) -> list[str]:
    """One stretched-out chain: N, CA, C, O and CB per residue."""
    lines: list[str] = []
    serial = serial_start
    for index, letter in enumerate(sequence):
        res_name = ONE_TO_THREE[letter]
        x = x0 + spacing * index
        lines += [
            _atom(serial, "N", res_name, chain, index + 1, (x, y0, 0.0), "N"),
            _atom(serial + 1, "CA", res_name, chain, index + 1, (x + 1.5, y0, 0.0), "C"),
            _atom(serial + 2, "C", res_name, chain, index + 1, (x + 2.5, y0 + 1.0, 0.0), "C"),
            _atom(serial + 3, "O", res_name, chain, index + 1, (x + 2.5, y0 + 2.2, 0.0), "O"),
        ]
        serial += 4
        if letter != "G":
            lines.append(
                _atom(serial, "CB", res_name, chain, index + 1, (x + 1.5, y0 - 1.5, 0.5), "C")
            )
            serial += 1
    return lines


def _write_pdb(path: Path, chains: dict[str, tuple[str, float, float]]) -> Path:
    """Write a PDB from {chain: (sequence, x0, y0)}."""
    lines: list[str] = []
    serial = 1
    for chain, (sequence, x0, y0) in chains.items():
        chunk = _chain_lines(sequence, chain, serial, x0, y0)
        lines += chunk
        serial += len(chunk) + 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


REFERENCE_SEQUENCE = "AGSLDEKR"


@pytest.fixture()
def reference_pdb(tmp_path: Path) -> Path:
    return _write_pdb(tmp_path / "reference.pdb", {"A": (REFERENCE_SEQUENCE, 0.0, 0.0)})


@pytest.fixture()
def identical_variant(tmp_path: Path, reference_pdb: Path) -> Path:
    return _write_pdb(tmp_path / "identical.pdb", {"A": (REFERENCE_SEQUENCE, 0.0, 0.0)})


@pytest.fixture()
def substituted_variant(tmp_path: Path) -> Path:
    # Leu 4 becomes Trp: one position differs from the reference.
    return _write_pdb(tmp_path / "substituted.pdb", {"A": ("AGSWDEKR", 0.0, 0.0)})


@pytest.fixture()
def inserted_variant(tmp_path: Path) -> Path:
    # An extra Trp after position 3 shifts every later residue number by one.
    return _write_pdb(tmp_path / "inserted.pdb", {"A": ("AGSWLDEKR", 0.0, 0.0)})


@pytest.fixture()
def deleted_variant(tmp_path: Path) -> Path:
    # Leu 4 is gone from the variant: the reference position 4 has no
    # counterpart and must be reported as skipped.
    return _write_pdb(tmp_path / "deleted.pdb", {"A": ("AGSDEKR", 0.0, 0.0)})


def test_identical_variant_conserves_every_position(
    reference_pdb: Path, identical_variant: Path
):
    result = cons.conserved_sites(reference_pdb, [identical_variant])

    assert result.n_variants == 1
    assert result.n_skipped == 0
    assert [site.resnum for site in result.sites] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(site.identity == 1.0 for site in result.sites)
    assert all(site.n_targets == 2 for site in result.sites)


def test_reference_positions_are_used_not_variant_numbers(
    reference_pdb: Path, inserted_variant: Path
):
    """The insertion shifts the variant's numbering; the report is in
    reference numbering and the sites are still found."""
    result = cons.conserved_sites(reference_pdb, [inserted_variant])

    assert [site.resnum for site in result.sites] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(site.identity == 1.0 for site in result.sites)
    # The variant has nine residues; the reference has eight.  The extra
    # variant residue has no reference counterpart and is simply not a
    # reference site.
    assert result.n_sites == 8


def test_substitution_lowers_identity_and_is_skipped_at_threshold_one(
    reference_pdb: Path, substituted_variant: Path
):
    result = cons.conserved_sites(reference_pdb, [substituted_variant])

    assert 4 not in [site.resnum for site in result.sites]
    skipped = [site for site in result.skipped if site.resnum == 4]
    assert len(skipped) == 1
    assert skipped[0].reason == "identity_below_threshold"
    assert skipped[0].identity == 0.0


def test_relaxed_identity_threshold_keeps_the_substituted_site(
    reference_pdb: Path, substituted_variant: Path, identical_variant: Path
):
    """Two variants, one of them substituted: the position is half conserved."""
    result = cons.conserved_sites(
        reference_pdb, [identical_variant, substituted_variant], min_identity=0.5
    )

    assert 4 in [site.resnum for site in result.sites]
    site = next(s for s in result.sites if s.resnum == 4)
    assert site.identity == pytest.approx(0.5)
    assert not [s for s in result.skipped if s.resnum == 4]


def test_identity_threshold_of_one_drops_the_substituted_site(
    reference_pdb: Path, substituted_variant: Path, identical_variant: Path
):
    result = cons.conserved_sites(
        reference_pdb, [identical_variant, substituted_variant], min_identity=1.0
    )

    assert 4 not in [site.resnum for site in result.sites]
    skipped = [site for site in result.skipped if site.resnum == 4]
    assert skipped[0].reason == "identity_below_threshold"
    assert skipped[0].identity == pytest.approx(0.5)


def test_position_missing_from_a_variant_is_skipped_and_visible(
    reference_pdb: Path, deleted_variant: Path
):
    result = cons.conserved_sites(reference_pdb, [deleted_variant])

    assert 4 not in [site.resnum for site in result.sites]
    skipped = [site for site in result.skipped if site.resnum == 4]
    assert len(skipped) == 1
    assert skipped[0].reason == "missing_in_variant"
    assert str(deleted_variant) in skipped[0].missing_in
    # Everything else is still conserved.
    assert result.n_sites == 7


def test_missing_position_is_reported_even_when_other_variants_are_aligned(
    reference_pdb: Path, deleted_variant: Path, identical_variant: Path
):
    result = cons.conserved_sites(
        reference_pdb, [identical_variant, deleted_variant]
    )

    skipped = [site for site in result.skipped if site.resnum == 4]
    assert len(skipped) == 1
    assert skipped[0].reason == "missing_in_variant"
    assert skipped[0].missing_in == (str(deleted_variant),)


def test_sasa_decides_whether_a_site_is_exposed(reference_pdb: Path, identical_variant: Path):
    result = cons.conserved_sites(reference_pdb, [identical_variant])

    assert all(site.sasa > 0.0 for site in result.sites)
    # A threshold nothing can reach turns every site into a buried one.
    strict = cons.conserved_sites(
        reference_pdb, [identical_variant], sasa_threshold=1e6
    )
    assert strict.n_sites == result.n_sites
    assert not any(site.on_surface for site in strict.sites)
    assert all(site.on_surface for site in result.sites)


def test_ionizable_residues_are_flagged(reference_pdb: Path, identical_variant: Path):
    result = cons.conserved_sites(reference_pdb, [identical_variant])

    by_resnum = {site.resnum: site for site in result.sites}
    assert by_resnum[5].resname == "ASP" and by_resnum[5].is_ionizable
    assert by_resnum[6].resname == "GLU" and by_resnum[6].is_ionizable
    assert by_resnum[7].resname == "LYS" and by_resnum[7].is_ionizable
    assert by_resnum[8].resname == "ARG" and by_resnum[8].is_ionizable
    assert by_resnum[1].resname == "ALA" and not by_resnum[1].is_ionizable


def test_hotspots_rank_by_exposure_then_charge(reference_pdb: Path, identical_variant: Path):
    hotspots = cons.multi_target_hotspots(reference_pdb, [identical_variant])

    assert hotspots
    scores = [hotspot.score for hotspot in hotspots]
    assert scores == sorted(scores, reverse=True)
    # The charged residues are lifted above the neutral ones.
    charged = [h for h in hotspots if h.resname in ("ASP", "GLU", "LYS", "ARG")]
    neutral = [h for h in hotspots if h.resname not in ("ASP", "GLU", "LYS", "ARG")]
    assert charged and neutral
    assert min(h.score for h in charged) > max(h.score for h in neutral)


def test_prefer_ionizable_false_removes_the_charge_bonus(
    reference_pdb: Path, identical_variant: Path
):
    hotspots = cons.multi_target_hotspots(
        reference_pdb, [identical_variant], prefer_ionizable=False
    )

    assert hotspots
    assert all(hotspot.ionizable_bonus == 0.0 for hotspot in hotspots)
    assert all(hotspot.charge_bonus == 0.0 for hotspot in hotspots)
    # Without the bonuses the score is the surface term alone.
    for hotspot in hotspots:
        assert hotspot.score == pytest.approx(hotspot.sasa_fraction)


def test_charge_bonus_values(reference_pdb: Path, identical_variant: Path):
    hotspots = cons.multi_target_hotspots(reference_pdb, [identical_variant])
    by_resname = {hotspot.resname: hotspot for hotspot in hotspots}

    assert by_resname["ASP"].charge_bonus == pytest.approx(0.15)
    assert by_resname["GLU"].charge_bonus == pytest.approx(0.15)
    assert by_resname["LYS"].charge_bonus == pytest.approx(0.12)
    assert by_resname["ARG"].charge_bonus == pytest.approx(0.10)
    assert by_resname["ALA"].charge_bonus == 0.0


def test_top_k_limits_the_number_of_hotspots(reference_pdb: Path, identical_variant: Path):
    hotspots = cons.multi_target_hotspots(reference_pdb, [identical_variant], top_k=2)

    assert len(hotspots) == 2


def test_hotspots_ignore_buried_sites(reference_pdb: Path, identical_variant: Path):
    hotspots = cons.multi_target_hotspots(
        reference_pdb, [identical_variant], sasa_threshold=1e6
    )

    assert hotspots == []


def test_conserved_sites_accepts_a_file_without_variants(reference_pdb: Path):
    result = cons.conserved_sites(reference_pdb, [])

    assert result.n_variants == 0
    assert result.n_sites == 0
    # Every position is skipped for the same reason: nothing to compare to.
    assert result.n_skipped == 8
    assert {site.reason for site in result.skipped} == {"no_variants"}


@pytest.fixture()
def design_pdb(tmp_path: Path) -> Path:
    """A two-chain complex: target chain A, binder chain B in front of it.

    The binder sits 4 A away from the target residues around residue 2, so
    only those target residues are contacted.
    """
    lines: list[str] = []
    serial = 1
    target = _chain_lines(REFERENCE_SEQUENCE, "A", serial, 0.0, 0.0)
    lines += target
    serial += len(target) + 1
    # The binder is a short chain parallel to the target, 4 A away, and
    # starts at the fourth reference residue so that it touches it.
    binder = _chain_lines("AGS", "B", serial, 30.0, 4.0, spacing=10.0)
    lines += binder
    lines.append("END")
    path = tmp_path / "design.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_interface_conservation_reports_the_conserved_fraction(
    design_pdb: Path, reference_pdb: Path, identical_variant: Path
):
    summary = cons.interface_conservation(
        design_pdb, ["A"], ["B"], reference_pdb, [identical_variant]
    )

    assert summary.n_interface_target_residues > 0
    assert summary.n_conserved == summary.n_interface_target_residues
    assert summary.conserved_fraction == pytest.approx(1.0)
    assert summary.conserved_residues
    assert summary.conserved_residues == tuple(sorted(summary.conserved_residues))


def test_interface_conservation_drops_the_substituted_residue(
    design_pdb: Path, reference_pdb: Path, substituted_variant: Path
):
    """The binder touches reference residue 4, which the variant changes."""
    summary = cons.interface_conservation(
        design_pdb, ["A"], ["B"], reference_pdb, [substituted_variant]
    )

    assert summary.n_interface_target_residues > 0
    assert summary.n_conserved < summary.n_interface_target_residues
    assert 0.0 <= summary.conserved_fraction < 1.0
    assert "A:4" not in " ".join(summary.conserved_residues)


def test_interface_conservation_without_variants_conserves_nothing(
    design_pdb: Path, reference_pdb: Path
):
    summary = cons.interface_conservation(design_pdb, ["A"], ["B"], reference_pdb, [])

    assert summary.n_interface_target_residues > 0
    assert summary.n_conserved == 0
    assert summary.conserved_fraction == 0.0
    assert summary.conserved_residues == ()


def test_interface_conservation_rejects_a_missing_chain(
    design_pdb: Path, reference_pdb: Path, identical_variant: Path
):
    with pytest.raises(KeyError):
        cons.interface_conservation(
            design_pdb, ["Z"], ["B"], reference_pdb, [identical_variant]
        )


def test_conservation_result_as_dict_is_serialisable(
    reference_pdb: Path, identical_variant: Path
):
    import json

    result = cons.conserved_sites(reference_pdb, [identical_variant])
    payload = json.dumps(result.as_dict())

    assert '"sites"' in payload
    assert result.as_dict()["n_sites"] == result.n_sites
