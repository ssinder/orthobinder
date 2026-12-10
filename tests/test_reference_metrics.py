"""Cross-validation against an independent implementation.

``tests/fixtures/reference_metrics.json`` was captured from a different
implementation of the same metrics - see
``scripts/crossvalidate/capture_reference.py``. The test asserts that this
package agrees with it on a fixed synthetic complex.

Two tolerances, on purpose:

* **Distance metrics** (contacts, polar contacts, clashes, hotspots) depend only
  on coordinates and cutoffs, so they must agree exactly.
* **Surface-area metrics** come from Shrake-Rupley sampling, whose point set
  differs between library versions. They are compared with a few percent of
  slack, so a newer biotite does not turn into a false failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("biotite")

from orthobinder.core import structure as st
from orthobinder.core.interface import score_complex

FIXTURES = Path(__file__).parent / "fixtures"

EXACT_METRICS = (
    "n_contact_pairs",
    "n_interface_residues",
    "n_hbonds",
    "n_clashes",
    "hotspot_fraction",
    "n_hotspots_hit",
    "n_hotspots_total",
)
AREA_METRICS = ("interface_area", "interface_area_frac", "frac_binder_buried")


def _score():
    reference = json.loads((FIXTURES / "reference_metrics.json").read_text())
    atoms = st.read_structure(FIXTURES / reference["pdb"])
    metrics = score_complex(
        atoms, reference["binder_chains"], reference["hotspots"]
    )
    return reference["metrics"], metrics


def test_distance_metrics_match_the_reference_exactly():
    expected, ours = _score()
    for name in EXACT_METRICS:
        assert getattr(ours, name) == expected[name], name


def test_area_metrics_match_within_sampling_tolerance():
    expected, ours = _score()
    for name in AREA_METRICS:
        assert getattr(ours, name) == pytest.approx(expected[name], rel=0.05, abs=1.0), name


def test_the_fixture_exercises_more_than_a_trivial_interface():
    _, ours = _score()
    # A fixture where everything is zero would prove nothing.
    assert ours.n_contact_pairs > 0
    assert ours.interface_area > 0
    assert ours.n_hotspots_total == 1
