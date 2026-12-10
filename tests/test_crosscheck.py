"""Tests for the table-to-table cross-check."""

from __future__ import annotations

import pytest

from orthobinder.bench.crosscheck import compare_tables
from orthobinder.core.table import DesignsTable


def _table(rows):
    return DesignsTable.from_rows(rows)


def test_identical_tables_agree():
    rows = [
        {"Design": "d1", "Model": 1, "interface_area": 613.9, "n_contact_pairs": 23},
        {"Design": "d2", "Model": 1, "interface_area": 120.0, "n_contact_pairs": 4},
    ]
    report = compare_tables(_table(rows), _table(rows))
    assert report.ok
    assert report.rows_compared == 2
    assert report.metrics == ("interface_area", "n_contact_pairs")
    assert "all comparable metrics agree" in report.render()


def test_a_disagreement_is_reported_with_its_design():
    ours = _table([{"Design": "d1", "Model": 1, "interface_area": 613.9}])
    reference = _table([{"Design": "d1", "Model": 1, "interface_area": 600.0}])
    report = compare_tables(ours, reference)
    assert not report.ok
    failure = report.failures[0]
    assert failure.design == "d1"
    assert failure.metric == "interface_area"
    assert failure.difference == pytest.approx(13.9)
    assert "FAIL" in report.render()


def test_tolerance_can_be_absolute_or_relative():
    ours = _table([{"Design": "d1", "Model": 1, "interface_area": 101.0}])
    reference = _table([{"Design": "d1", "Model": 1, "interface_area": 100.0}])
    assert not compare_tables(ours, reference, tolerance=0.5).ok
    assert compare_tables(ours, reference, tolerance=0.05, relative=True).ok


def test_rows_only_on_one_side_are_listed():
    ours = _table([{"Design": "d1", "Model": 1, "interface_area": 1.0}, {"Design": "d2", "Model": 1, "interface_area": 2.0}])
    reference = _table([{"Design": "d1", "Model": 1, "interface_area": 1.0}])
    report = compare_tables(ours, reference)
    assert report.rows_compared == 1
    assert report.only_in_ours == ["('d2', 1)"]


def test_missing_values_are_counted_not_failed():
    ours = _table([{"Design": "d1", "Model": 1, "interface_area": None}])
    reference = _table([{"Design": "d1", "Model": 1, "interface_area": 1.0}])
    report = compare_tables(ours, reference, columns=["interface_area"])
    assert report.ok
    assert report.not_comparable == 1
    assert report.differences == []


def test_explicit_columns_win_over_discovery():
    rows = [{"Design": "d1", "Model": 1, "interface_area": 1.0, "n_clashes": 2}]
    report = compare_tables(_table(rows), _table(rows), columns=["n_clashes"])
    assert report.metrics == ("n_clashes",)


def test_a_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        compare_tables(_table([]), _table([]), tolerance=-1.0)
