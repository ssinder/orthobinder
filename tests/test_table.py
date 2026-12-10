"""Tests for the designs table and its provenance model."""

from __future__ import annotations

from pathlib import Path

import pytest

from orthobinder.core.table import (
    COLUMN_INDEX,
    COLUMNS,
    DesignsTable,
    Provenance,
    aggregate_seeds,
    check_weight_directions,
    column,
    columns_by,
)


def test_schema_is_self_consistent():
    names = [c.name for c in COLUMNS]
    assert len(names) == len(set(names)), "duplicate column names"
    assert all(c.description for c in COLUMNS), "every column needs a description"
    assert column("i_pTM").provenance is Provenance.GENERATOR
    assert column("ef2_ipsae_min").provenance is Provenance.RESCORER
    assert column("interface_area").provenance is Provenance.GEOMETRY
    assert column("composite_score").provenance is Provenance.DERIVED


def test_identity_columns_are_not_evidence():
    identity = columns_by(Provenance.IDENTITY)
    generator = columns_by(Provenance.GENERATOR)
    assert "Design" in identity and "Sequence" in identity
    assert not set(identity) & set(generator)
    assert "i_pTM" in generator


def test_provenance_partition_is_meaningful():
    generator = columns_by(Provenance.GENERATOR)
    rescorer = columns_by(Provenance.RESCORER)
    assert "i_pTM" in generator and "i_pTM" not in rescorer
    assert "ef2_ipsae_min" in rescorer
    # The self-reported interface score and the independent one must both exist.
    assert "i_pTM" in generator and "boltz_iptm" in rescorer


def test_unknown_column_raises():
    with pytest.raises(KeyError):
        column("not_a_column")


def test_add_row_coerces_to_declared_types():
    table = DesignsTable.from_rows([{"Design": "d1", "Length": "65", "i_pTM": "0.8", "backbone_only": "true"}])
    row = table.rows[0]
    assert row["Length"] == 65 and isinstance(row["Length"], int)
    assert row["i_pTM"] == pytest.approx(0.8)
    assert row["backbone_only"] is True


def test_empty_and_nan_cells_become_none():
    table = DesignsTable.from_rows([{"Design": "d1", "i_pTM": "", "pLDDT": "nan", "pTM": None}])
    row = table.rows[0]
    assert row["i_pTM"] is None and row["pLDDT"] is None and row["pTM"] is None


def test_column_order_follows_schema_then_extras():
    table = DesignsTable.from_rows([{"zzz_extra": 1, "i_pTM": 0.5, "Design": "d1"}])
    names = table.column_names()
    assert names.index("Design") < names.index("i_pTM") < names.index("zzz_extra")


def test_csv_roundtrip(tmp_path: Path):
    table = DesignsTable.from_rows(
        [
            {"Design": "d1", "Model": 1, "i_pTM": 0.71, "Sequence": "ACDE", "backbone_only": False},
            {"Design": "d2", "Model": 2, "i_pTM": None, "Sequence": "FGHI", "backbone_only": True},
        ]
    )
    path = table.to_csv(tmp_path / "out" / "designs.csv")
    again = DesignsTable.from_csv(path)
    assert len(again) == 2
    assert again.rows[0]["Sequence"] == "ACDE"
    assert again.rows[0]["i_pTM"] == pytest.approx(0.71)
    assert again.rows[1]["i_pTM"] is None
    assert again.rows[1]["backbone_only"] is True


def test_sort_keeps_missing_values_last():
    table = DesignsTable.from_rows(
        [{"Design": "a", "i_pTM": None}, {"Design": "b", "i_pTM": 0.9}, {"Design": "c", "i_pTM": 0.2}]
    )
    table.sort("i_pTM", descending=True)
    assert [r["Design"] for r in table.rows] == ["b", "c", "a"]


def test_merge_suffixes_colliding_columns():
    left = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "boltz_iptm": 0.5}])
    right = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "boltz_iptm": 0.7, "ipsae_min": 0.6}])
    merged = left.merge(right, on=["Design", "Model"])
    row = merged.rows[0]
    assert row["boltz_iptm"] == pytest.approx(0.5)
    assert row["boltz_iptm_refold"] == pytest.approx(0.7)
    assert row["ipsae_min"] == pytest.approx(0.6)


def test_merge_left_keeps_unmatched_rows():
    left = DesignsTable.from_rows([{"Design": "d1", "Model": 1}, {"Design": "d2", "Model": 1}])
    right = DesignsTable.from_rows([{"Design": "d1", "Model": 1, "ipsae_min": 0.6}])
    merged = left.merge(right, on=["Design", "Model"])
    assert len(merged) == 2
    assert merged.rows[1]["ipsae_min"] is None


def test_require_reports_missing_and_empty_columns():
    table = DesignsTable.from_rows([{"Design": "d1", "i_pTM": 0.5}])
    with pytest.raises(KeyError):
        table.require(["ef2_ipsae_min"])
    table.add_row({"Design": "d2", "i_pTM": 0.4, "ef2_ipsae_min": None})
    with pytest.raises(ValueError):
        table.require(["ef2_ipsae_min"])


def test_select_and_filter():
    table = DesignsTable.from_rows(
        [{"Design": "d1", "i_pTM": 0.9}, {"Design": "d2", "i_pTM": 0.1}]
    )
    assert table.select(["Design"]).column_names() == ["Design"]
    good = table.filter(lambda r: (r.get("i_pTM") or 0) > 0.5)
    assert [r["Design"] for r in good.rows] == ["d1"]


def test_set_validates_length():
    table = DesignsTable.from_rows([{"Design": "d1"}, {"Design": "d2"}])
    table.set("composite_score", [0.1, 0.2])
    assert table.get("composite_score") == [0.1, 0.2]
    with pytest.raises(ValueError):
        table.set("composite_score", [0.1])


def test_aggregate_seeds_takes_the_worst_and_the_mean():
    per_seed = DesignsTable.from_rows(
        [
            {"Design": "d1", "Model": 1, "seed": 1, "ipsae_min": 0.8},
            {"Design": "d1", "Model": 1, "seed": 2, "ipsae_min": 0.4},
            {"Design": "d2", "Model": 1, "seed": 1, "ipsae_min": 0.5},
        ]
    )
    agg = aggregate_seeds(
        per_seed, group_by=["Design", "Model"], aggregations={"ipsae_min": "min"}
    )
    by_design = {r["Design"]: r["ipsae_min"] for r in agg.rows}
    assert by_design["d1"] == pytest.approx(0.4)
    assert by_design["d2"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        aggregate_seeds(per_seed, ["Design"], {"ipsae_min": "median"})


def test_weight_direction_check_catches_a_backwards_weight():
    warnings = check_weight_directions(
        {"ef2_ipsae_min": 3.0, "n_clashes": 1.0, "i_pTM": -0.3, "unknown_metric": 1.0}
    )
    assert any("n_clashes" in w for w in warnings)
    assert any("i_pTM" in w for w in warnings)
    assert not any("ef2_ipsae_min" in w for w in warnings)
    assert not any("unknown_metric" in w for w in warnings)


def test_every_rescorer_column_is_not_generator():
    for name in columns_by(Provenance.RESCORER):
        assert COLUMN_INDEX[name].provenance is not Provenance.GENERATOR
