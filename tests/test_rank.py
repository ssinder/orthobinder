"""Tests for the ranking policy - the part that decides what gets synthesised."""

from __future__ import annotations

import pytest

from orthobinder.core.table import DesignsTable
from orthobinder.pipeline.rank import (
    DEFAULT_WEIGHTS,
    RankingPolicy,
    composite_score,
    normalise,
    rank,
)


def _table(rows):
    return DesignsTable.from_rows(rows)


def test_normalise_scales_into_unit_range():
    assert normalise([0.0, 5.0, 10.0]) == [0.0, 0.5, 1.0]


def test_normalise_fills_missing_with_the_median():
    values = normalise([1.0, None, 3.0])
    assert values[1] == pytest.approx(0.5)


def test_normalise_of_an_all_missing_column_is_zero():
    assert normalise([None, None]) == [0.0, 0.0]


def test_normalise_of_a_constant_column_is_one():
    assert normalise([2.0, 2.0, 2.0]) == [1.0, 1.0, 1.0]


def test_normalise_ignores_non_numeric_values():
    assert normalise(["abc", 1.0, 3.0])[0] == pytest.approx(0.5)


def test_composite_uses_only_present_columns():
    table = _table([{"ef2_ipsae_min": 0.9}, {"ef2_ipsae_min": 0.1}])
    scores = composite_score(table, DEFAULT_WEIGHTS)
    assert scores[0] > scores[1]


def test_rank_refuses_a_table_with_no_independent_evidence():
    table = _table([{"Design": "d1", "i_pTM": 0.9}, {"Design": "d2", "i_pTM": 0.2}])
    with pytest.raises(ValueError, match="refusing to rank"):
        rank(table)


def test_rank_can_be_forced_to_use_self_reported_metrics():
    table = _table([{"Design": "d1", "i_pTM": 0.9}, {"Design": "d2", "i_pTM": 0.2}])
    ranked = rank(table, RankingPolicy(allow_self_reported=True, require_independent=False))
    assert [r["Design"] for r in ranked.rows] == ["d1", "d2"]
    assert [r["Rank"] for r in ranked.rows] == [1, 2]


def test_independent_rescoring_outranks_a_confident_generator():
    table = _table(
        [
            {"Design": "selfconfident", "i_pTM": 0.95, "ef2_ipsae_min": 0.10},
            {"Design": "crossvalidated", "i_pTM": 0.60, "ef2_ipsae_min": 0.85},
        ]
    )
    ranked = rank(table)
    assert ranked.rows[0]["Design"] == "crossvalidated"


def test_min_ipsae_gate_drops_weak_designs():
    table = _table(
        [
            {"Design": "good", "ef2_ipsae_min": 0.8},
            {"Design": "weak", "ef2_ipsae_min": 0.2},
        ]
    )
    ranked = rank(table, RankingPolicy(min_ipsae=0.5))
    assert [r["Design"] for r in ranked.rows] == ["good"]


def test_min_ipsae_gate_can_empty_the_table():
    table = _table([{"Design": "weak", "ef2_ipsae_min": 0.1}])
    with pytest.raises(ValueError, match="no design passed"):
        rank(table, RankingPolicy(min_ipsae=0.5))


def test_top_limits_the_shortlist():
    rows = [{"Design": f"d{i}", "ef2_ipsae_min": i / 10} for i in range(10)]
    ranked = rank(_table(rows), RankingPolicy(top=3))
    assert len(ranked) == 3
    assert ranked.rows[0]["Design"] == "d9"


def test_empty_table_is_an_error():
    with pytest.raises(ValueError, match="empty table"):
        rank(DesignsTable())


def test_policy_validation_catches_contradictions():
    problems = RankingPolicy(require_independent=True, allow_self_reported=True).validate()
    assert any("contradict" in p for p in problems)
    assert any("ph_mode" in p for p in RankingPolicy(ph_mode="target").validate())
    assert any("identity" in p for p in RankingPolicy(identity=1.5).validate())


def test_default_weights_do_not_point_the_wrong_way():
    assert RankingPolicy().validate() == []


def test_ph_minimise_penalises_charge_shift():
    table = _table(
        [
            {"Design": "stable", "ef2_ipsae_min": 0.5, "d_net_charge": 0.1},
            {"Design": "shifty", "ef2_ipsae_min": 0.5, "d_net_charge": 4.0},
        ]
    )
    ranked = rank(table, RankingPolicy(ph_mode="minimise"))
    assert ranked.rows[0]["Design"] == "stable"


def test_ph_target_penalises_both_directions():
    table = _table(
        [
            {"Design": "on_target", "ef2_ipsae_min": 0.5, "d_net_charge": 2.0},
            {"Design": "too_flat", "ef2_ipsae_min": 0.5, "d_net_charge": 0.0},
            {"Design": "too_steep", "ef2_ipsae_min": 0.5, "d_net_charge": 6.0},
        ]
    )
    ranked = rank(table, RankingPolicy(ph_mode="target", ph_target=2.0))
    assert ranked.rows[0]["Design"] == "on_target"


def test_policy_round_trips_through_a_dict():
    policy = RankingPolicy(min_ipsae=0.4, top=5)
    assert policy.as_dict()["min_ipsae"] == 0.4
    assert policy.as_dict()["top"] == 5

def test_sequence_deduplication_drops_a_near_duplicate():
    table = _table(
        [
            {"Design": "best", "Sequence": "ACDEFGHIKLMNPQRSTVWY", "ef2_ipsae_min": 0.9},
            {"Design": "variant", "Sequence": "ACDEFGHIKLMNPQRSTVWA", "ef2_ipsae_min": 0.8},
            {"Design": "other", "Sequence": "WWWWWWWWWWWWWWWWWWWW", "ef2_ipsae_min": 0.7},
        ]
    )
    ranked = rank(table, RankingPolicy(identity=0.9))
    assert [r["Design"] for r in ranked.rows] == ["best", "other"]


def test_sequence_deduplication_can_be_disabled():
    table = _table(
        [
            {"Design": "a", "Sequence": "ACDEFGHIKLMNPQRSTVWY", "ef2_ipsae_min": 0.9},
            {"Design": "b", "Sequence": "ACDEFGHIKLMNPQRSTVWY", "ef2_ipsae_min": 0.8},
        ]
    )
    assert len(rank(table, RankingPolicy(identity=1.0))) == 2


def test_fold_deduplication_merges_one_scaffold(tmp_path):
    pytest.importorskip("biotite")

    import math

    def write(path, twist=0.0, rotate=0.0, shift=(0.0, 0.0, 0.0)):
        """Write a 6-residue backbone, optionally twisted, rotated and moved."""
        lines = []
        serial = 1
        cos, sin = math.cos(rotate), math.sin(rotate)
        for i in range(6):
            x = 3.8 * i
            y = twist * i
            for j, (name, element) in enumerate([("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]):
                px, py, pz = x + j, y, 0.0
                rx = px * cos - py * sin + shift[0]
                ry = px * sin + py * cos + shift[1]
                rz = pz + shift[2]
                lines.append(
                    f"ATOM  {serial:5d} {name:<4s} ALA B{i + 1:4d}    "
                    f"{rx:8.3f}{ry:8.3f}{rz:8.3f}  1.00  0.00          {element:>2s}"
                )
                serial += 1
        lines.append("END")
        path.write_text("\n".join(lines) + "\n")

    original = tmp_path / "original.pdb"
    moved = tmp_path / "moved.pdb"
    different = tmp_path / "different.pdb"
    write(original)
    # Same scaffold, rigidly rotated and translated: must be recognised as one fold.
    write(moved, rotate=0.6, shift=(12.0, -4.0, 7.0))
    # A genuinely different trace: must not be merged.
    write(different, twist=4.0)

    table = _table(
        [
            {"Design": "a", "Sequence": "AAAAAA", "pdb_path": str(original), "binder_chains": "B", "ef2_ipsae_min": 0.9},
            {"Design": "b", "Sequence": "CCCCCC", "pdb_path": str(moved), "binder_chains": "B", "ef2_ipsae_min": 0.8},
            {"Design": "c", "Sequence": "DDDDDD", "pdb_path": str(different), "binder_chains": "B", "ef2_ipsae_min": 0.7},
        ]
    )
    ranked = rank(table, RankingPolicy(fold_rmsd=0.5, identity=1.0))
    assert [r["Design"] for r in ranked.rows] == ["a", "c"]


def test_fold_deduplication_keeps_an_unreadable_structure():
    table = _table(
        [
            {"Design": "a", "Sequence": "AAAAAA", "pdb_path": "missing.pdb", "binder_chains": "B", "ef2_ipsae_min": 0.9},
        ]
    )
    ranked = rank(table, RankingPolicy(fold_rmsd=2.0, identity=1.0))
    assert [r["Design"] for r in ranked.rows] == ["a"]
