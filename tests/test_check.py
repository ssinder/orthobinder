"""Tests for the submission self-check."""

from __future__ import annotations

import json
from pathlib import Path

from orthobinder.pipeline.check import check_submission, read_fasta


def _submission(root: Path, sequences: list[str], ranks: list[str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fasta = "".join(f">{i + 1}_d{i + 1}\n{seq}\n" for i, seq in enumerate(sequences))
    (root / "submission.fasta").write_text(fasta, encoding="utf-8")
    ranks = ranks or [str(i + 1) for i in range(len(sequences))]
    rows = ["Rank,Design,Sequence"] + [
        f"{rank},d{i + 1},{seq}" for i, (rank, seq) in enumerate(zip(ranks, sequences))
    ]
    (root / "ranked.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "scoring_config.json").write_text(
        json.dumps({"n_designs": len(sequences)}), encoding="utf-8"
    )
    structures = root / "structures"
    structures.mkdir(exist_ok=True)
    for i in range(len(sequences)):
        (structures / f"{i + 1}_d{i + 1}.pdb").write_text("ATOM")
    return root


def test_read_fasta_handles_multiline_and_missing(tmp_path: Path):
    path = tmp_path / "x.fasta"
    path.write_text(">a\nACDE\nFGHI\n>b\nKLMN\n", encoding="utf-8")
    assert read_fasta(path) == [("a", "ACDEFGHI"), ("b", "KLMN")]
    assert read_fasta(tmp_path / "nope.fasta") == []


def test_a_consistent_submission_passes(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL", "MNPQRSTVWY"])
    report = check_submission(root)
    assert report.ok, report.failures
    assert "submission is consistent" in report.render()


def test_a_missing_directory_fails(tmp_path: Path):
    report = check_submission(tmp_path / "nothing")
    assert not report.ok


def test_a_duplicated_sequence_fails(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL", "ACDEFGHIKL"])
    report = check_submission(root)
    assert "no duplicated sequence" in report.failures


def test_non_standard_residues_fail(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKX"])
    report = check_submission(root)
    assert "only the twenty standard amino acids" in report.failures


def test_a_gap_in_the_ranks_fails(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL", "MNPQRSTVWY"], ranks=["1", "3"])
    report = check_submission(root)
    assert "ranks are 1..N without gaps" in report.failures


def test_fasta_and_table_disagreement_fails(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL", "MNPQRSTVWY"])
    (root / "ranked.csv").write_text("Rank,Design,Sequence\n1,d1,WWWWWWWWWW\n2,d2,MNPQRSTVWY\n")
    report = check_submission(root)
    assert "fasta and table agree row by row" in report.failures


def test_length_limits_are_optional(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL"])
    assert check_submission(root).ok
    assert "lengths within 40-100" in check_submission(root, min_length=40, max_length=100).failures
    assert check_submission(root, min_length=5, max_length=20).ok


def test_a_missing_structure_fails(tmp_path: Path):
    root = _submission(tmp_path / "submit", ["ACDEFGHIKL", "MNPQRSTVWY"])
    (root / "structures" / "2_d2.pdb").unlink()
    report = check_submission(root)
    assert "one structure per ranked design" in report.failures
