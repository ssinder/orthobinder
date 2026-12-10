"""Self-check of an exported submission.

`export` writes files; this verifies them. The checks are deliberately
boring and deliberately strict, because the failure modes are boring: a FASTA
that disagrees with the table, a duplicated sequence, a rank that skips a
number, a structure that was never copied.

Length limits are optional: a framework does not know a competition's rules,
so the caller states them.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class CheckResult:
    """Outcome of one check."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class SubmissionReport:
    """Every check, and whether the submission passes."""

    results: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append(CheckResult(name=name, ok=ok, detail=detail))

    @property
    def ok(self) -> bool:
        return all(result.ok for result in self.results)

    @property
    def failures(self) -> list[str]:
        return [result.name for result in self.results if not result.ok]

    def render(self) -> str:
        lines = []
        for result in self.results:
            mark = "PASS" if result.ok else "FAIL"
            suffix = f"  ({result.detail})" if result.detail else ""
            lines.append(f"  [{mark}] {result.name}{suffix}")
        lines.append("")
        lines.append("submission is consistent" if self.ok else f"{len(self.failures)} check(s) failed")
        return "\n".join(lines)


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """(name, sequence) pairs, in file order."""
    path = Path(path)
    if not path.is_file():
        return []
    entries: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                entries.append((name, "".join(chunks)))
            name, chunks = line[1:], []
        else:
            chunks.append(line)
    if name is not None:
        entries.append((name, "".join(chunks)))
    return entries


def check_submission(
    directory: str | Path,
    *,
    min_length: int | None = None,
    max_length: int | None = None,
) -> SubmissionReport:
    """Verify an exported submission directory."""
    root = Path(directory)
    report = SubmissionReport()
    report.add("submission directory exists", root.is_dir(), str(root))
    if not root.is_dir():
        return report

    fasta = root / "submission.fasta"
    ranked = root / "ranked.csv"
    config = root / "scoring_config.json"
    report.add("submission.fasta exists", fasta.is_file())
    report.add("ranked.csv exists", ranked.is_file())
    report.add("scoring_config.json exists", config.is_file())

    entries = read_fasta(fasta)
    report.add("fasta has at least one sequence", bool(entries), f"{len(entries)} entries")

    if entries:
        bad_format = [n for n, s in entries if not re.fullmatch(r"[A-Z]+", s)]
        report.add(
            "sequences are clean (upper-case letters only)",
            not bad_format,
            f"{len(bad_format)} malformed",
        )
        non_standard = [n for n, s in entries if set(s) - STANDARD_AMINO_ACIDS]
        report.add(
            "only the twenty standard amino acids",
            not non_standard,
            f"{len(non_standard)} with other letters",
        )
        if min_length is not None or max_length is not None:
            low = min_length if min_length is not None else 0
            high = max_length if max_length is not None else 10**9
            out_of_range = [n for n, s in entries if not (low <= len(s) <= high)]
            report.add(
                f"lengths within {low}-{high}",
                not out_of_range,
                f"{len(out_of_range)} out of range",
            )
        duplicates = {s for _, s in entries if [x for _, x in entries].count(s) > 1}
        report.add("no duplicated sequence", not duplicates, f"{len(duplicates)} duplicated")

    if ranked.is_file() and entries:
        with ranked.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        report.add(
            "ranked.csv has one row per sequence",
            len(rows) == len(entries),
            f"csv {len(rows)} vs fasta {len(entries)}",
        )
        if rows and "Sequence" in rows[0]:
            same = sum(
                1 for (_, seq), row in zip(entries, rows) if row.get("Sequence") == seq
            )
            report.add(
                "fasta and table agree row by row",
                same == len(entries),
                f"{same}/{len(entries)} identical",
            )
        ranks = [row.get("Rank") for row in rows]
        expected = [str(i) for i in range(1, len(rows) + 1)]
        report.add("ranks are 1..N without gaps", ranks == expected)

    if config.is_file() and entries:
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
            report.add(
                "scoring config matches the shortlist",
                payload.get("n_designs") == len(entries),
                f"config {payload.get('n_designs')} vs fasta {len(entries)}",
            )
        except json.JSONDecodeError:
            report.add("scoring config is valid JSON", False)

    structures = root / "structures"
    if structures.is_dir() and entries:
        files = [p for p in structures.iterdir() if p.is_file()]
        report.add(
            "one structure per ranked design",
            len(files) == len(entries),
            f"{len(files)} files for {len(entries)} designs",
        )
    return report
