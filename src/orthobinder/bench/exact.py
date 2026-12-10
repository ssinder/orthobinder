"""Bit-exact comparison of two runs.

When an optimisation claims to be numerically identical, "it looks the same" is
not evidence. This module compares two output directories byte for byte, and
knows which columns may legitimately differ between two runs of the same work
(timings) and which may not (sequences, scores).

The sharpest criterion is the designed sequence in ``trajectory_stats.csv``: it
is produced before the PyRosetta relaxation, so it isolates the design step
from everything downstream of it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

_ITER_RE = re.compile(
    r"^\s*(\d+) models \[(\d+)\] recycles (\d+) hard (\d+) soft (\d+)"
)


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_file_sets(
    root_a: str | Path,
    root_b: str | Path,
    pattern: str,
) -> dict[str, object]:
    """Pair files by name under two roots and compare them by hash."""
    map_a = {p.name: p for p in sorted(Path(root_a).rglob(pattern))}
    map_b = {p.name: p for p in sorted(Path(root_b).rglob(pattern))}
    common = sorted(set(map_a) & set(map_b))
    identical: list[str] = []
    differing: list[str] = []
    for name in common:
        target = identical if sha256_file(map_a[name]) == sha256_file(map_b[name]) else differing
        target.append(name)
    return {
        "pattern": pattern,
        "n_common": len(common),
        "n_identical": len(identical),
        "n_differing": len(differing),
        "only_in_a": sorted(set(map_a) - set(map_b)),
        "only_in_b": sorted(set(map_b) - set(map_a)),
        "differing_files": differing,
    }


def compare_csv(
    path_a: str | Path,
    path_b: str | Path,
    ignore_columns: Sequence[str] = (),
) -> dict[str, object]:
    """Compare two CSV files field by field, optionally ignoring columns."""
    path_a, path_b = Path(path_a), Path(path_b)
    if not (path_a.is_file() and path_b.is_file()):
        return {"file": path_a.name, "present": False}
    lines_a = [
        line for line in path_a.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
    ]
    lines_b = [
        line for line in path_b.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
    ]
    if not ignore_columns or not lines_a:
        differing = sum(1 for x, y in zip(lines_a, lines_b) if x != y)
    else:
        header = lines_a[0].split(",")
        drop = {i for i, name in enumerate(header) if name in set(ignore_columns)}

        def strip(line: str) -> list[str]:
            parts = line.split(",")
            return [p for i, p in enumerate(parts) if i not in drop]

        differing = sum(1 for x, y in zip(lines_a, lines_b) if strip(x) != strip(y))
    return {
        "file": path_a.name,
        "present": True,
        "n_lines_a": len(lines_a),
        "n_lines_b": len(lines_b),
        "n_differing_lines": differing,
        "ignored_columns": list(ignore_columns),
        "byte_identical": sha256_file(path_a) == sha256_file(path_b),
    }


def extract_iteration_lines(log_path: str | Path) -> list[str]:
    """The per-iteration design lines of a run log."""
    path = Path(log_path)
    if not path.is_file():
        return []
    out: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _ITER_RE.match(line):
            out.append(line.rstrip())
    return out


def extract_designed_sequence(root: str | Path) -> str:
    """The sequence AF2 designed, from ``trajectory_stats.csv``.

    It is produced before the relaxation step, which makes it the cleanest
    criterion for "did the design step produce the same thing".
    """
    path = Path(root) / "trajectory_stats.csv"
    if not path.is_file():
        return ""
    lines = [
        line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()
    ]
    if len(lines) < 2:
        return ""
    header = lines[0].split(",")
    if "Sequence" not in header:
        return ""
    index = header.index("Sequence")
    fields = lines[1].split(",")
    return fields[index] if index < len(fields) else ""


def verify_exact(
    root_a: str | Path,
    root_b: str | Path,
    patterns: Iterable[str] = ("*.pdb",),
    csv_names: Iterable[str] = ("trajectory_stats.csv", "mpnn_design_stats.csv"),
    ignore_columns: Sequence[str] = ("time", "duration_s", "wall_s"),
) -> dict[str, object]:
    """Compare two run directories and report every difference."""
    file_sets = [compare_file_sets(root_a, root_b, pattern) for pattern in patterns]
    csvs = [
        compare_csv(Path(root_a) / name, Path(root_b) / name, ignore_columns)
        for name in csv_names
    ]
    sequence_a = extract_designed_sequence(root_a)
    sequence_b = extract_designed_sequence(root_b)
    return {
        "file_sets": file_sets,
        "csvs": csvs,
        "designed_sequence_a": sequence_a,
        "designed_sequence_b": sequence_b,
        "designed_sequence_identical": bool(sequence_a) and sequence_a == sequence_b,
        "identical": (
            all(fs["n_differing"] == 0 and not fs["only_in_a"] and not fs["only_in_b"] for fs in file_sets)
            and all(c.get("n_differing_lines", 0) == 0 for c in csvs if c.get("present"))
            and bool(sequence_a)
            and sequence_a == sequence_b
        ),
    }
