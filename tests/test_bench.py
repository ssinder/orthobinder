"""Tests for the measurement package: logs, statistics, watchdog, yield, exactness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orthobinder.bench.exact import (
    compare_csv,
    compare_file_sets,
    extract_designed_sequence,
    extract_iteration_lines,
    verify_exact,
)
from orthobinder.bench.logs import parse_log
from orthobinder.bench.stats import bootstrap_ci, median, paired_differences
from orthobinder.bench.watchdog import (
    DEFAULT_CHECKS,
    WatchdogCheck,
    calibrate,
    evaluate,
    firing_check,
)
from orthobinder.bench.yield_bench import (
    ArmRun,
    count_accepted,
    pair_arms,
    per_iteration_cost,
    summarize_arm,
)


def _iteration_line(index: int, plddt: float) -> str:
    return (
        f"{index} models [3] recycles 1 hard 1 soft 0 temp 1 loss 2.80 "
        f"helix 1.62 pae 0.16 i_pae 0.11 con 1.48 i_con 1.47 "
        f"plddt {plddt} ptm 0.85 i_ptm 0.79 rg 0.82"
    )


def _write_log(path: Path, specs: list[dict]) -> Path:
    """Build a BindCraft-like log from trajectory specifications."""
    lines: list[str] = []
    for spec in specs:
        lines.append(f"Starting trajectory: {spec['name']}")
        for index, value in enumerate(spec.get("plddt", []), start=1):
            lines.append(_iteration_line(index, value))
        for event in spec.get("events", []):
            lines.append(event)
        if spec.get("watchdog"):
            at, value, threshold = spec["watchdog"]
            lines.append(
                f"[watchdog] {spec['name']}: aborted at iteration {at}, "
                f"low pLDDT ({value} vs {threshold})"
            )
        if spec.get("duration"):
            hours, minutes, seconds = spec["duration"]
            lines.append(
                f"Starting trajectory took: {hours} hours, {minutes} minutes, {seconds} seconds"
            )
        if spec.get("final_plddt") is not None:
            lines.append(f"Trajectory successful, final pLDDT: {spec['final_plddt']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- log parsing -------------------------------------------------------


def test_parse_log_classifies_every_trajectory(tmp_path: Path):
    log = _write_log(
        tmp_path / "run.log",
        [
            {
                "name": "B_l80_s1",
                "plddt": [0.9] * 50,
                "events": ["Trajectory successful"],
                "duration": (0, 2, 12),
                "final_plddt": 0.9,
            },
            {
                "name": "B_l80_s2",
                "plddt": [0.4] * 12,
                "events": ["Initial trajectory pLDDT too low"],
            },
            {"name": "B_l80_s3", "plddt": [0.5] * 20},
            {
                "name": "B_l80_s4",
                "plddt": [0.4] * 34,
                "events": ["No accepted MPNN designs found"],
                "watchdog": (35, 0.41, 0.55),
            },
        ],
    )
    trajectories = parse_log(log)
    assert [t.name for t in trajectories] == ["B_l80_s1", "B_l80_s2", "B_l80_s3", "B_l80_s4"]

    survived, gated, running, aborted = trajectories
    assert survived.outcome == "survived" and survived.reached_mpnn
    assert survived.plddt50 == 0.9 and survived.plddt35 == 0.9
    assert survived.duration_s == 132 and survived.final_plddt == 0.9
    assert survived.iters == 50

    # A pLDDT gate is a final outcome, not "still running".
    assert gated.outcome == "logits_pLDDT" and not gated.in_flight
    assert gated.plddt_stop == "logits_pLDDT"
    assert not gated.reached_mpnn

    assert running.in_flight and running.outcome == "in_flight"
    assert running.plddt50 is None

    assert aborted.outcome == "watchdog_abort"
    assert aborted.watchdog_abort_iter == 35
    # It did reach MPNN before the abort was recorded.
    assert aborted.reached_mpnn


# --- statistics ---------------------------------------------------------


def test_median_ignores_missing_values():
    assert median([1.0, None, 3.0]) == 2.0
    assert median([None]) is None


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    low, high = bootstrap_ci(values, n_boot=2000, seed=0)
    assert low is not None and high is not None
    assert low <= 3.0 <= high
    assert bootstrap_ci(values, n_boot=2000, seed=0) == (low, high)


def test_bootstrap_ci_needs_two_values():
    assert bootstrap_ci([1.0]) == (None, None)
    assert bootstrap_ci([]) == (None, None)


def test_paired_differences_skip_missing_pairs():
    assert paired_differences([1.0, 2.0, None], [2.0, None, 5.0]) == [1.0, None, None]


# --- watchdog -----------------------------------------------------------


def test_firing_check_uses_current_and_best():
    low = [0.4] * 40
    assert firing_check(low, DEFAULT_CHECKS) == 35
    high = [0.9] * 40
    assert firing_check(high, DEFAULT_CHECKS) is None
    # Too short to judge.
    assert firing_check([0.1] * 10, DEFAULT_CHECKS) is None


def test_firing_check_best_looks_at_the_maximum_so_far():
    series = [0.9] * 37 + [0.2] * 3
    check = WatchdogCheck(at=38, kind="best", threshold=0.65)
    assert firing_check(series, [check]) is None
    assert firing_check([0.2] * 38, [check]) == 38


def test_watchdog_check_rejects_nonsense():
    with pytest.raises(ValueError):
        WatchdogCheck(at=10, kind="median", threshold=0.5)
    with pytest.raises(ValueError):
        WatchdogCheck(at=0, kind="cur", threshold=0.5)


def test_evaluate_counts_false_aborts_and_savings(tmp_path: Path):
    log = _write_log(
        tmp_path / "run.log",
        [
            # Would be aborted, but it survived: a false abort.
            {"name": "a", "plddt": [0.4] * 50, "events": ["Trajectory successful"]},
            # Would be aborted and was doomed anyway: a catch.
            {
                "name": "b",
                "plddt": [0.4] * 50,
                "events": ["Severe clashes detected"],
            },
            # Never fires.
            {"name": "c", "plddt": [0.9] * 50, "events": ["Trajectory successful"]},
            # Still running: no verdict, must not be counted either way.
            {"name": "d", "plddt": [0.1] * 50},
        ],
    )
    report = evaluate(parse_log(log), DEFAULT_CHECKS)
    assert report.n_trajectories == 3
    assert report.n_doomed == 1
    assert report.n_false_abort == 1
    assert report.n_caught == 1
    assert report.iterations_saved == 50 - 35
    assert report.catch_rate == 1.0


def test_calibrate_sorts_by_false_aborts_and_warns_on_small_samples(tmp_path: Path):
    log = _write_log(
        tmp_path / "run.log",
        [
            {"name": "a", "plddt": [0.9] * 50, "events": ["Severe clashes detected"]},
            {"name": "b", "plddt": [0.9] * 50, "events": ["Trajectory successful"]},
        ],
    )
    trajectories = parse_log(log)
    grid = [
        WatchdogCheck(at=35, kind="cur", threshold=0.95),  # kills the survivor
        WatchdogCheck(at=35, kind="cur", threshold=0.10),  # kills nothing
    ]
    reports, warnings = calibrate(trajectories, grid)
    assert reports[0].n_false_abort == 0
    assert any("doomed trajectories" in warning for warning in warnings)


# --- yield --------------------------------------------------------------


def test_count_accepted_ignores_subdirectories(tmp_path: Path):
    accepted = tmp_path / "Accepted"
    (accepted / "Ranked").mkdir(parents=True)
    (accepted / "d1.pdb").write_text("ATOM")
    (accepted / "d2.pdb").write_text("ATOM")
    (accepted / "Ranked" / "d1.pdb").write_text("ATOM")
    assert count_accepted(tmp_path) == 2
    assert count_accepted(tmp_path / "nothing") == 0


def test_per_iteration_cost_excludes_the_first_at_each_length(tmp_path: Path):
    trajectories = parse_log(
        _write_log(
            tmp_path / "run.log",
            [
                {"name": "B_l80_s1", "plddt": [0.9] * 10},
                {"name": "B_l80_s2", "plddt": [0.9] * 10},
                {"name": "B_l90_s1", "plddt": [0.9] * 10},
            ],
        )
    )
    timing = tmp_path / "Trajectory"
    timing.mkdir()
    for name, stage in (("B_l80_s1", 1000.0), ("B_l80_s2", 100.0), ("B_l90_s1", 500.0)):
        (timing / f"{name}.timing.json").write_text(
            json.dumps({"design_name": name, "1_logits_prescreen": stage})
        )
    steady, first = per_iteration_cost(tmp_path, trajectories)
    # 10 iterations each: 100/10 steady, 1000/10 and 500/10 paid the recompile.
    assert steady == [10.0]
    assert sorted(first) == [50.0, 100.0]


def test_summarize_arm_reports_designs_per_gpu_hour(tmp_path: Path):
    trajectories = parse_log(
        _write_log(
            tmp_path / "run.log",
            [
                {"name": "a", "plddt": [0.9] * 50, "events": ["Trajectory successful"]},
                {"name": "b", "plddt": [0.3] * 10, "events": ["Severe clashes detected"]},
            ],
        )
    )
    run = ArmRun(arm="off", seed=1, trajectories=trajectories, wall_s=3600.0, accepted=2)
    summary = summarize_arm([run])
    assert summary["accepted_designs"] == 2
    assert summary["designs_per_gpu_hour"] == 2.0
    assert summary["acceptance_rate"] == 1.0
    assert summary["outcomes"]["survived"] == 1
    assert summary["n_in_flight"] == 0
    assert summary["watchdog_replay"]["n_false_abort"] == 0


def test_pair_arms_pairs_the_same_work_and_agrees_on_mpnn(tmp_path: Path):
    def build(arm: str, iters: int, survived: bool) -> list[ArmRun]:
        events = ["Trajectory successful"] if survived else ["Severe clashes detected"]
        trajectories = parse_log(
            _write_log(
                tmp_path / f"{arm}.log",
                [
                    {"name": "a", "plddt": [0.9] * iters, "events": events},
                    {"name": "b", "plddt": [0.9] * iters, "events": events},
                ],
            )
        )
        return [ArmRun(arm=arm, seed=1, trajectories=trajectories, wall_s=100.0, accepted=0)]

    runs = {"off": build("off", 50, True), "fast": build("fast", 40, True)}
    pairs = pair_arms(runs, ["off", "fast"])
    result = pairs["off->fast"]
    assert result["n_pairs"] == 2
    assert result["name_match_rate"] == 1.0
    assert result["mpnn_agreement"] == 1.0
    assert result["median_d_iters"] == -10.0
    assert result["win_rate_shorter"] == 1.0


# --- exactness ----------------------------------------------------------


def test_compare_file_sets_reports_identical_and_missing(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "one.pdb").write_text("same")
    (b / "one.pdb").write_text("same")
    (a / "two.pdb").write_text("left")
    (b / "two.pdb").write_text("right")
    (a / "only_a.pdb").write_text("x")
    report = compare_file_sets(a, b, "*.pdb")
    assert report["n_common"] == 2
    assert report["n_identical"] == 1
    assert report["n_differing"] == 1
    assert report["only_in_a"] == ["only_a.pdb"]
    assert report["differing_files"] == ["two.pdb"]


def test_compare_csv_can_ignore_volatile_columns(tmp_path: Path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("name,Sequence,time\nd1,ACDE,10\n")
    b.write_text("name,Sequence,time\nd1,ACDE,99\n")
    assert compare_csv(a, b, ignore_columns=("time",))["n_differing_lines"] == 0
    assert compare_csv(a, b)["n_differing_lines"] == 1
    assert compare_csv(a, tmp_path / "missing.csv")["present"] is False


def test_extract_designed_sequence_and_iteration_lines(tmp_path: Path):
    (tmp_path / "trajectory_stats.csv").write_text("name,Sequence\nd1,ACDEFG\n")
    assert extract_designed_sequence(tmp_path) == "ACDEFG"
    assert extract_designed_sequence(tmp_path / "nope") == ""

    log = tmp_path / "run.log"
    log.write_text("noise\n" + _iteration_line(1, 0.5) + "\nmore noise\n")
    lines = extract_iteration_lines(log)
    assert len(lines) == 1 and lines[0].startswith("1 models")


def test_verify_exact_distinguishes_identical_from_different(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, sequence in ((a, "ACDE"), (b, "ACDE")):
        root.mkdir()
        (root / "d1.pdb").write_text("ATOM")
        (root / "trajectory_stats.csv").write_text(f"name,Sequence\nd1,{sequence}\n")
    assert verify_exact(a, b)["identical"] is True

    (b / "trajectory_stats.csv").write_text("name,Sequence\nd1,ACDF\n")
    report = verify_exact(a, b)
    assert report["identical"] is False
    assert report["designed_sequence_identical"] is False
