"""Yield-oriented comparison of design arms.

The question a design campaign asks is not "which setting is faster" but
"which setting produces more submittable designs for the GPU time I have". A
faster setting that kills trajectories earlier looks good on a stopwatch and
produces less. So the primary metric here is **designs per GPU hour**, and
wall-clock is only ever reported as a paired difference.

Three further ideas make the comparison honest:

* **Pairing.** With the same seeds, trajectory *k* of arm A and trajectory *k*
  of arm B are the same work. Their difference is the measurement.
* **Reaching MPNN.** Whether both arms agree that a trajectory lived long
  enough to produce designs says more than whether they agree on the label of
  its death.
* **Steady-state cost.** The first trajectory of every binder length pays an
  XLA recompilation of the AF2 graph. Including it inflates one trajectory by
  minutes and says nothing about the arm.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .logs import Trajectory, parse_log
from .stats import bootstrap_ci, median
from .watchdog import DEFAULT_CHECKS, evaluate

_LENGTH_RE = re.compile(r"_l(\d+)_")


@dataclass
class ArmRun:
    """One seed of one arm."""

    arm: str
    seed: int
    trajectories: list[Trajectory] = field(default_factory=list)
    wall_s: float = 0.0
    accepted: int = 0
    s_per_iteration: list[float] = field(default_factory=list)
    first_at_length: list[float] = field(default_factory=list)


def count_accepted(design_path: str | Path) -> int:
    """Designs in ``Accepted/``, not counting subdirectories such as Ranked."""
    accepted = Path(design_path) / "Accepted"
    if not accepted.is_dir():
        return 0
    return sum(1 for p in accepted.iterdir() if p.is_file() and p.suffix == ".pdb")


def per_iteration_cost(
    design_path: str | Path,
    trajectories: Sequence[Trajectory],
) -> tuple[list[float], list[float]]:
    """Seconds per design iteration, split into steady-state and first-at-length.

    "First at length" is decided by the order in the log, not by file name: the
    recompilation happens when a length is first used.
    """
    by_name = {t.name: t for t in trajectories}
    seen: set[str] = set()
    is_first: dict[str, bool] = {}
    for trajectory in trajectories:
        match = _LENGTH_RE.search(trajectory.name)
        length = match.group(1) if match else trajectory.name
        is_first[trajectory.name] = length not in seen
        seen.add(length)

    steady: list[float] = []
    first: list[float] = []
    timing_dir = Path(design_path) / "Trajectory"
    if not timing_dir.is_dir():
        return steady, first
    for path in sorted(timing_dir.rglob("*.timing.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        stage = payload.get("1_logits_prescreen")
        name = payload.get("design_name")
        iters = by_name.get(name).iters if name in by_name else None
        if not stage or not iters:
            continue
        cost = float(stage) / iters
        (first if is_first.get(name, True) else steady).append(cost)
    return steady, first


def runs_from_manifest(
    manifest: Mapping[str, object],
    base_dir: str | Path = ".",
) -> dict[str, list[ArmRun]]:
    """Build arm runs from a manifest.

    The manifest names, per arm, one entry per seed with the log, the design
    directory and the wall time::

        {"arms": {"off": [{"seed": 1, "log": "off/s1/run.log",
                           "design_path": "off/s1", "wall_s": 3600.0}]}}

    Nothing is executed; the paths are read.
    """
    base = Path(base_dir)
    arms = manifest.get("arms") or {}
    if not isinstance(arms, Mapping):
        raise ValueError("manifest: 'arms' must map an arm name to a list of runs")
    out: dict[str, list[ArmRun]] = {}
    for arm, entries in arms.items():
        runs: list[ArmRun] = []
        for entry in entries or []:
            log = base / str(entry["log"])
            design_path = base / str(entry.get("design_path", entry["log"]))
            trajectories = parse_log(log) if log.is_file() else []
            steady, first = per_iteration_cost(design_path, trajectories)
            runs.append(
                ArmRun(
                    arm=str(arm),
                    seed=int(entry.get("seed", 0)),
                    trajectories=trajectories,
                    wall_s=float(entry.get("wall_s", 0.0)),
                    accepted=int(entry.get("accepted", count_accepted(design_path))),
                    s_per_iteration=steady,
                    first_at_length=first,
                )
            )
        out[str(arm)] = runs
    return out


def summarize_arm(runs: Sequence[ArmRun]) -> dict[str, object]:
    """Aggregate every seed of one arm."""
    trajectories = [t for run in runs for t in run.trajectories]
    wall = sum(run.wall_s for run in runs)
    accepted = sum(run.accepted for run in runs)
    steady = [c for run in runs for c in run.s_per_iteration]
    first = [c for run in runs for c in run.first_at_length]
    watchdog = evaluate(trajectories, DEFAULT_CHECKS)
    return {
        "n_seeds": len(runs),
        "n_trajectories": len(trajectories),
        "accepted_designs": accepted,
        "wall_s_total": round(wall, 1),
        # The metric that decides a campaign.
        "designs_per_gpu_hour": round(accepted / (wall / 3600.0), 3) if wall > 0 else None,
        "acceptance_rate": (
            round(accepted / len(trajectories), 4) if trajectories else None
        ),
        "median_design_iters": median([t.iters for t in trajectories]),
        "median_traj_s": median([t.duration_s for t in trajectories]),
        "s_per_iteration_median": median(steady),
        "s_per_iteration_first_at_length_median": median(first),
        "n_clean_iters": len(steady),
        "outcomes": dict(Counter(t.outcome for t in trajectories).most_common()),
        "plddt_stop_counts": dict(
            Counter(t.plddt_stop for t in trajectories if t.plddt_stop).most_common()
        ),
        "median_plddt35": median([t.plddt35 for t in trajectories]),
        "median_plddt50": median([t.plddt50 for t in trajectories]),
        "n_in_flight": sum(1 for t in trajectories if t.in_flight),
        "watchdog_replay": watchdog.as_dict(),
    }


def pair_arms(
    runs_by_arm: Mapping[str, Sequence[ArmRun]],
    arm_names: Sequence[str],
) -> dict[str, dict[str, object]]:
    """Pair trajectory k of arm A with trajectory k of arm B, per seed."""
    out: dict[str, dict[str, object]] = {}
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a, b = arm_names[i], arm_names[j]
            pairs: list[dict[str, object]] = []
            seeds = sorted({run.seed for run in runs_by_arm.get(a, ())})
            for seed in seeds:
                run_a = next((r for r in runs_by_arm.get(a, ()) if r.seed == seed), None)
                run_b = next((r for r in runs_by_arm.get(b, ()) if r.seed == seed), None)
                if run_a is None or run_b is None:
                    continue
                for k in range(min(len(run_a.trajectories), len(run_b.trajectories))):
                    ta, tb = run_a.trajectories[k], run_b.trajectories[k]
                    pairs.append(
                        {
                            "seed": seed,
                            "index": k,
                            "name_match": ta.name == tb.name,
                            "d_iters": tb.iters - ta.iters,
                            "d_plddt50": (
                                None
                                if ta.plddt50 is None or tb.plddt50 is None
                                else round(tb.plddt50 - ta.plddt50, 4)
                            ),
                            "d_dur_s": (
                                None
                                if ta.duration_s is None or tb.duration_s is None
                                else tb.duration_s - ta.duration_s
                            ),
                            "same_outcome": ta.outcome == tb.outcome,
                            "same_reached_mpnn": ta.reached_mpnn == tb.reached_mpnn,
                        }
                    )
            d_iters = [p["d_iters"] for p in pairs]
            d_plddt = [p["d_plddt50"] for p in pairs]
            d_dur = [p["d_dur_s"] for p in pairs]
            out[f"{a}->{b}"] = {
                "n_pairs": len(pairs),
                "name_match_rate": (
                    round(sum(1 for p in pairs if p["name_match"]) / len(pairs), 4)
                    if pairs
                    else None
                ),
                "outcome_agreement": (
                    round(sum(1 for p in pairs if p["same_outcome"]) / len(pairs), 4)
                    if pairs
                    else None
                ),
                # The agreement that actually predicts yield.
                "mpnn_agreement": (
                    round(sum(1 for p in pairs if p["same_reached_mpnn"]) / len(pairs), 4)
                    if pairs
                    else None
                ),
                "median_d_iters": median(d_iters),
                "d_iters_ci95": bootstrap_ci(d_iters),
                "median_d_plddt50": median(d_plddt),
                "d_plddt50_ci95": bootstrap_ci(d_plddt),
                "median_d_dur_s": median(d_dur),
                "d_dur_ci95": bootstrap_ci(d_dur),
                "win_rate_shorter": (
                    round(sum(1 for d in d_iters if d < 0) / len(d_iters), 3)
                    if d_iters
                    else None
                ),
            }
    return out
