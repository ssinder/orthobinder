"""Early-abort rules for design trajectories, and how to calibrate them.

A stage-1 watchdog aborts a trajectory at iteration K when its confidence is
below a threshold, instead of letting it run to a gate that will reject it
anyway. The saving is real; so is the risk, and the risk is asymmetric:

* a **false abort** kills a trajectory that would have produced a design;
* a **missed abort** only wastes time.

So the rule to ship is the most aggressive one with *zero* false aborts on the
calibration data - and the calibration has to say out loud when it has too
little data to be trusted, because "zero false aborts" on three trajectories
means nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .logs import Trajectory

#: The rule shipped with the engine: current pLDDT at 35, best-so-far at 38.
DEFAULT_CHECKS: tuple[WatchdogCheck, ...] = ()


@dataclass(frozen=True)
class WatchdogCheck:
    """Abort at iteration ``at`` when the value is below ``threshold``."""

    at: int
    kind: str  # "cur" (that iteration) or "best" (best up to it)
    threshold: float

    def __post_init__(self) -> None:
        if self.kind not in {"cur", "best"}:
            raise ValueError(f"kind must be cur or best, got {self.kind!r}")
        if self.at < 1:
            raise ValueError("at must be a 1-based iteration number")

    def value(self, plddt: Sequence[float]) -> float | None:
        """The quantity this check looks at, or None when the run is too short."""
        if len(plddt) < self.at:
            return None
        if self.kind == "cur":
            return plddt[self.at - 1]
        return max(plddt[: self.at])


DEFAULT_CHECKS = (
    WatchdogCheck(at=35, kind="cur", threshold=0.55),
    WatchdogCheck(at=38, kind="best", threshold=0.65),
)


def firing_check(plddt: Sequence[float], checks: Iterable[WatchdogCheck]) -> int | None:
    """The iteration at which the rule would abort, or None."""
    for check in checks:
        value = check.value(plddt)
        if value is not None and value < check.threshold:
            return check.at
    return None


@dataclass(frozen=True)
class WatchdogReport:
    """What a rule would have done to a set of trajectories."""

    checks: tuple[WatchdogCheck, ...]
    n_trajectories: int
    n_doomed: int
    n_caught: int
    n_false_abort: int
    iterations_saved: int

    @property
    def catch_rate(self) -> float | None:
        """Share of doomed trajectories the rule would have aborted."""
        if not self.n_doomed:
            return None
        return round(self.n_caught / self.n_doomed, 4)

    def as_dict(self) -> dict[str, object]:
        return {
            "checks": [f"{c.at}:{c.kind}:{c.threshold}" for c in self.checks],
            "n_trajectories": self.n_trajectories,
            "n_doomed": self.n_doomed,
            "n_caught": self.n_caught,
            "n_false_abort": self.n_false_abort,
            "iterations_saved": self.iterations_saved,
            "catch_rate": self.catch_rate,
        }


def evaluate(trajectories: Sequence[Trajectory], checks: Sequence[WatchdogCheck]) -> WatchdogReport:
    """Replay a rule over trajectories whose outcome is already known."""
    doomed = caught = false_abort = saved = 0
    for trajectory in trajectories:
        if trajectory.in_flight:
            # An unfinished trajectory has no verdict; counting it either way
            # would invent data.
            continue
        survived = trajectory.outcome == "survived"
        if not survived:
            doomed += 1
        fired_at = firing_check(trajectory.plddt, checks)
        if fired_at is None:
            continue
        if survived:
            false_abort += 1
        else:
            caught += 1
            saved += max(0, trajectory.iters - fired_at)
    return WatchdogReport(
        checks=tuple(checks),
        n_trajectories=sum(1 for t in trajectories if not t.in_flight),
        n_doomed=doomed,
        n_caught=caught,
        n_false_abort=false_abort,
        iterations_saved=saved,
    )


def calibrate(
    trajectories: Sequence[Trajectory],
    grid: Iterable[WatchdogCheck],
    min_doomed: int = 10,
) -> tuple[list[WatchdogReport], list[str]]:
    """Evaluate every candidate rule; return reports and warnings.

    Reports are sorted by false aborts first, then by iterations saved. The
    warnings say when the sample is too small for "zero false aborts" to mean
    anything.
    """
    reports = [evaluate(trajectories, [check]) for check in grid]
    reports.sort(key=lambda r: (r.n_false_abort, -r.iterations_saved))
    warnings: list[str] = []
    doomed = sum(1 for t in trajectories if not t.in_flight and t.outcome != "survived")
    if doomed < min_doomed:
        warnings.append(
        f"only {doomed} doomed trajectories: a rule with zero false aborts here "
        f"has not been tested, it has merely not been caught; aim for {min_doomed}+"
        )
    return reports, warnings
