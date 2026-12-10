"""BindCraft run logs, parsed into per-trajectory records.

A design run is not one measurement, it is dozens of trajectories, and most of
them die for a reason. This module turns a log into records that say, for each
trajectory: how far it got, why it stopped, whether it was still running when
the log was harvested, and what a watchdog rule would have done to it.

The distinction that matters most is `reached_mpnn`: whether a trajectory lived
long enough to produce designs at all. Why it died - a clash, low confidence,
a watchdog abort - only changes the label; the yield is zero either way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

#: One design-iteration line of a BindCraft log.
ITER_RE = re.compile(
    r"^(\d+) models \[(\d+)\] recycles (\d+) hard (\d+) soft ([\d.]+) temp ([\d.]+) "
    r"loss ([\d.-]+) helix ([\d.-]+) pae ([\d.-]+) i_pae ([\d.-]+) con ([\d.-]+) "
    r"i_con ([\d.-]+) plddt ([\d.-]+) ptm ([\d.-]+) i_ptm ([\d.-]+) rg ([\d.-]+)"
)
TRAJECTORY_RE = re.compile(r"^Starting trajectory: (\S+)")
TAKEN_RE = re.compile(r"Starting trajectory took: (\d+) hours, (\d+) minutes, (\d+) seconds")
FINAL_PLDDT_RE = re.compile(r"Trajectory successful, final pLDDT: ([\d.]+)")
WATCHDOG_ABORT_RE = re.compile(
    r"\[watchdog\] \S+: aborted at iteration (\d+), ([^(]+)\(([\d.]+) vs ([\d.]+)\)"
)

#: Log line -> outcome key. Order does not matter; events are recorded in order.
STOP_EVENTS: dict[str, str] = {
    "Initial trajectory pLDDT too low": "logits_pLDDT",
    "Softmax trajectory pLDDT too low": "softmax_pLDDT",
    "One-hot trajectory pLDDT too low": "onehot_pLDDT",
    "Severe clashes detected": "clash",
    "Trajectory starting confidence low": "lowconf",
    "Too few contacts at the interface": "contacts",
    "No interface residues found": "no_interface",
    "Trajectory successful": "survived",
    "No accepted MPNN designs found": "no_accepted_mpnn",
    "crashed during hallucination": "crashed",
}

#: Events that decide a trajectory's fate. The pLDDT gates are final too: a
#: trajectory that fails one has stopped, it is not "still running". Leaving
#: them out would misreport finished trajectories as in flight.
FINAL_EVENTS: tuple[str, ...] = (
    "clash",
    "lowconf",
    "contacts",
    "no_interface",
    "survived",
    "no_accepted_mpnn",
    "crashed",
    "logits_pLDDT",
    "softmax_pLDDT",
    "onehot_pLDDT",
)


@dataclass
class Trajectory:
    """One design trajectory, as far as the log describes it."""

    name: str
    iters: int = 0
    plddt: list[float] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    duration_s: float | None = None
    final_plddt: float | None = None
    outcome: str = "in_flight"
    in_flight: bool = True
    reached_mpnn: bool = False
    plddt_stop: str | None = None
    plddt35: float | None = None
    plddt50: float | None = None
    watchdog_abort_iter: int | None = None
    watchdog_abort_reason: str | None = None


def parse_log(path: str | Path) -> list[Trajectory]:
    """Split a run log into per-trajectory records, in log order."""
    trajectories: list[Trajectory] = []
    current: Trajectory | None = None
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = TRAJECTORY_RE.match(line)
            if match:
                current = Trajectory(name=match.group(1))
                trajectories.append(current)
                continue
            if current is None:
                continue
            iteration = ITER_RE.match(line)
            if iteration:
                current.iters = max(current.iters, int(iteration.group(1)))
                current.plddt.append(float(iteration.group(13)))
                continue
            for text, key in STOP_EVENTS.items():
                if text in line:
                    current.events.append(key)
            abort = WATCHDOG_ABORT_RE.search(line)
            if abort:
                current.watchdog_abort_iter = int(abort.group(1))
                current.watchdog_abort_reason = abort.group(2).strip()
            taken = TAKEN_RE.search(line)
            if taken:
                current.duration_s = (
                    int(taken.group(1)) * 3600
                    + int(taken.group(2)) * 60
                    + int(taken.group(3))
                )
            final = FINAL_PLDDT_RE.search(line)
            if final:
                current.final_plddt = float(final.group(1))

    for trajectory in trajectories:
        finals = [event for event in trajectory.events if event in FINAL_EVENTS]
        trajectory.in_flight = not finals
        trajectory.outcome = finals[-1] if finals else "in_flight"
        if trajectory.watchdog_abort_iter is not None:
            # A watchdog abort is its own category: the trajectory did not
            # fail on its own.
            trajectory.outcome = "watchdog_abort"
        trajectory.reached_mpnn = (
            "survived" in trajectory.events or "no_accepted_mpnn" in trajectory.events
        )
        stops = [event for event in trajectory.events if event.endswith("_pLDDT")]
        trajectory.plddt_stop = stops[-1] if stops else None
        trajectory.plddt35 = (
            trajectory.plddt[34] if len(trajectory.plddt) >= 35 else None
        )
        trajectory.plddt50 = (
            trajectory.plddt[49] if len(trajectory.plddt) >= 50 else None
        )
    return trajectories
