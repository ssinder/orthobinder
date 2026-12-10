"""Free-GPU detection.

The reference workspace used two different rules to decide whether a card
was free, and they disagree:

* the human-facing status script asked for less than 5% memory used and less
  than 5% utilisation;
* the launcher that actually started jobs asked for less than 2048 MiB used
  and exactly zero utilisation.

The second is the stricter one and the second is the one that matters: a card
at 4% utilisation still has a process on it, and a card with 1.5 GiB used
is running something.  This module implements the stricter rule and nothing
else, so that "free" means the same thing everywhere.

There is an explicit override, because benchmarking a design engine against
a *busy* card is a real thing to want, and because a cluster's GPU list
changes faster than its configuration files do.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MEMORY_LIMIT_MIB",
    "DEFAULT_UTILIZATION_LIMIT",
    "GpuStatus",
    "NvidiaSmiNotFound",
    "detect_free_gpus",
    "free_gpu_indices",
    "query_gpus",
]

#: A card counts as free below this much used memory.
DEFAULT_MEMORY_LIMIT_MIB = 2048

#: A card counts as free only at exactly this utilisation.
DEFAULT_UTILIZATION_LIMIT = 0


class NvidiaSmiNotFound(RuntimeError):
    """nvidia-smi is not available on this machine."""


@dataclass(frozen=True)
class GpuStatus:
    """One GPU as reported by nvidia-smi."""

    index: int
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_percent: int

    @property
    def memory_fraction(self) -> float:
        """Used memory as a fraction of the total (0.0 when the total is 0)."""
        if self.memory_total_mib <= 0:
            return 0.0
        return self.memory_used_mib / self.memory_total_mib

    def is_free(
        self,
        memory_limit_mib: int = DEFAULT_MEMORY_LIMIT_MIB,
        utilization_limit: int = DEFAULT_UTILIZATION_LIMIT,
    ) -> bool:
        """True when the card passes both halves of the free rule."""
        return (
            self.memory_used_mib < memory_limit_mib
            and self.utilization_percent <= utilization_limit
        )

    def describe(self) -> str:
        return (
            f"GPU{self.index} {self.name} "
            f"{self.memory_used_mib}/{self.memory_total_mib} MiB "
            f"({self.memory_fraction * 100:.1f}%) util {self.utilization_percent}"
        )


def query_gpus(
    nvidia_smi: str = "nvidia-smi",
    runner=subprocess.run,
    finder=shutil.which,
) -> list[GpuStatus]:
    """Ask nvidia-smi for the state of every card.

    Raises NvidiaSmiNotFound when the binary is not on PATH - a machine
    without nvidia-smi has no GPUs to schedule on, and silently returning an
    empty list would look like "all cards are busy".

    finder resolves the binary name; it is a parameter so that a caller (or
    a test) can point at a binary that is not on PATH.
    """
    if finder(nvidia_smi) is None:
        raise NvidiaSmiNotFound(
            f"{nvidia_smi} was not found on PATH: this machine has no visible "
            "NVIDIA GPUs, so no card can be detected. Pass an explicit GPU "
            "list to run without detection."
        )
    result = runner(
        [
            nvidia_smi,
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    if getattr(result, "returncode", 0) != 0:
        raise NvidiaSmiNotFound(
            f"{nvidia_smi} failed with code {getattr(result, 'returncode', '?')}: "
            f"{getattr(result, 'stderr', '')}"
        )
    return parse_gpu_status(getattr(result, "stdout", "") or "")


def parse_gpu_status(text: str) -> list[GpuStatus]:
    """Parse the CSV output of the nvidia-smi query above."""
    statuses: list[GpuStatus] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # The card name may contain commas, so the three numbers are split
        # off the right.
        try:
            head, used, total, util = stripped.rsplit(",", 3)
        except ValueError:
            continue
        index_text, _, name = head.partition(",")
        try:
            index = int(index_text.strip())
            memory_used = int(float(used.strip()))
            memory_total = int(float(total.strip()))
            utilization = int(float(util.strip()))
        except ValueError:
            continue
        statuses.append(
            GpuStatus(
                index=index,
                name=name.strip(),
                memory_used_mib=memory_used,
                memory_total_mib=memory_total,
                utilization_percent=utilization,
            )
        )
    return statuses


def free_gpu_indices(
    statuses: Sequence[GpuStatus],
    memory_limit_mib: int = DEFAULT_MEMORY_LIMIT_MIB,
    utilization_limit: int = DEFAULT_UTILIZATION_LIMIT,
) -> list[int]:
    """Indices of the cards that pass the free rule, in device order."""
    return [
        status.index
        for status in statuses
        if status.is_free(
            memory_limit_mib=memory_limit_mib, utilization_limit=utilization_limit
        )
    ]


def detect_free_gpus(
    override: Sequence[str] | None = None,
    nvidia_smi: str = "nvidia-smi",
    runner=subprocess.run,
    memory_limit_mib: int = DEFAULT_MEMORY_LIMIT_MIB,
    utilization_limit: int = DEFAULT_UTILIZATION_LIMIT,
    finder=shutil.which,
) -> list[str]:
    """The GPUs to run on, as strings.

    An override short-circuits detection entirely: the caller is saying "use
    these cards, whatever nvidia-smi says".
    """
    if override is not None:
        return [str(gpu) for gpu in override]
    statuses = query_gpus(nvidia_smi=nvidia_smi, runner=runner, finder=finder)
    return [str(index) for index in free_gpu_indices(statuses, memory_limit_mib, utilization_limit)]
