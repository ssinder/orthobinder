"""Scheduling: which GPUs are free, and what runs on them.

    detect_free_gpus()   the cards that pass the strict free rule
    JobQueue             run planned jobs, one process per card

The queue only ever runs the argv that an adapter planned.  It does not
know what an engine is, and it never builds a command line of its own.
"""

from __future__ import annotations

from .gpus import (
    DEFAULT_MEMORY_LIMIT_MIB,
    DEFAULT_UTILIZATION_LIMIT,
    GpuStatus,
    NvidiaSmiNotFound,
    detect_free_gpus,
    free_gpu_indices,
    query_gpus,
)
from .queue import JobOutcome, JobQueue

__all__ = [
    "DEFAULT_MEMORY_LIMIT_MIB",
    "DEFAULT_UTILIZATION_LIMIT",
    "GpuStatus",
    "JobOutcome",
    "JobQueue",
    "NvidiaSmiNotFound",
    "detect_free_gpus",
    "free_gpu_indices",
    "query_gpus",
]
