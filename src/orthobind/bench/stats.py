"""Statistics for paired design experiments.

Two rules, both learned the hard way:

* **Pair, do not compare marginals.** Two arms that ran the same seeds produce
  trajectories that are the same work; the difference between a pair is far
  more informative than the difference between two noisy averages.
* **Do not assume normality.** A bootstrap confidence interval over the paired
  differences costs nothing and does not pretend the sample is Gaussian.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence


def median(values: Sequence[float | None]) -> float | None:
    """Median of the values that are present, rounded to three decimals."""
    present = [v for v in values if v is not None]
    return round(statistics.median(present), 3) if present else None


def bootstrap_ci(
    values: Sequence[float | None],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float | None, float | None]:
    """Bootstrap 95% interval of the *mean* of paired differences.

    Returns (None, None) for fewer than two values: an interval over one
    observation is not an interval.
    """
    present = [v for v in values if v is not None]
    if len(present) < 2:
        return (None, None)
    rng = random.Random(seed)
    n = len(present)
    means = sorted(
        statistics.fmean(rng.choice(present) for _ in range(n)) for _ in range(n_boot)
    )
    low = means[int(0.025 * n_boot)]
    high = means[int(0.975 * n_boot) - 1]
    return (round(low, 4), round(high, 4))


def paired_differences(
    a: Sequence[float | None],
    b: Sequence[float | None],
) -> list[float | None]:
    """b - a for each pair, None where either side is missing."""
    out: list[float | None] = []
    for left, right in zip(a, b):
        out.append(None if left is None or right is None else right - left)
    return out
