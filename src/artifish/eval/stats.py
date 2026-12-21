"""Uncertainty for evaluation scores.

The unit of resampling is the prompt. Repeated samples of one prompt are highly
correlated, so treating them as independent observations would make intervals
far too narrow. When two models answered the same prompts, compare them through
the per-prompt differences: hard prompts are hard for both, and pairing removes
that shared variation, which is usually much larger than the effect of interest.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence

RESAMPLES = 10_000


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-prompt ``values``.

    Pass per-prompt means for one model, or per-prompt differences for a paired
    comparison of two. With fewer than about ten values the interval is too
    narrow to be trusted.
    """
    if not values:
        raise ValueError("no values to resample")
    rng = random.Random(seed)  # noqa: S311
    n = len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    return _quantile(means, tail), _quantile(means, 1 - tail)


def minimum_detectable_effect(
    differences: Sequence[float], *, alpha: float = 0.05, power: float = 0.8
) -> float | None:
    """Smallest true mean difference this prompt set would usually detect.

    Normal approximation for a two-sided paired test; ``None`` with fewer than
    two prompts, where the spread is unknown.
    """
    if len(differences) < 2:
        return None
    normal = statistics.NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return z * statistics.stdev(differences) / math.sqrt(len(differences))


def pass_hat_k(passes: int, trials: int, k: int) -> float:
    """Unbiased estimate that ``k`` independent attempts would *all* pass.

    ``C(passes, k) / C(trials, k)``: the share of k-subsets of the observed
    trials that are all passes. ``(passes / trials) ** k`` is biased upwards.
    """
    if not 1 <= k <= trials:
        raise ValueError(f"k must be between 1 and the number of trials ({trials}), got {k}")
    if not 0 <= passes <= trials:
        raise ValueError("passes must be between 0 and trials")
    return math.comb(passes, k) / math.comb(trials, k)


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
