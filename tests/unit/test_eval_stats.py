"""Statistics against known values and against simulation."""

from __future__ import annotations

import random
from statistics import fmean

import pytest

from artifish.eval.stats import bootstrap_ci, minimum_detectable_effect, pass_hat_k


def test_interval_matches_the_normal_approximation():
    rng = random.Random(1)
    values = [rng.gauss(0.5, 0.1) for _ in range(400)]
    low, high = bootstrap_ci(values)
    half_width = 1.96 * 0.1 / 400**0.5
    assert low == pytest.approx(fmean(values) - half_width, abs=0.0015)
    assert high == pytest.approx(fmean(values) + half_width, abs=0.0015)


def test_interval_covers_the_true_mean_about_95_percent_of_the_time():
    rng = random.Random(2)
    hits = 0
    for _ in range(300):
        low, high = bootstrap_ci([rng.random() for _ in range(40)], resamples=400)
        hits += low <= 0.5 <= high
    assert 0.90 <= hits / 300 <= 0.985


def test_interval_is_reproducible_and_exact_for_constants():
    assert bootstrap_ci([0.1, 0.9, 0.4]) == bootstrap_ci([0.1, 0.9, 0.4])
    assert bootstrap_ci([0.1] * 7) == pytest.approx((0.1, 0.1))
    assert bootstrap_ci([0.0] * 7) == (0.0, 0.0)
    with pytest.raises(ValueError, match="no values"):
        bootstrap_ci([])


def test_minimum_detectable_effect_known_value():
    # sd = 1, n = 100: (1.95996 + 0.84162) * 1 / 10
    values = [1.0, -1.0] * 50
    scale = (100 / 99) ** 0.5
    assert minimum_detectable_effect(values) == pytest.approx(0.280159 * scale, rel=1e-4)
    assert minimum_detectable_effect([0.2]) is None


def test_minimum_detectable_effect_is_detected_about_80_percent_of_the_time():
    rng = random.Random(3)
    sd, n = 0.2, 60
    effect = 2.8016 * sd / n**0.5
    detected = sum(
        bootstrap_ci([rng.gauss(effect, sd) for _ in range(n)], resamples=400)[0] > 0
        for _ in range(300)
    )
    assert 0.72 <= detected / 300 <= 0.88


@pytest.mark.parametrize(
    ("passes", "trials", "k", "expected"),
    [(5, 5, 5, 1), (4, 5, 1, 0.8), (4, 5, 2, 0.6), (4, 5, 5, 0), (3, 5, 2, 0.3), (0, 5, 1, 0)],
)
def test_pass_hat_k_known_values(passes, trials, k, expected):
    assert pass_hat_k(passes, trials, k) == pytest.approx(expected)


def test_pass_hat_k_is_unbiased_where_the_naive_power_is_not():
    rng = random.Random(4)
    p, trials, k, runs = 0.7, 5, 3, 20_000
    counts = [sum(rng.random() < p for _ in range(trials)) for _ in range(runs)]
    assert fmean(pass_hat_k(c, trials, k) for c in counts) == pytest.approx(p**k, abs=0.01)
    assert fmean((c / trials) ** k for c in counts) > p**k + 0.03


@pytest.mark.parametrize(("passes", "trials", "k"), [(1, 5, 0), (1, 5, 6), (6, 5, 1)])
def test_pass_hat_k_rejects_nonsense(passes, trials, k):
    with pytest.raises(ValueError, match="must be between"):
        pass_hat_k(passes, trials, k)
