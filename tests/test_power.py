"""Unit tests for llm_power.power."""

import math

import numpy as np
import pytest

from llm_power.power import (
    bootstrap_power,
    parametric_required_n_paired,
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
    required_n,
)


def test_required_n_two_proportion_known_case():
    # h(0.62, 0.60) ~ 0.0411, z values approx 1.96 + 0.84 = 2.80
    # n = (2.80/0.0411)^2 ~ 4640. Allow some slack for rounding.
    n = parametric_required_n_proportions(0.62, 0.60)
    assert 4400 < n < 5000


def test_required_n_decreases_with_effect_size():
    n_small = parametric_required_n_proportions(0.51, 0.50)
    n_big = parametric_required_n_proportions(0.70, 0.50)
    assert n_small > n_big


def test_required_n_paired_decreases_with_correlation():
    n_unpaired = parametric_required_n_proportions(0.62, 0.60, paired=False)
    n_paired = parametric_required_n_proportions(0.62, 0.60, paired=True, rho=0.5)
    assert n_paired < n_unpaired


def test_paired_binary_rho_zero_matches_raw_unpaired():
    # At rho=0, Var(A-B) = Var(A)+Var(B), so the paired formula
    # collapses to the raw-scale two-proportion per-pair sample size.
    p1, p2 = 0.6, 0.5
    n = parametric_required_n_paired_binary(p1, p2, rho=0.0)
    # Analytic: ((1.96+0.842)^2 * (0.6*0.4 + 0.5*0.5)) / 0.01 ~= 384
    assert 370 < n < 400


def test_paired_binary_monotone_in_rho():
    # Increasing rho reduces N when marginals are fixed.
    n_lo = parametric_required_n_paired_binary(0.6, 0.5, rho=0.0)
    n_hi = parametric_required_n_paired_binary(0.6, 0.5, rho=0.6)
    assert n_hi < n_lo


def test_paired_binary_finite_at_high_rho():
    # Large but <1 rho should still produce a finite, positive N.
    n = parametric_required_n_paired_binary(0.7, 0.6, rho=0.95)
    assert n > 0 and math.isfinite(n)


def test_paired_binary_differs_from_cohens_h_approx_far_from_equal_p():
    # Cohen's-h (variance-stabilized, arcsine-scale) and the exact
    # raw-scale paired variance formula are DIFFERENT test statistics;
    # they are not expected to agree numerically, especially when
    # |p1 - p2| is large. This check just pins the fact that our API
    # exposes both and they return distinct numbers.
    n_cohen = parametric_required_n_proportions(0.9, 0.5, paired=True, rho=0.5)
    n_raw = parametric_required_n_paired_binary(0.9, 0.5, rho=0.5)
    assert n_cohen != n_raw


def test_paired_diff_required_n_known_case():
    # mean_diff=0.05, sd_diff=0.5 -> n ~ ((1.96+0.84)*0.5/0.05)^2 = 784
    n = parametric_required_n_paired(0.05, 0.5)
    assert 700 < n < 850


def test_required_n_dispatcher():
    n1 = required_n({"p1": 0.7, "p2": 0.5}, kind="two_proportion")
    n2 = parametric_required_n_proportions(0.7, 0.5)
    assert n1 == n2


# --- Bootstrap power calibration -------------------------------------------


def test_bootstrap_power_zero_effect_is_near_alpha():
    """Type-I error: with zero true effect, rejection rate should be ~alpha."""
    rng = np.random.default_rng(0)
    n_pop = 5000
    a = rng.binomial(1, 0.6, size=n_pop).astype(float)
    b = a.copy()  # true diff = 0
    res = bootstrap_power(
        a, b, n=200, n_trials=300, n_resamples=400, alpha=0.05, paired=True, seed=1
    )
    # Allow generous slack for Monte Carlo noise.
    assert res.power < 0.15


def test_bootstrap_power_recovers_expected_value():
    """With true effect ~0.1 and n=300, paired bootstrap power should be high."""
    rng = np.random.default_rng(1)
    n_pop = 5000
    # Construct paired Bernoulli with a true gap.
    base = rng.binomial(1, 0.6, size=n_pop).astype(float)
    flip_to_lower = rng.binomial(1, 0.15, size=n_pop).astype(float)
    a = base.copy()
    b = base * (1 - flip_to_lower)
    # Empirical gap is ~ 0.6 * 0.15 = 0.09.
    res = bootstrap_power(
        a, b, n=300, n_trials=300, n_resamples=400, alpha=0.05, paired=True, seed=2
    )
    assert res.power > 0.7  # should be quite high
