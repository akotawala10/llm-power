"""Unit tests for llm_power.effect_sizes."""

import math

import numpy as np
import pytest

from llm_power.effect_sizes import (
    cohens_h,
    log_odds_ratio,
    paired_bootstrap_delta,
)


# -- Cohen's h ---------------------------------------------------------------


def test_cohens_h_zero_when_proportions_equal():
    assert cohens_h(0.5, 0.5) == pytest.approx(0.0, abs=1e-12)


def test_cohens_h_sign():
    assert cohens_h(0.7, 0.5) > 0
    assert cohens_h(0.3, 0.5) < 0


def test_cohens_h_known_value():
    # Cohen's h for (0.7, 0.5) is well-known: 0.4115...
    assert cohens_h(0.7, 0.5) == pytest.approx(0.41152, abs=5e-4)


def test_cohens_h_endpoints():
    # arcsin(sqrt(1)) = pi/2, arcsin(sqrt(0)) = 0
    assert cohens_h(1.0, 0.0) == pytest.approx(math.pi, abs=1e-9)
    assert cohens_h(0.0, 1.0) == pytest.approx(-math.pi, abs=1e-9)


def test_cohens_h_rejects_out_of_range():
    with pytest.raises(ValueError):
        cohens_h(1.5, 0.5)


# -- Log odds ratio ----------------------------------------------------------


def test_log_odds_ratio_zero_when_balanced():
    # Equal wins -> log OR = 0 (with Haldane correction it's exactly 0).
    assert log_odds_ratio(50, 50) == pytest.approx(0.0, abs=1e-12)


def test_log_odds_ratio_sign():
    assert log_odds_ratio(80, 20) > 0
    assert log_odds_ratio(20, 80) < 0


def test_log_odds_ratio_tie_split():
    # 50 ties split 50/50 should be equivalent to (25,25) added to base.
    lor1 = log_odds_ratio(40, 40, ties=20, tie_split=0.5)
    assert lor1 == pytest.approx(0.0, abs=1e-12)


def test_log_odds_ratio_handles_zero_cell():
    # Without Haldane this would blow up; with it we get a large but finite
    # value.
    val = log_odds_ratio(100, 0, haldane=True)
    assert math.isfinite(val) and val > 3.0


# -- Paired bootstrap delta --------------------------------------------------


def test_paired_bootstrap_delta_zero_for_identical():
    rng = np.random.default_rng(0)
    x = rng.binomial(1, 0.5, size=500).astype(float)
    res = paired_bootstrap_delta(x, x.copy(), n_resamples=1000, seed=1)
    assert res.mean_diff == 0.0
    # CI should bracket zero.
    assert res.ci_low <= 0.0 <= res.ci_high


def test_paired_bootstrap_delta_recovers_known_gap():
    rng = np.random.default_rng(42)
    n = 1000
    a = rng.binomial(1, 0.65, size=n).astype(float)
    b = rng.binomial(1, 0.55, size=n).astype(float)
    res = paired_bootstrap_delta(a, b, n_resamples=2000, seed=2)
    # True gap is 0.10; sample gap should be within ~3 SE.
    assert abs(res.mean_diff - 0.10) < 0.05
    assert res.ci_high > res.ci_low


def test_paired_bootstrap_shape_check():
    with pytest.raises(ValueError):
        paired_bootstrap_delta(np.ones(5), np.ones(6))
