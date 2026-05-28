"""E7 -- Empirical Type-I and power for paired-binary test variants.

Closes the reviewer-risk gap that Table 2 in the paper was qualitative.
Simulates paired Bernoulli data on a (p, rho, n) grid, under both H_0
(p_A = p_B) and a fixed H_1 (p_B chosen so the asymptotic McNemar test
has theoretical power ~0.8 at n), and runs all five distinct binary
variants:

    1. McNemar chi2_1 (asymptotic)
    2. Exact conditional binomial    (== randomization on discordant
                                     signs in the binary case)
    3. Mid-p binomial
    4. Continuity-corrected McNemar
    5. Paired bootstrap (percentile, Definition 1)

The randomization-on-signs row of Table 2 coincides with the exact
conditional binomial row when the data are 0/1, so we report a single
empirical column for both with a note.

Outputs:
    experiments/e7_typeI.csv                 -- raw cell-level Type-I rates
    experiments/e7_power.csv                 -- raw cell-level power rates
    experiments/e7_variant_summary.json      -- aggregate per-variant
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
OUT_TYPEI = REPO / "experiments" / "e7_typeI.csv"
OUT_POWER = REPO / "experiments" / "e7_power.csv"
OUT_JSON = REPO / "experiments" / "e7_variant_summary.json"

ALPHA = 0.05
TARGET_POWER = 0.80
M_TRIALS = 1500
N_RESAMPLES = 500


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------


def gen_paired_bernoulli(
    n: int, p_a: float, p_b: float, rho_z: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Latent Gaussian copula thresholded to Bernoulli marginals."""
    z1 = rng.standard_normal(n)
    z2 = rho_z * z1 + math.sqrt(max(0.0, 1.0 - rho_z**2)) * rng.standard_normal(n)
    a = (z1 < stats.norm.ppf(p_a)).astype(np.int8)
    b = (z2 < stats.norm.ppf(p_b)).astype(np.int8)
    return a, b


def discordant_counts(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    n_ab = int(((a == 1) & (b == 0)).sum())
    n_ba = int(((a == 0) & (b == 1)).sum())
    return n_ab, n_ba


# ---------------------------------------------------------------------------
# The five binary tests
# ---------------------------------------------------------------------------


def reject_chi2(n_ab: int, n_ba: int, alpha: float = ALPHA) -> bool:
    d = n_ab + n_ba
    if d == 0:
        return False
    stat = (n_ab - n_ba) ** 2 / d
    return float(stats.chi2.sf(stat, 1)) < alpha


def reject_exact(n_ab: int, n_ba: int, alpha: float = ALPHA) -> bool:
    """Exact two-sided binomial conditional on n_ab + n_ba.

    Identical to randomization on discordant signs in the binary case.
    """
    d = n_ab + n_ba
    if d == 0:
        return False
    k = min(n_ab, n_ba)
    p = min(2.0 * float(stats.binom.cdf(k, d, 0.5)), 1.0)
    return p < alpha


def reject_midp(n_ab: int, n_ba: int, alpha: float = ALPHA) -> bool:
    """Mid-p two-sided binomial: subtract one P(K = k_obs) probability mass."""
    d = n_ab + n_ba
    if d == 0:
        return False
    k = min(n_ab, n_ba)
    p_exact = min(2.0 * float(stats.binom.cdf(k, d, 0.5)), 1.0)
    # Standard mid-p adjustment: subtract one full point-mass at the observed k
    # (one half from each tail; for the smaller tail the value is included once
    # so we subtract the full pmf to "split" it).
    p_mid = p_exact - float(stats.binom.pmf(k, d, 0.5))
    return p_mid < alpha


def reject_cc(n_ab: int, n_ba: int, alpha: float = ALPHA) -> bool:
    """Continuity-corrected McNemar (Yates). The corrected statistic
    subtracts 1 from |b - c| before squaring; clamp at 0 if needed."""
    d = n_ab + n_ba
    if d == 0:
        return False
    stat = (max(0.0, abs(n_ab - n_ba) - 1.0)) ** 2 / d
    return float(stats.chi2.sf(stat, 1)) < alpha


def reject_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float = ALPHA,
    n_resamples: int = N_RESAMPLES,
    rng: np.random.Generator | None = None,
) -> bool:
    """Paired percentile bootstrap on E[D] = 0."""
    if rng is None:
        rng = np.random.default_rng()
    diff = (a - b).astype(np.float64)
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return lo > 0.0 or hi < 0.0


VARIANTS = ["chi2", "exact", "midp", "cc", "boot"]


def run_cell(
    p_a: float,
    p_b: float,
    rho_z: float,
    n: int,
    m_trials: int = M_TRIALS,
    alpha: float = ALPHA,
    seed: int = 0,
) -> dict:
    """Empirical rejection rates for all variants on m_trials replicates."""
    rng = np.random.default_rng(seed)
    counts = {v: 0 for v in VARIANTS}
    for _ in range(m_trials):
        a, b = gen_paired_bernoulli(n, p_a, p_b, rho_z, rng)
        nab, nba = discordant_counts(a, b)
        counts["chi2"] += int(reject_chi2(nab, nba, alpha))
        counts["exact"] += int(reject_exact(nab, nba, alpha))
        counts["midp"] += int(reject_midp(nab, nba, alpha))
        counts["cc"] += int(reject_cc(nab, nba, alpha))
        counts["boot"] += int(reject_bootstrap(a, b, alpha, N_RESAMPLES, rng))
    return {v: counts[v] / m_trials for v in VARIANTS}


# ---------------------------------------------------------------------------
# Power-cell delta selection
# ---------------------------------------------------------------------------


def empirical_rho_under_h0(
    p: float, rho_z: float, n_calib: int = 8000, seed: int = 7
) -> float:
    """Estimate the realised Bernoulli within-pair correlation under H0
    by simulating a single large paired sample. The Gaussian copula's
    rho_z and the Bernoulli rho differ noticeably at extreme p; this
    estimate is what the asymptotic power formula actually needs."""
    rng = np.random.default_rng(seed)
    a, b = gen_paired_bernoulli(n_calib, p, p, rho_z, rng)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def choose_delta_for_target_power(
    p: float, rho_z: float, n: int, target_power: float = TARGET_POWER
) -> tuple[float, float]:
    """Pick delta so that the McNemar-Connor asymptotic required-N at
    (p, p - delta, rho) equals n, where rho is estimated empirically
    from the Gaussian-copula construction.

    Inverts n = K * Var(D) / delta^2 with the exact paired-Bernoulli
    Var(D) = p_A(1-p_A) + p_B(1-p_B) - 2*rho*sqrt(p_A(1-p_A)*p_B(1-p_B)),
    using a small-delta approximation that p_A ≈ p_B for the Var(D)
    plug-in (refined below if needed).
    """
    z_a = float(stats.norm.ppf(1 - ALPHA / 2.0))
    z_b = float(stats.norm.ppf(target_power))
    K = (z_a + z_b) ** 2
    rho_emp = empirical_rho_under_h0(p, rho_z)
    var_d_approx = 2.0 * p * (1 - p) * (1 - rho_emp)
    delta = math.sqrt(K * var_d_approx / n)
    return delta, rho_emp


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    cells = [
        (0.50, 0.0, 500),
        (0.50, 0.4, 500),
        (0.70, 0.4, 500),
        (0.70, 0.8, 500),
        (0.90, 0.4, 500),
    ]

    # Type-I: H_0 with p_A = p_B = p
    print("== Type-I (H_0: p_A = p_B) ==")
    typeI_rows = []
    for i, (p, rho_z, n) in enumerate(cells):
        rates = run_cell(p, p, rho_z, n, seed=42 + i)
        row = {"p": p, "rho_z": rho_z, "n": n, **rates}
        typeI_rows.append(row)
        print(
            f"  p={p:.2f} rho_z={rho_z:.1f} n={n}: "
            + "  ".join(f"{v}={rates[v]:.3f}" for v in VARIANTS)
        )
    typeI_df = pd.DataFrame(typeI_rows)
    typeI_df.to_csv(OUT_TYPEI, index=False)

    # Power: H_1 with p_B chosen for target power = 0.8
    print("\n== Power (H_1 chosen so theoretical power = 0.80) ==")
    power_rows = []
    for i, (p, rho_z, n) in enumerate(cells):
        delta, rho_emp = choose_delta_for_target_power(p, rho_z, n)
        p_b_target = p - delta
        if p_b_target < 0.02 or p_b_target > 0.98:
            print(f"  Skipping (p={p}, rho_z={rho_z}, n={n}): p_b={p_b_target:.3f} out of range")
            continue
        rates = run_cell(p, p_b_target, rho_z, n, seed=99 + i)
        row = {"p": p, "rho_z": rho_z, "rho_emp": rho_emp, "n": n, "delta": delta, **rates}
        power_rows.append(row)
        print(
            f"  p={p:.2f} rho_z={rho_z:.1f} rho_emp={rho_emp:.2f} delta={delta:+.3f}: "
            + "  ".join(f"{v}={rates[v]:.3f}" for v in VARIANTS)
        )
    power_df = pd.DataFrame(power_rows)
    power_df.to_csv(OUT_POWER, index=False)

    # Summary
    print("\n== Aggregate ==")
    summary = {"alpha_nom": ALPHA, "target_power": TARGET_POWER, "m_trials": M_TRIALS, "by_variant": {}}
    for v in VARIANTS:
        type1_dev = (typeI_df[v] - ALPHA).abs() * 100
        power_dev = (power_df[v] - TARGET_POWER).abs() * 100
        summary["by_variant"][v] = {
            "typeI_max_dev_pp": float(type1_dev.max()),
            "typeI_mean_dev_pp": float(type1_dev.mean()),
            "power_median": float(power_df[v].median()),
            "power_max_dev_pp": float(power_dev.max()),
        }
        print(
            f"  {v:6s}: |α̂−α|_max = {type1_dev.max():.2f}pp, "
            f"|α̂−α|_mean = {type1_dev.mean():.2f}pp; "
            f"power median = {power_df[v].median():.3f} (target {TARGET_POWER:.2f}), "
            f"max |power−0.8| = {power_dev.max():.1f}pp"
        )
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {OUT_TYPEI}\nWrote {OUT_POWER}\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
