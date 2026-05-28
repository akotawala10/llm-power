"""Non-Bernoulli synthetic stress test for the bootstrap power engine.

Motivation: the Bernoulli synthetic in ``synthetic_validation.py`` sits in
the regime where the parametric (Miller-Eq.9 / Cohen's h) closed form is
derived to be tight. It is a sanity check, not a stress test.

This script stress-tests the bootstrap engine against a parametric
prediction in a regime where the closed form's assumptions DO NOT hold
for the Bernoulli formula:

  * per-prompt scores are graded in [0, 1] (Beta-distributed), not {0, 1};
  * scale is skewed / heavy-left-tailed for small deltas so the first-two-
    moments Gaussian approximation is not ideal at small n.

We use ``parametric_required_n_paired`` (t-based, takes mean_diff and
sd_diff of the paired difference) as the parametric prediction and
compare to the bootstrap engine. Both should converge to the same n*
as n grows; the interesting question is how close they agree at small n.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import bootstrap_power, parametric_required_n_paired


FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
LOCAL_FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
EXPER = Path(__file__).resolve().parent.parent / "experiments"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_paired_beta(n_pop: int, alpha_a: float, beta_a: float,
                      delta: float, rho: float, seed: int):
    """Draw n_pop paired graded scores (A, B) in [0, 1] with:
    * A ~ Beta(alpha_a, beta_a)
    * E[A] - E[B] = delta
    * within-pair correlation approximately rho.

    Construction: latent bivariate Gaussian with correlation rho, then
    marginally CDF-transform to uniform and then inverse-CDF to beta.
    The second marginal shares the same shape but is shifted to hit
    mean E[A] - delta (rescaled via Beta with same variance).
    """
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal(size=(n_pop, 2)) @ L.T
    u = stats.norm.cdf(z)
    a = stats.beta(alpha_a, beta_a).ppf(u[:, 0])
    # Choose beta parameters for B to hit E[B] = E[A] - delta with the
    # same variance as A (a common modelling choice for paired graded
    # scores from two similarly-noisy systems).
    mean_b = max(1e-3, alpha_a / (alpha_a + beta_a) - delta)
    # Match variance: var_a = ab / ((a+b)^2 (a+b+1)); pick a+b to match.
    var_a = (alpha_a * beta_a) / ((alpha_a + beta_a) ** 2 * (alpha_a + beta_a + 1))
    # For beta with mean m and matched variance v, (a+b)+1 = m(1-m)/v,
    # so s = a+b = m(1-m)/v - 1.
    s = max(2.1, mean_b * (1.0 - mean_b) / max(var_a, 1e-6) - 1.0)
    alpha_b = s * mean_b
    beta_b = s * (1.0 - mean_b)
    b = stats.beta(alpha_b, beta_b).ppf(u[:, 1])
    return a, b


def run():
    alpha_a = 4.0  # Beta(4,2) -> E[A] = 2/3, slightly skewed.
    beta_a = 2.0
    rho = 0.3
    deltas = [0.02, 0.04, 0.08]
    n_pop = 30000
    n_trials = 250
    n_resamples = 400

    rows = []
    print(f"Synthetic graded (Beta({alpha_a},{beta_a})) stress test, rho={rho}")
    for d in deltas:
        a, b = make_paired_beta(n_pop, alpha_a, beta_a, d, rho, seed=7)
        diff = a - b
        true_mean = float(diff.mean())
        true_sd = float(diff.std(ddof=1))
        # Parametric prediction: paired t-formula using the population
        # (mean_diff, sd_diff). This is the closed-form the bootstrap
        # engine is supposed to agree with asymptotically.
        n_par = parametric_required_n_paired(
            mean_diff=true_mean, sd_diff=true_sd, alpha=0.05, power=0.8,
        )
        # Grid including a dense zone +/- 30% around n_par.
        base_grid = [50, 100, 200, 400, 800, 1600, 3200]
        dense = [int(n_par * f) for f in (0.7, 0.85, 1.0, 1.15, 1.3)]
        n_grid = sorted(set(g for g in base_grid + dense if 40 < g < 20000))
        for n in n_grid:
            res = bootstrap_power(
                a, b, n=n, n_trials=n_trials, n_resamples=n_resamples,
                alpha=0.05, paired=True, seed=11,
            )
            rows.append({
                "target_delta": d,
                "true_mean_diff": true_mean,
                "true_sd_diff": true_sd,
                "parametric_n": n_par,
                "n": n,
                "boot_power": res.power,
                "boot_se": res.se,
            })
            print(f"  delta={d:.2f}  n={n:5d}  par_n={n_par:5d}  "
                  f"power={res.power:.3f} +/- {res.se:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(EXPER / "synthetic_graded.csv", index=False)

    # Figure
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    palette = ["#0072B2", "#D55E00", "#009E73"]
    delta_order = sorted(df["target_delta"].unique())
    for color, d in zip(palette, delta_order):
        sub = df[df["target_delta"] == d].sort_values("n")
        mean_diff = float(sub["true_mean_diff"].iloc[0])
        ax.errorbar(
            sub["n"], sub["boot_power"], yerr=sub["boot_se"],
            marker="o", ms=3.8, lw=1.5, color=color, ecolor=color,
            elinewidth=0.7, capsize=0, zorder=3,
            label=f"$\\Delta\\bar\\mu = {mean_diff:.3f}$",
        )
        n_par = float(sub["parametric_n"].iloc[0])
        if np.isfinite(n_par):
            ax.axvline(n_par, color=color, ls="--", lw=1.3,
                       alpha=0.9, zorder=2)

    ax.axhline(0.80, color="0.55", ls="-", lw=0.6, zorder=1)
    ax.text(0.985, 0.815, "80% target",
            transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color="0.35")

    style_handles = [
        Line2D([0], [0], color="0.25", ls="--", lw=1.3,
               label=r"paired $t$-formula $n^\star$"),
    ]
    style_leg = ax.legend(
        handles=style_handles, loc="upper left",
        fontsize=8, frameon=False, handlelength=2.4, borderaxespad=0.4,
    )
    ax.add_artist(style_leg)
    ax.legend(loc="lower right", frameon=False, fontsize=9,
              handlelength=1.4, borderaxespad=0.4)

    ax.set_xscale("log")
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Bootstrap power")
    ax.set_ylim(0.0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.7)
    fig.tight_layout()
    out = FIG_DIR / "fig_synthetic_graded.pdf"
    fig.savefig(out, dpi=200)
    fig.savefig(LOCAL_FIG_DIR / "fig_synthetic_graded.pdf", dpi=200)
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    run()
