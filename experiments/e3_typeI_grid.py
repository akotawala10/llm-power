"""E3 — Type-I calibration grid for the paired-bootstrap arbiter.

Simulates paired Bernoulli under H_0: p_A = p_B with within-pair
correlation rho via a Gaussian copula. For each cell of the grid
(p, rho, n) we draw M trials, run a paired percentile bootstrap test
of E[D] = 0 at nominal alpha = 0.05, and report the empirical
rejection rate.

Currently the paper claims a single-point check (alpha within +-0.01
at n>=500). This grid extends to a (p, rho, n) cube and produces a
heatmap so reviewers can see the calibration is uniform.

Outputs:
    figures/fig_typeI_grid.pdf
    experiments/e3_typeI_grid.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
OUT_FIG = REPO / "figures" / "fig_typeI_grid.pdf"
OUT_CSV = REPO / "experiments" / "e3_typeI_grid.csv"


def gaussian_copula_bernoulli_pair(
    n: int, p_a: float, p_b: float, rho_z: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    z1 = rng.standard_normal(n)
    z2 = rho_z * z1 + np.sqrt(max(0.0, 1.0 - rho_z**2)) * rng.standard_normal(n)
    a = (z1 < stats.norm.ppf(p_a)).astype(np.int8)
    b = (z2 < stats.norm.ppf(p_b)).astype(np.int8)
    return a, b


def empirical_rho(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def bootstrap_reject(
    a: np.ndarray, b: np.ndarray, n_resamples: int, alpha: float, rng: np.random.Generator
) -> int:
    diff = (a - b).astype(np.float64)
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo = np.quantile(boot, alpha / 2)
    hi = np.quantile(boot, 1 - alpha / 2)
    return int(lo > 0.0 or hi < 0.0)


def cell(
    p: float, rho_z: float, n: int, m_trials: int, n_resamples: int, alpha: float, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    rejects = 0
    rhos = []
    for _ in range(m_trials):
        a, b = gaussian_copula_bernoulli_pair(n, p, p, rho_z, rng)
        rejects += bootstrap_reject(a, b, n_resamples=n_resamples, alpha=alpha, rng=rng)
        rhos.append(empirical_rho(a, b))
    return rejects / m_trials, float(np.mean(rhos))


def main() -> None:
    p_grid = [0.30, 0.50, 0.70, 0.90]
    rho_z_grid = [0.0, 0.4, 0.8]   # Gaussian-copula rho_z; produces Bernoulli rho < this
    n_grid = [200, 500, 1000, 5000]
    m_trials = 800
    n_resamples = 800
    alpha = 0.05

    rows = []
    rng_seed = 42
    for p in p_grid:
        for rho_z in rho_z_grid:
            for n in n_grid:
                rng_seed += 1
                rate, rho_emp = cell(p, rho_z, n, m_trials, n_resamples, alpha, rng_seed)
                rows.append({
                    "p": p, "rho_z": rho_z, "rho_emp": rho_emp,
                    "n": n, "alpha_emp": rate, "alpha_nom": alpha,
                    "deviation_pp": (rate - alpha) * 100,
                    "m_trials": m_trials,
                })
                print(f"  p={p:.2f} rho_z={rho_z:.1f} n={n:5d}: alpha_emp={rate:.3f}  rho_emp={rho_emp:+.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # Heatmap: rows = (p, rho_z) pairs, columns = n; cells = alpha_emp - 0.05 in pp
    fig, axes = plt.subplots(1, len(rho_z_grid), figsize=(11.5, 3.5), sharey=True)
    for i, rho_z in enumerate(rho_z_grid):
        sub = df[df["rho_z"] == rho_z].pivot(index="p", columns="n", values="deviation_pp")
        ax = axes[i]
        im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        ax.set_xticks(range(len(n_grid)))
        ax.set_xticklabels([str(n) for n in n_grid])
        ax.set_yticks(range(len(p_grid)))
        if i == 0:
            ax.set_yticklabels([f"{p:.2f}" for p in p_grid])
            ax.set_ylabel(r"$p$")
        ax.set_xlabel(r"$n$ (paired prompts)")
        ax.set_title(rf"$\rho_z = {rho_z:.1f}$")
        for r, p in enumerate(p_grid):
            for c, n in enumerate(n_grid):
                v = sub.values[r, c]
                txt_color = "black" if abs(v) < 1.0 else "white"
                ax.text(c, r, f"{v:+.1f}", ha="center", va="center", fontsize=8, color=txt_color)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label(r"$\hat\alpha - \alpha_{\mathrm{nom}}$ (pp)")
    fig.suptitle(
        rf"Type-I calibration of paired bootstrap (nominal $\alpha=0.05$, $M={m_trials}$ trials/cell)",
        y=1.04,
    )
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {OUT_FIG}")
    print(f"Wrote {OUT_CSV}")
    print()
    print(f"Summary: max |deviation| = {df['deviation_pp'].abs().max():.2f} pp")
    print(f"         mean deviation  = {df['deviation_pp'].mean():+.2f} pp")
    print(f"         cells within +-1pp: {((df['deviation_pp'].abs() < 1.0)).sum()}/{len(df)}")


if __name__ == "__main__":
    main()
