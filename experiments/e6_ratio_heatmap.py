"""E6 — Heatmap of n_h / n* across (delta, rho) at fixed p.

Proposition 1 establishes n_h/n* -> 1/2 as delta -> 0. The numerical
ranges in the proposition are computed but not visualised. This script
plots the ratio as a heatmap so reviewers can see how the gap behaves
outside the small-effect limit.

Outputs:
    figures/fig_ratio_heatmap.pdf
    experiments/e6_ratio_heatmap.csv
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
)

REPO = Path(__file__).resolve().parent.parent
OUT_FIG = REPO / "figures" / "fig_ratio_heatmap.pdf"
OUT_CSV = REPO / "experiments" / "e6_ratio_heatmap.csv"


def panel(p_a: float, delta_grid: np.ndarray, rho_grid: np.ndarray) -> np.ndarray:
    grid = np.full((len(rho_grid), len(delta_grid)), np.nan)
    for i, rho in enumerate(rho_grid):
        for j, d in enumerate(delta_grid):
            p_b = p_a - d
            if p_b <= 0 or p_b >= 1:
                continue
            try:
                nh = parametric_required_n_proportions(
                    p_a, p_b, paired=True, rho=rho
                )
                ne = parametric_required_n_paired_binary(p_a, p_b, rho=rho)
            except ValueError:
                continue
            grid[i, j] = nh / ne
    return grid


def main() -> None:
    delta_grid = np.linspace(0.005, 0.20, 40)
    rho_grid = np.linspace(0.0, 0.9, 30)
    fixed_ps = [0.50, 0.65, 0.80]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), sharey=True)
    rows = []
    for ax, p_a in zip(axes, fixed_ps):
        g = panel(p_a, delta_grid, rho_grid)
        for i, rho in enumerate(rho_grid):
            for j, d in enumerate(delta_grid):
                if not np.isnan(g[i, j]):
                    rows.append({"p_a": p_a, "rho": rho, "delta": d, "ratio": g[i, j]})
        im = ax.imshow(
            g,
            origin="lower",
            aspect="auto",
            extent=[delta_grid.min(), delta_grid.max(), rho_grid.min(), rho_grid.max()],
            cmap="RdBu_r",
            vmin=0.30,
            vmax=0.70,
        )
        cs = ax.contour(
            delta_grid,
            rho_grid,
            g,
            levels=[0.50],
            colors="black",
            linewidths=0.8,
        )
        ax.clabel(cs, inline=True, fmt="0.50", fontsize=8)
        ax.set_xlabel(r"$\delta = p_A - p_B$")
        ax.set_title(rf"$p_A = {p_a:.2f}$")
        ax.grid(True, alpha=0.2, linewidth=0.4)
    axes[0].set_ylabel(r"within-pair $\rho$")
    cbar = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cbar.set_label(r"$n_h / n^\star$")
    fig.suptitle(
        r"Small-effect ratio $n_h/n^\star$ across $(\delta, \rho)$ (Lemma~1)",
        y=1.02,
    )
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    sub = df[(df["delta"] <= 0.05)]
    print(f"== E6 heatmap output ==")
    print(f"figure: {OUT_FIG}")
    print(f"csv:    {OUT_CSV}  ({len(df)} cells)")
    print()
    print(f"small-effect regime (delta <= 5pp):")
    print(f"  ratio min/median/max: {sub.ratio.min():.4f} / {sub.ratio.median():.4f} / {sub.ratio.max():.4f}")
    print()
    print(f"full grid:")
    print(f"  ratio min/median/max: {df.ratio.min():.4f} / {df.ratio.median():.4f} / {df.ratio.max():.4f}")

    # --- Per-cell Lemma 1 leading-order check (corrected closed form) ---
    # C(p, rho) = (1/2) * | (1+rho)(1-2p)^2 / [16(1-rho) u^2] - 1/(6 u) |
    # with u = p(1-p). The lemma states |dev| <= C(p_m, rho) * delta^2 + O(delta^4)
    # where p_m = (p_A + p_B) / 2 is the midpoint.
    #
    # The package's parametric_required_n_* functions return *integer*
    # ceiling sample sizes, which introduces rounding noise that swamps
    # the small O(delta^2) deviation we are trying to measure. Recompute
    # n_h / N* in exact float arithmetic below for the bound check.
    import math as _math
    K = (1.95996 + 0.84162) ** 2
    rows_exact = []
    for _, row in df.iterrows():
        pA = row["p_a"]
        d  = row["delta"]
        pB = pA - d
        rho_v = row["rho"]
        if pB <= 0 or pB >= 1:
            continue
        qA, qB = 1 - pA, 1 - pB
        try:
            h = 2 * (_math.asin(_math.sqrt(pA)) - _math.asin(_math.sqrt(pB)))
        except ValueError:
            continue
        sigD2 = pA * qA + pB * qB - 2 * rho_v * _math.sqrt(pA * qA * pB * qB)
        nh_exact = (1 - rho_v) * K / h**2
        Nstar_exact = K * sigD2 / d**2
        rows_exact.append({
            "p_a": pA, "rho": rho_v, "delta": d,
            "ratio_exact": nh_exact / Nstar_exact,
        })
    df_exact = pd.DataFrame(rows_exact)
    p_m = df_exact["p_a"] - df_exact["delta"] / 2.0
    u_m = p_m * (1.0 - p_m)
    rho = df_exact["rho"]
    df_exact["C_corrected"] = 0.5 * np.abs(
        (1.0 + rho) * (1.0 - 2.0 * p_m) ** 2 / (16.0 * (1.0 - rho) * u_m**2)
        - 1.0 / (6.0 * u_m)
    )
    df_exact["abs_dev"] = np.abs(df_exact["ratio_exact"] - 0.5)
    df_exact["emp_coeff"] = df_exact["abs_dev"] / df_exact["delta"] ** 2
    df_exact["rel_err"] = (df_exact["emp_coeff"] - df_exact["C_corrected"]).abs() / (df_exact["C_corrected"] + 1e-9)

    # Restrict to the regime where the leading-order term dominates.
    smalld = df_exact[(df_exact["delta"] <= 0.05) & (df_exact["rho"] <= 0.7)]
    print()
    print(f"=== Leading-order coefficient check (corrected C, exact float arithmetic) ===")
    print(f"  small-delta regime (delta <= 0.05, rho <= 0.7): {len(smalld)} cells")
    print(f"  |emp_coeff - C| / C  --  median: {smalld['rel_err'].median():.4f}, "
          f"max: {smalld['rel_err'].max():.4f}")
    print(f"  emp_coeff vs C agree to better than 5%: "
          f"{int((smalld['rel_err'] <= 0.05).sum())}/{len(smalld)} cells")

    # Sanity-check anchors
    print()
    print(f"=== Sanity-check anchors ===")
    for pv, rv in [(0.5, 0.0), (0.5, 0.7), (0.65, 0.0), (0.8, 0.5)]:
        uv = pv * (1.0 - pv)
        C_val = 0.5 * abs(
            (1 + rv) * (1 - 2 * pv) ** 2 / (16 * (1 - rv) * uv**2)
            - 1.0 / (6 * uv)
        )
        print(f"  C({pv}, {rv}) = {C_val:.4f}")


if __name__ == "__main__":
    main()
