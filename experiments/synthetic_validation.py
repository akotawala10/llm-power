"""Synthetic-validation experiment: verify that the bootstrap power engine
recovers the correct power for known effect sizes.

For each true effect size delta in DELTAS, we:
  1. Build a "population" of paired Bernoulli outcomes with target marginals
     (p_a, p_b = p_a - delta) and a fixed within-prompt correlation.
  2. For a grid of n values, run ``bootstrap_power`` to estimate empirical
     power.
  3. Compute the parametric required-N from Cohen's h and mark it on the
     plot.
  4. Save a 2-panel figure: (a) power vs n curves with parametric prediction
     overlaid; (b) calibration plot of bootstrap-predicted required N
     against the parametric closed form.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Make package importable when this script is run from the experiments/ dir.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    bootstrap_power,
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
)
from llm_power.reanalysis import synthetic_pair_bernoulli


FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
LOCAL_FIG_DIR.mkdir(parents=True, exist_ok=True)


def run():
    p_a = 0.65
    rho = 0.30
    deltas = [0.02, 0.04, 0.08]
    base_grid = [50, 100, 200, 400, 800, 1600, 3200]
    n_pop = 30000
    n_trials = 250
    n_resamples = 400

    rows = []
    for d in deltas:
        bench = synthetic_pair_bernoulli(
            n_prompts=n_pop, p_a=p_a, p_b=max(0.0, p_a - d), rho=rho, seed=7,
        )
        a, b = bench.pair("A", "B")
        p_a_obs = float(a.mean())
        p_b_obs = float(b.mean())
        true_delta = p_a_obs - p_b_obs
        rho_obs = float(np.corrcoef(a, b)[0, 1])
        # Two parametric predictions: (1) the variance-stabilised Cohen's
        # h with (1-rho) correction (historically cited), and (2) the
        # exact paired-Bernoulli formula. They differ materially on
        # binary data; the bootstrap engine is what the paper uses to
        # arbitrate empirically.
        try:
            n_cohen = parametric_required_n_proportions(
                p_a_obs, p_b_obs, alpha=0.05, power=0.8,
                paired=True, rho=rho_obs,
            )
        except Exception:
            n_cohen = None
        try:
            n_exact = parametric_required_n_paired_binary(
                p_a_obs, p_b_obs, rho=rho_obs,
                alpha=0.05, power=0.8,
            )
        except Exception:
            n_exact = None
        centres = [c for c in (n_cohen, n_exact) if c is not None]
        dense = []
        for c in centres:
            dense.extend(int(c * f) for f in (0.7, 0.85, 1.0, 1.15, 1.3))
        n_grid = sorted(set(g for g in base_grid + dense if 40 < g < 20000))
        for n in n_grid:
            res = bootstrap_power(
                a, b, n=n, n_trials=n_trials, n_resamples=n_resamples,
                alpha=0.05, paired=True, seed=11,
            )
            rows.append({
                "true_delta": true_delta,
                "target_delta": d,
                "parametric_n_cohen": n_cohen if n_cohen is not None else np.nan,
                "parametric_n_exact": n_exact if n_exact is not None else np.nan,
                "n": n,
                "boot_power": res.power,
                "boot_se": res.se,
            })
            print(f"  delta~{true_delta:.3f}  n={n:5d}  power={res.power:.3f} ± {res.se:.3f}")
    df = pd.DataFrame(rows)
    out_csv = LOCAL_FIG_DIR.parent / "experiments" / "synthetic_validation.csv"
    df.to_csv(out_csv, index=False)

    # --- Figure: power curves -------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    # Okabe-Ito palette: distinguishable, color-blind safe.
    palette = ["#0072B2", "#D55E00", "#009E73"]
    delta_order = sorted(df["target_delta"].unique())
    for color, d in zip(palette, delta_order):
        sub = df[df["target_delta"] == d].sort_values("n")
        true_d = float(sub["true_delta"].iloc[0])
        ax.errorbar(
            sub["n"], sub["boot_power"], yerr=sub["boot_se"],
            marker="o", ms=3.8, lw=1.5, color=color, ecolor=color,
            elinewidth=0.7, capsize=0, zorder=3,
            label=f"$\\delta = {true_d:.2f}$",
        )
        n_cohen_v = (sub["parametric_n_cohen"].dropna().iloc[0]
                     if sub["parametric_n_cohen"].notna().any() else None)
        n_exact_v = (sub["parametric_n_exact"].dropna().iloc[0]
                     if sub["parametric_n_exact"].notna().any() else None)
        if n_exact_v is not None and np.isfinite(n_exact_v):
            ax.axvline(n_exact_v, color=color, ls="--", lw=1.3,
                       alpha=0.9, zorder=2)
        if n_cohen_v is not None and np.isfinite(n_cohen_v):
            ax.axvline(n_cohen_v, color=color, ls=":", lw=1.1,
                       alpha=0.45, zorder=1)

    # 80% target line, labeled in-place.
    ax.axhline(0.80, color="0.55", ls="-", lw=0.6, zorder=1)
    ax.text(0.985, 0.815, "80% target",
            transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color="0.35")

    # Two legends: one decoding line styles, one identifying the data series.
    style_handles = [
        Line2D([0], [0], color="0.25", ls="--", lw=1.3,
               label=r"exact paired-binary $n^\star$"),
        Line2D([0], [0], color="0.45", ls=":", lw=1.1,
               label=r"Cohen's-$h\times(1{-}\rho)$"),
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
    ax.set_ylabel("Empirical power")
    ax.set_ylim(0.0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.7)
    fig.tight_layout()
    out_pdf = FIG_DIR / "fig_synthetic_validation.pdf"
    fig.savefig(out_pdf, dpi=200)
    fig.savefig(LOCAL_FIG_DIR / "fig_synthetic_validation.pdf", dpi=200)
    plt.close(fig)
    print(f"[fig] {out_pdf}")
    print(f"[csv] {out_csv}")


if __name__ == "__main__":
    run()
