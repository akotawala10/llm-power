"""Generate the *power curve* figure on real benchmark data.

For one chosen task (GSM8K -- showcases a wide spread of pairwise gaps)
we draw bootstrap power-vs-n curves for three model pairs spanning small,
medium and large observed deltas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    bootstrap_power,
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
)
from llm_power.reanalysis import load_csv

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGS = REPO / "paper" / "figures"
LOCAL_FIGS = REPO / "figures"


def main():
    bench = load_csv(str(DATA / "harness_gsm8k_5.csv"), name="GSM8K")
    # Hand-picked model pairs that span small, medium, large deltas.
    pairs = [
        ("Mistral-7B-Instruct-v0.2", "Meta-Llama-3-8B"),  # small (~0.05)
        ("gemma-7b", "Mistral-7B-Instruct-v0.2"),          # medium (~0.13)
        ("Meta-Llama-3-8B-Instruct", "gemma-7b-it"),       # large (~0.39)
    ]
    base_grid = [50, 100, 200, 400, 800, 1600]
    n_trials = 200
    n_resamples = 300

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(pairs)))

    for color, (ma, mb) in zip(colors, pairs):
        a, b = bench.pair(ma, mb)
        if a.mean() < b.mean():
            ma, mb = mb, ma
            a, b = b, a
        p_a, p_b = float(a.mean()), float(b.mean())
        d = p_a - p_b
        rho = float(np.corrcoef(a, b)[0, 1])
        rho = 0.0 if not np.isfinite(rho) else rho
        # Both parametric predictions, so the bootstrap curve can be
        # read against each.
        try:
            n_cohen = parametric_required_n_proportions(
                p_a, p_b, alpha=0.05, power=0.8, paired=True, rho=rho,
            )
        except Exception:
            n_cohen = None
        try:
            n_exact = parametric_required_n_paired_binary(
                p_a, p_b, rho=rho, alpha=0.05, power=0.8,
            )
        except Exception:
            n_exact = None
        dense = []
        for c in (n_cohen, n_exact):
            if c is not None:
                dense.extend(int(c * f) for f in (0.8, 1.0, 1.2))
        n_grid = sorted(set(g for g in base_grid + dense if 40 < g < 4000))
        powers, ses = [], []
        for n in n_grid:
            res = bootstrap_power(
                a, b, n=n, n_trials=n_trials, n_resamples=n_resamples,
                alpha=0.05, paired=True, seed=13,
            )
            powers.append(res.power)
            ses.append(res.se)
            print(f"  {ma} vs {mb}: n={n}  power={res.power:.3f}")
        ax.errorbar(n_grid, powers, yerr=ses, marker="o", ms=4, lw=1.1,
                    color=color,
                    label=f"$\\delta={d:.2f}$ ({ma.split('-')[0]}/{mb.split('-')[0]})")
        if n_cohen is not None:
            ax.axvline(n_cohen, color=color, ls=":", lw=0.9, alpha=0.55)
        if n_exact is not None:
            ax.axvline(n_exact, color=color, ls="--", lw=1.1, alpha=0.85)
    ax.axhline(0.8, color="black", ls=":", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel("Bootstrap power")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("GSM8K pairs: bootstrap vs. exact paired-binary (dashed) and "
                 "Cohen's-$h{\\times}(1{-}\\rho)$ (dotted)", fontsize=8.5)
    fig.tight_layout()
    out = FIGS / "fig_power_curves_real.pdf"
    fig.savefig(out, dpi=200)
    fig.savefig(LOCAL_FIGS / "fig_power_curves_real.pdf", dpi=200)
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
