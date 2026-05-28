"""D -- Head-to-head: Miller 2024 unpaired Gaussian vs paired McNemar
required-N on the 40 OLL v1 pairs.

Miller's formula in the iid Bernoulli, unpaired, no-clustering special case
(omega = 0, K_A = K_B = N) is the standard pooled two-sample z-test:
    n_Miller = K * (sigma_A^2 + sigma_B^2) / delta^2
            = K * (p_A(1-p_A) + p_B(1-p_B)) / delta^2.

Paired McNemar-Connor uses the variance of the paired difference:
    N*_paired = K * Var(D) / delta^2
             = K * (p_A(1-p_A) + p_B(1-p_B) - 2 rho * sqrt(...)) / delta^2.

Their ratio
    N*_paired / n_Miller = 1 - 2 rho * sqrt(p_A q_A p_B q_B) / (p_A q_A + p_B q_B)
                       ~ 1 - rho   (when p_A ~ p_B)
quantifies the paired efficiency gain. We tabulate this for all 40 OLL v1
pairs.

Output: experiments/d_miller_vs_paired.csv,
        experiments/d_miller_vs_paired_summary.json,
        experiments/d_miller_vs_paired_table.tex (publication fragment).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
IN_CSV = REPO / "experiments" / "reanalysis_required_n.csv"
OUT_CSV = REPO / "experiments" / "d_miller_vs_paired.csv"
OUT_JSON = REPO / "experiments" / "d_miller_vs_paired_summary.json"
OUT_TEX = REPO / "experiments" / "d_miller_vs_paired_table.tex"

ALPHA, POWER = 0.05, 0.80


def n_miller(p_a: float, p_b: float, alpha=ALPHA, power=POWER) -> float:
    """Miller 2024 / unpaired pooled-z required-N (per arm) in the iid
    Bernoulli special case (omega=0, sigma^2_X = p(1-p))."""
    z_a = stats.norm.ppf(1 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    K = (z_a + z_b) ** 2
    var_pool = p_a * (1 - p_a) + p_b * (1 - p_b)
    return K * var_pool / (p_a - p_b) ** 2


def n_paired(p_a: float, p_b: float, rho: float, alpha=ALPHA, power=POWER) -> float:
    """McNemar-Connor paired-Bernoulli required-N at observed rho."""
    z_a = stats.norm.ppf(1 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    K = (z_a + z_b) ** 2
    var_d = (p_a * (1 - p_a) + p_b * (1 - p_b)
             - 2 * rho * math.sqrt(p_a * (1 - p_a) * p_b * (1 - p_b)))
    return K * var_d / (p_a - p_b) ** 2


def main() -> None:
    df_full = pd.read_csv(IN_CSV)
    # Filter to ordered pairs with p_A > p_B (the 40 the paper reports);
    # also drop any cached row with delta == 0 (same-model comparisons).
    # The cached CSV stores each ordered pair multiple times because the
    # reanalysis script ran multiple resampling passes; dedup on the
    # (task, model_a, model_b) key.
    df = df_full[df_full["delta"] > 0].copy()
    df = df.drop_duplicates(subset=["task", "model_a", "model_b"], keep="first")
    df["miller_n"] = df.apply(lambda r: n_miller(r["p_a"], r["p_b"]), axis=1)
    df["paired_n_recompute"] = df.apply(
        lambda r: n_paired(r["p_a"], r["p_b"], r["rho_paired"]), axis=1
    )
    df["efficiency_gain"] = df["miller_n"] / df["paired_n_recompute"]

    cols = ["task", "model_a", "model_b", "p_a", "p_b", "delta",
            "rho_paired", "miller_n", "paired_n_recompute", "efficiency_gain"]
    df[cols].to_csv(OUT_CSV, index=False)

    # Sanity check: paired_n_recompute should match the previously-cached required_n_paired
    diff = (df["paired_n_recompute"] - df["required_n_paired"]).abs()
    print(f"Sanity: max |paired recompute - cached| = {diff.max():.2f}")

    print(f"\n{len(df)} pairs analysed")
    print("\n== Per-pair efficiency gain (Miller_n / Paired_n) ==")
    eg = df["efficiency_gain"]
    print(f"  median: {eg.median():.2f}x")
    print(f"  IQR   : [{eg.quantile(0.25):.2f}, {eg.quantile(0.75):.2f}]")
    print(f"  range : [{eg.min():.2f}, {eg.max():.2f}]")

    print("\n== rho distribution ==")
    print(df["rho_paired"].describe())

    print("\n== By task ==")
    by_task = df.groupby("task").agg(
        median_gain=("efficiency_gain", "median"),
        median_rho=("rho_paired", "median"),
        n=("efficiency_gain", "count"),
    )
    print(by_task)

    summary = {
        "n_pairs": int(len(df)),
        "efficiency_gain": {
            "median": float(eg.median()),
            "iqr_lo": float(eg.quantile(0.25)),
            "iqr_hi": float(eg.quantile(0.75)),
            "min": float(eg.min()),
            "max": float(eg.max()),
        },
        "rho": {
            "median": float(df["rho_paired"].median()),
            "min": float(df["rho_paired"].min()),
            "max": float(df["rho_paired"].max()),
        },
        "by_task": by_task.to_dict(),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    # LaTeX table fragment: median efficiency gain by task
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Task & Pairs & Median $\hat\rho$ & Median $n_{\mathrm{Miller}}/N^\star$ \\",
        r"\midrule",
    ]
    for task, row in by_task.iterrows():
        lines.append(
            f"{task} & {int(row['n'])} & {row['median_rho']:.2f} & "
            f"{row['median_gain']:.2f}$\\times$ \\\\"
        )
    # Pooled row
    lines.append(
        f"\\midrule\nAll & {len(df)} & {df['rho_paired'].median():.2f} & "
        f"{eg.median():.2f}$\\times$ \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_CSV}\nWrote {OUT_JSON}\nWrote {OUT_TEX}")


if __name__ == "__main__":
    main()
