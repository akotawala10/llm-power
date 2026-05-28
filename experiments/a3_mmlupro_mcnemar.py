"""A3 — Tightening the empirical case on MMLU-Pro (paired McNemar, OLL v2).

Adapted from power-failures/experiments/04_mcnemar_power.py and
re-pointed at llm_power. For every adjacent-rank top-K pair on
MMLU-Pro, we compute the discordance counts (b, c), the McNemar
required-N from the discordance form, the (1-rho)*h shortcut at the
empirical (p_A, p_B, rho), and the exact paired-Bernoulli McNemar-
Connor required-N. Reports the factor-of-two pattern of
Proposition 1 on out-of-sample data.

Inputs:
    data/benchmarks/mmlupro_per_item.parquet

Outputs:
    figures/fig_mcnemar_mmlupro.pdf
    experiments/a3_mmlupro_mcnemar.csv
    experiments/a3_mmlupro_mcnemar_summary.json
"""

from __future__ import annotations

import json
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
    required_n_mcnemar,
)

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "benchmarks" / "mmlupro_per_item.parquet"
OUT_FIG = REPO / "figures" / "fig_mcnemar_mmlupro.pdf"
OUT_CSV = REPO / "experiments" / "a3_mmlupro_mcnemar.csv"
OUT_JSON = REPO / "experiments" / "a3_mmlupro_mcnemar_summary.json"

N_ACTUAL = 12_032  # MMLU-Pro items
TOP_K = 10


def load_paired() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["score"] = (df["score"] > 0.5).astype(int)
    wide = df.pivot(index="doc_id", columns="model", values="score").dropna(how="any")
    return wide.astype(int)


def adjacent_pair_records(wide: pd.DataFrame) -> pd.DataFrame:
    accs = wide.mean(axis=0).sort_values(ascending=False)
    ranked = accs.index.tolist()[:TOP_K]
    rows = []
    for i in range(len(ranked) - 1):
        a, b = ranked[i], ranked[i + 1]
        xa = wide[a].to_numpy()
        xb = wide[b].to_numpy()
        n_obs = len(xa)
        n_ab = int(((xa == 1) & (xb == 0)).sum())
        n_ba = int(((xa == 0) & (xb == 1)).sum())
        if n_ab == n_ba or (n_ab + n_ba) == 0:
            continue
        p_a = float(xa.mean())
        p_b = float(xb.mean())
        rho = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() and xb.std() else 0.0
        n_mcn = required_n_mcnemar(n_ab, n_ba, n_obs)
        try:
            n_star = parametric_required_n_paired_binary(p_a, p_b, rho)
        except ValueError:
            n_star = float("inf")
        try:
            n_h = parametric_required_n_proportions(p_a, p_b, paired=True, rho=rho)
        except ValueError:
            n_h = float("inf")
        rows.append({
            "rank_a": i + 1, "rank_b": i + 2,
            "model_a": a, "model_b": b,
            "p_a": p_a, "p_b": p_b, "delta": p_a - p_b,
            "rho_emp": rho,
            "n_ab": n_ab, "n_ba": n_ba,
            "p_disc": (n_ab + n_ba) / n_obs,
            "n_mcnemar_disc": n_mcn,            # discordance-form
            "n_star": n_star,                    # exact paired-Bernoulli
            "n_h_shortcut": n_h,                 # (1-rho)*h shortcut
            "ratio_n_h_n_star": n_h / n_star if n_star > 0 else float("nan"),
            "deficit": n_mcn / N_ACTUAL,
            "underpowered": int(n_mcn > N_ACTUAL),
        })
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df["n_h_shortcut"], w, color="#9ec1e8", label=r"$(1{-}\rho)\,h$ shortcut")
    ax.bar(x,     df["n_mcnemar_disc"], w, color="#d17a7a", label="McNemar (discordance form)")
    ax.bar(x + w, df["n_star"], w, color="#7a9bd1", label=r"$n^\star$ (paired-Bernoulli)")
    ax.axhline(N_ACTUAL, color="black", ls="--", lw=0.7, alpha=0.6, label=f"actual $N={N_ACTUAL:,}$")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.rank_a}-{r.rank_b}" for r in df.itertuples()], rotation=0, fontsize=8)
    ax.set_xlabel(rf"adjacent rank pair (top-{TOP_K} MMLU-Pro)")
    ax.set_ylabel(r"required $N$ at $(\alpha,1{-}\beta){=}(0.05,0.8)$")
    ax.set_title("MMLU-Pro paired McNemar: shortcut vs McNemar-Connor on real OLL v2 data")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print(f"Loading paired MMLU-Pro per-item correctness from {DATA}...")
    wide = load_paired()
    print(f"  shape: {wide.shape}  models: {len(wide.columns)}")

    df = adjacent_pair_records(wide)
    print(f"\n{len(df)} adjacent-rank top-{TOP_K} pairs:")
    print(df[["rank_a", "rank_b", "p_a", "p_b", "delta", "rho_emp",
              "n_h_shortcut", "n_star", "n_mcnemar_disc", "ratio_n_h_n_star",
              "deficit", "underpowered"]].to_string(index=False, float_format="%.4f"))

    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")

    summary = {
        "n_actual": N_ACTUAL,
        "n_pairs": len(df),
        "median_ratio_n_h_n_star": float(df["ratio_n_h_n_star"].median()),
        "min_ratio_n_h_n_star": float(df["ratio_n_h_n_star"].min()),
        "max_ratio_n_h_n_star": float(df["ratio_n_h_n_star"].max()),
        "median_deficit_mcnemar": float(df["deficit"].median()),
        "max_deficit_mcnemar": float(df["deficit"].max()),
        "underpowered_fraction": float(df["underpowered"].mean()),
        "underpowered_count": int(df["underpowered"].sum()),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")
    print()
    print(f"== A3 summary ==")
    print(f"  ratio n_h / n* (real data):    median={summary['median_ratio_n_h_n_star']:.3f}  "
          f"range=[{summary['min_ratio_n_h_n_star']:.3f}, {summary['max_ratio_n_h_n_star']:.3f}]")
    print(f"  underpowered (McNemar > N):   {summary['underpowered_count']}/{summary['n_pairs']}")
    print(f"  deficit (McNemar/N) median:   {summary['median_deficit_mcnemar']:.2f}x")

    make_figure(df)
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
