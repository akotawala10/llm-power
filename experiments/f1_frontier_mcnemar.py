"""F1 — Paired McNemar required-N on the frontier panel.

Consumes data/benchmarks/mmlupro_frontier_per_item.parquet (produced by
scripts/run_real_llms.py) and computes:

  - per-pair McNemar required-N from discordance counts,
  - the (1-rho)*h shortcut at the empirical (p_A, p_B, rho),
  - the exact paired-Bernoulli formula.

Same analysis as experiments/a3_mmlupro_mcnemar.py (OLL v2 open-weights
top-10) but on the four-model frontier panel (GPT-5.5, GPT-5.4,
DeepSeek-V3.2, Llama-4-Maverick). Replicates Proposition 1's factor-
of-two pattern on closed-source frontier models.

Outputs:
    figures/fig_mcnemar_frontier.pdf
    experiments/f1_frontier_mcnemar.csv
    experiments/f1_frontier_mcnemar_summary.json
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
DATA = REPO / "data" / "benchmarks" / "mmlupro_frontier_per_item.parquet"
OUT_FIG = REPO / "figures" / "fig_mcnemar_frontier.pdf"
OUT_CSV = REPO / "experiments" / "f1_frontier_mcnemar.csv"
OUT_JSON = REPO / "experiments" / "f1_frontier_mcnemar_summary.json"


def load_paired() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    # Dedup: smoke-test passes can reuse the cache, producing repeated
    # (doc_id, model) rows in the parquet. Keep the last occurrence.
    df = df.drop_duplicates(subset=["doc_id", "model"], keep="last")
    wide = df.pivot(index="doc_id", columns="model", values="score").dropna(how="any")
    return wide.astype(int)


def adjacent_pair_records(wide: pd.DataFrame) -> pd.DataFrame:
    n_actual = len(wide)
    accs = wide.mean(axis=0).sort_values(ascending=False)
    ranked = accs.index.tolist()
    rows = []
    for i in range(len(ranked) - 1):
        a, b = ranked[i], ranked[i + 1]
        xa = wide[a].to_numpy()
        xb = wide[b].to_numpy()
        n_obs = len(xa)
        n_ab = int(((xa == 1) & (xb == 0)).sum())
        n_ba = int(((xa == 0) & (xb == 1)).sum())
        if n_ab == n_ba or (n_ab + n_ba) == 0:
            rows.append({
                "rank_a": i + 1, "rank_b": i + 2,
                "model_a": a, "model_b": b,
                "p_a": float(xa.mean()), "p_b": float(xb.mean()),
                "delta": float(xa.mean() - xb.mean()),
                "rho_emp": float("nan") if xa.std() == 0 or xb.std() == 0
                          else float(np.corrcoef(xa, xb)[0, 1]),
                "n_ab": n_ab, "n_ba": n_ba,
                "p_disc": (n_ab + n_ba) / n_obs if n_obs else 0,
                "n_mcnemar_disc": float("inf"),
                "n_star": float("inf"), "n_h_shortcut": float("inf"),
                "ratio_n_h_n_star": float("nan"),
                "deficit": float("inf"), "underpowered": 1,
                "note": "no asymmetry / fully concordant",
            })
            continue
        p_a = float(xa.mean())
        p_b = float(xb.mean())
        rho = float(np.corrcoef(xa, xb)[0, 1]) if xa.std() and xb.std() else 0.0
        try:
            n_mcn = required_n_mcnemar(n_ab, n_ba, n_obs)
        except ValueError:
            n_mcn = float("inf")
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
            "n_mcnemar_disc": n_mcn,
            "n_star": n_star,
            "n_h_shortcut": n_h,
            "ratio_n_h_n_star": (n_h / n_star) if n_star not in (0, float("inf")) else float("nan"),
            "deficit": (n_mcn / n_actual) if isinstance(n_mcn, int) else float("inf"),
            "underpowered": int((n_mcn if isinstance(n_mcn, int) else float("inf")) > n_actual),
            "note": "",
        })
    return pd.DataFrame(rows), n_actual


def make_figure(df: pd.DataFrame, n_actual: int) -> None:
    plottable = df[df["n_h_shortcut"].apply(lambda x: x not in (float("inf"),))].copy()
    if plottable.empty:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(plottable))
    w = 0.27
    ax.bar(x - w, plottable["n_h_shortcut"], w, color="#9ec1e8",
           label=r"$(1{-}\rho)\,h$ shortcut")
    ax.bar(x, plottable["n_mcnemar_disc"], w, color="#d17a7a",
           label="McNemar (discordance form)")
    ax.bar(x + w, plottable["n_star"], w, color="#7a9bd1",
           label=r"$n^\star$ (paired-Bernoulli)")
    ax.axhline(n_actual, color="black", ls="--", lw=0.7, alpha=0.6,
               label=f"actual $N={n_actual:,}$")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{r.rank_a}-{r.rank_b}" for r in plottable.itertuples()],
        rotation=0, fontsize=8,
    )
    ax.set_xlabel("adjacent rank pair (frontier panel)")
    ax.set_ylabel(r"required $N$ at $(\alpha,1{-}\beta){=}(0.05,0.8)$")
    ax.set_title("Closed-source frontier panel: paired McNemar on MMLU-Pro (3k subsample)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print(f"Loading {DATA}...")
    wide = load_paired()
    print(f"  shape: {wide.shape}  models: {list(wide.columns)}")

    df, n_actual = adjacent_pair_records(wide)
    print(f"\n{len(df)} adjacent-rank pairs (top-{len(wide.columns)}):")
    cols = ["rank_a", "rank_b", "model_a", "model_b", "p_a", "p_b", "delta",
            "rho_emp", "n_ab", "n_ba", "n_h_shortcut", "n_star", "n_mcnemar_disc",
            "ratio_n_h_n_star", "deficit", "underpowered"]
    print(df[cols].to_string(index=False, float_format="%.4f"))

    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")

    finite = df[df["ratio_n_h_n_star"].notna()]
    summary = {
        "n_actual": n_actual,
        "n_models": len(wide.columns),
        "n_pairs": len(df),
        "n_pairs_finite": len(finite),
        "median_ratio_n_h_n_star": float(finite["ratio_n_h_n_star"].median()) if len(finite) else None,
        "min_ratio_n_h_n_star": float(finite["ratio_n_h_n_star"].min()) if len(finite) else None,
        "max_ratio_n_h_n_star": float(finite["ratio_n_h_n_star"].max()) if len(finite) else None,
        "underpowered_count": int(df["underpowered"].sum()),
        "underpowered_fraction": float(df["underpowered"].mean()),
        "median_deficit_mcnemar": float(df.loc[df["deficit"] != float("inf"), "deficit"].median())
                                   if (df["deficit"] != float("inf")).any() else None,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"\n== F1 summary ==")
    print(f"  models: {summary['n_models']}  pairs: {summary['n_pairs']}  N_actual: {summary['n_actual']}")
    if summary["median_ratio_n_h_n_star"] is not None:
        print(f"  ratio n_h / n* (frontier real data):")
        print(f"    median = {summary['median_ratio_n_h_n_star']:.4f}")
        print(f"    range  = [{summary['min_ratio_n_h_n_star']:.4f}, {summary['max_ratio_n_h_n_star']:.4f}]")
    print(f"  underpowered (McNemar > N_actual): {summary['underpowered_count']}/{summary['n_pairs']}")

    make_figure(df, n_actual)
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
