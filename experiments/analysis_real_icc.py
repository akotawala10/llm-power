"""Compute real ICC of paired differences within MMLU-Pro categories,
across the 9 adjacent-rank top-10 pairs. Replaces the synthetic
latent-Gaussian cluster table with measured values.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
PER_ITEM = Path("/Users/ananykotawala/Research/HTW/a1-power-failures/icml-power/data/benchmarks/mmlupro_per_item.parquet")
CATS = HERE / "mmlupro_categories.csv"

ALPHA = 0.05
POWER = 0.80


def load_data():
    df = pd.read_parquet(PER_ITEM)
    df["doc_id_int"] = df["doc_id"].astype(int)
    cats = pd.read_csv(CATS)
    # doc_id is 1-indexed position into the MMLU-Pro test set.
    cats["doc_id_int"] = cats["pos_1idx"]
    df = df.merge(cats[["doc_id_int", "category", "question_id"]],
                  on="doc_id_int", how="left")
    return df


def icc_one_way(values: np.ndarray, clusters: np.ndarray) -> dict:
    """Compute one-way ANOVA ICC for `values` clustered by `clusters`.
    Returns ICC, design effect, m_bar, K, n.
    """
    df = pd.DataFrame({"y": values, "g": clusters})
    K = df["g"].nunique()
    n = len(df)
    m_bar = n / K
    grand = df["y"].mean()
    group_means = df.groupby("g")["y"].mean()
    group_sizes = df.groupby("g")["y"].count()
    # SSB = sum_c m_c (mean_c - grand)^2; df = K-1
    SSB = float(((group_means - grand) ** 2 * group_sizes).sum())
    MSB = SSB / (K - 1)
    # SSW = sum_c sum_i (y_i - mean_c)^2; df = n-K
    df["dev"] = df["y"] - df["g"].map(group_means)
    SSW = float((df["dev"] ** 2).sum())
    MSW = SSW / (n - K)
    # Variance components ICC.
    icc = (MSB - MSW) / (MSB + (m_bar - 1) * MSW) if (MSB + (m_bar - 1) * MSW) > 0 else 0.0
    # Design effect.
    DE = 1 + (m_bar - 1) * max(icc, 0.0)
    return {"icc": float(icc), "DE": float(DE), "m_bar": float(m_bar),
            "K": int(K), "n": int(n), "MSB": MSB, "MSW": MSW}


def n_star_paired(p_a, p_b, rho, z_alpha_half, z_beta):
    delta = p_a - p_b
    if abs(delta) < 1e-12:
        return float("inf")
    qa, qb = 1 - p_a, 1 - p_b
    sd2 = max(p_a*qa + p_b*qb - 2*rho*math.sqrt(p_a*qa*p_b*qb), 1e-12)
    return float((z_alpha_half + z_beta)**2 * sd2 / delta**2)


def main():
    df = load_data()
    n_match = df["category"].notna().sum() / len(df)
    print(f"category match rate: {n_match:.4f}")
    print(f"unique models: {df['model'].nunique()}")
    print(f"unique categories: {df['category'].nunique()}")

    # Identify the top-10 models by overall accuracy.
    overall = df.groupby("model")["score"].mean().sort_values(ascending=False)
    top10 = overall.head(10).index.tolist()
    print("\nTop-10 models:")
    for i, m in enumerate(top10, 1):
        print(f"  rank {i:2d}: {overall[m]:.4f}  {m}")

    # For each adjacent pair, compute (p_a, p_b, rho, delta), then ICC(D).
    z_alpha = norm.ppf(1 - ALPHA/2)
    z_beta = norm.ppf(POWER)

    pair_results = []
    for i in range(9):
        m_a, m_b = top10[i], top10[i+1]
        # Pivot to wide form for these two models.
        d_a = df[df.model == m_a][["doc_id_int", "score", "category"]].rename(columns={"score": "score_a"})
        d_b = df[df.model == m_b][["doc_id_int", "score"]].rename(columns={"score": "score_b"})
        merged = d_a.merge(d_b, on="doc_id_int", how="inner")
        merged = merged.dropna(subset=["category"])
        if len(merged) == 0:
            continue
        merged["D"] = merged["score_a"] - merged["score_b"]
        pa = float(merged["score_a"].mean())
        pb = float(merged["score_b"].mean())
        rho = float(np.corrcoef(merged["score_a"], merged["score_b"])[0, 1])
        delta = pa - pb
        nstar_iid = n_star_paired(pa, pb, rho, z_alpha, z_beta)
        icc_res = icc_one_way(merged["D"].values, merged["category"].values)
        nstar_cluster = nstar_iid * icc_res["DE"]
        pair_results.append({
            "rank_a": i+1, "rank_b": i+2,
            "p_a": pa, "p_b": pb, "delta": delta, "rho": rho,
            "n_obs": len(merged),
            "icc_D": icc_res["icc"],
            "DE": icc_res["DE"],
            "K": icc_res["K"], "m_bar": icc_res["m_bar"],
            "n_star_iid": nstar_iid,
            "n_star_cluster": nstar_cluster,
        })

    pdf = pd.DataFrame(pair_results)
    print("\n=== Per-pair real ICC + design effect (MMLU-Pro top-10 adjacent) ===")
    print(pdf[["rank_a","rank_b","delta","rho","icc_D","DE",
                "n_star_iid","n_star_cluster"]].to_string(index=False))

    # Aggregate ICC across all 9 pairs (median, IQR).
    print(f"\nICC summary: median={pdf.icc_D.median():.4f}  "
          f"min={pdf.icc_D.min():.4f}  max={pdf.icc_D.max():.4f}")
    print(f"DE summary:  median={pdf.DE.median():.3f}  "
          f"min={pdf.DE.min():.3f}  max={pdf.DE.max():.3f}")
    print(f"  K (categories) = {int(pdf.K.iloc[0])}, m_bar (mean cluster size) = {pdf.m_bar.iloc[0]:.0f}")

    pdf.to_csv(HERE / "real_icc_mmlupro.csv", index=False)
    print(f"\nSaved real_icc_mmlupro.csv")


if __name__ == "__main__":
    main()
