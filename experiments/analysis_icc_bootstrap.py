"""Cluster-bootstrap CIs on ICC(D), design effect, and cluster-corrected
N* for the 9 MMLU-Pro top-10 adjacent-rank pairs. Addresses reviewer
concern about K=14 cluster-count stability.

Design: pure cluster-structure bootstrap. For each bootstrap iteration we
resample the 14 MMLU-Pro subject categories with replacement and recompute
the one-way ANOVA ICC on the paired-difference series D_i, the design
effect, and N*_cluster = N*_IID * DE. The IID inputs (p_A, p_B, rho,
N*_IID) are held fixed at their full-data estimates so the resulting CI
isolates cluster-structure uncertainty (the reviewer's specific concern).
We also report the bootstrap distribution of the unresolved-pair count
out of 9.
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
N_ACTUAL = 12_032
B = 1000
SEED = 42


def load_data():
    df = pd.read_parquet(PER_ITEM)
    df["doc_id_int"] = df["doc_id"].astype(int)
    cats = pd.read_csv(CATS)
    cats["doc_id_int"] = cats["pos_1idx"]
    df = df.merge(cats[["doc_id_int", "category", "question_id"]],
                  on="doc_id_int", how="left")
    return df


def icc_one_way(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
    """One-way ANOVA ICC. Returns (icc, DE, m_bar)."""
    df = pd.DataFrame({"y": values, "g": clusters})
    K = df["g"].nunique()
    n = len(df)
    if K < 2 or n <= K:
        return 0.0, 1.0, float(n) / max(K, 1)
    m_bar = n / K
    grand = df["y"].mean()
    group_means = df.groupby("g")["y"].mean()
    group_sizes = df.groupby("g")["y"].count()
    SSB = float(((group_means - grand) ** 2 * group_sizes).sum())
    MSB = SSB / (K - 1)
    df["dev"] = df["y"] - df["g"].map(group_means)
    SSW = float((df["dev"] ** 2).sum())
    MSW = SSW / (n - K)
    denom = MSB + (m_bar - 1) * MSW
    icc = (MSB - MSW) / denom if denom > 0 else 0.0
    DE = 1 + (m_bar - 1) * max(icc, 0.0)
    return float(icc), float(DE), float(m_bar)


def n_star_paired(p_a, p_b, rho, z_alpha_half, z_beta):
    delta = p_a - p_b
    if abs(delta) < 1e-12:
        return float("inf")
    qa, qb = 1 - p_a, 1 - p_b
    sd2 = max(p_a*qa + p_b*qb - 2*rho*math.sqrt(p_a*qa*p_b*qb), 1e-12)
    return float((z_alpha_half + z_beta)**2 * sd2 / delta**2)


def cluster_bootstrap_pair(D: np.ndarray, cat: np.ndarray, n_star_iid: float,
                           B: int, rng: np.random.Generator) -> dict:
    """Bootstrap CI on ICC/DE/N*_cluster by resampling categories with
    replacement. Returns dict with point estimate + 5/50/95th percentiles."""
    # Build category -> array-of-indices index once.
    cats_unique = np.array(sorted(pd.Series(cat).unique()))
    K = len(cats_unique)
    by_cat = {c: np.where(cat == c)[0] for c in cats_unique}

    icc_pt, DE_pt, _ = icc_one_way(D, cat)
    nstar_pt = n_star_iid * DE_pt

    icc_bs = np.zeros(B)
    DE_bs = np.zeros(B)
    nstar_bs = np.zeros(B)
    unresolved_bs = np.zeros(B, dtype=bool)
    for b in range(B):
        sampled_cats = rng.choice(cats_unique, size=K, replace=True)
        # Build the resampled D/cat arrays. Duplicate categories appear
        # multiple times with the same items each time (standard cluster
        # bootstrap; preserves cluster size structure).
        idx_chunks = [by_cat[c] for c in sampled_cats]
        D_b = np.concatenate([D[ix] for ix in idx_chunks])
        # Use a synthetic cluster label so duplicated cats are distinct
        # cluster units (otherwise ICC is computed against pooled items
        # which collapses the duplicate signal).
        cat_b = np.concatenate(
            [np.full(len(ix), j, dtype=np.int32) for j, ix in enumerate(idx_chunks)]
        )
        icc_b, DE_b, _ = icc_one_way(D_b, cat_b)
        icc_bs[b] = icc_b
        DE_bs[b] = DE_b
        nstar_bs[b] = n_star_iid * DE_b
        unresolved_bs[b] = (n_star_iid * DE_b) > N_ACTUAL

    return {
        "icc_pt": icc_pt, "DE_pt": DE_pt, "nstar_pt": nstar_pt,
        "icc_lo": float(np.percentile(icc_bs, 5)),
        "icc_hi": float(np.percentile(icc_bs, 95)),
        "DE_lo": float(np.percentile(DE_bs, 5)),
        "DE_hi": float(np.percentile(DE_bs, 95)),
        "nstar_lo": float(np.percentile(nstar_bs, 5)),
        "nstar_hi": float(np.percentile(nstar_bs, 95)),
        "frac_unresolved_bs": float(unresolved_bs.mean()),
        "_unresolved_bs": unresolved_bs,
    }


def main():
    df = load_data()
    overall = df.groupby("model")["score"].mean().sort_values(ascending=False)
    top10 = overall.head(10).index.tolist()

    z_alpha = norm.ppf(1 - ALPHA/2)
    z_beta = norm.ppf(POWER)
    rng = np.random.default_rng(SEED)

    # Per-pair bootstrap.
    rows = []
    unresolved_matrix = np.zeros((B, 9), dtype=bool)
    for i in range(9):
        m_a, m_b = top10[i], top10[i+1]
        d_a = df[df.model == m_a][["doc_id_int", "score", "category"]].rename(columns={"score": "score_a"})
        d_b = df[df.model == m_b][["doc_id_int", "score"]].rename(columns={"score": "score_b"})
        merged = d_a.merge(d_b, on="doc_id_int", how="inner").dropna(subset=["category"])
        merged["D"] = merged["score_a"] - merged["score_b"]

        pa = float(merged["score_a"].mean())
        pb = float(merged["score_b"].mean())
        rho = float(np.corrcoef(merged["score_a"], merged["score_b"])[0, 1])
        nstar_iid = n_star_paired(pa, pb, rho, z_alpha, z_beta)

        res = cluster_bootstrap_pair(
            merged["D"].values, merged["category"].values, nstar_iid, B, rng
        )
        unresolved_matrix[:, i] = res["_unresolved_bs"]
        rows.append({
            "rank_a": i+1, "rank_b": i+2,
            "delta_pp": (pa - pb) * 100,
            "rho": rho,
            "n_star_iid": nstar_iid,
            "icc_pt": res["icc_pt"], "icc_lo": res["icc_lo"], "icc_hi": res["icc_hi"],
            "DE_pt": res["DE_pt"], "DE_lo": res["DE_lo"], "DE_hi": res["DE_hi"],
            "nstar_pt": res["nstar_pt"], "nstar_lo": res["nstar_lo"], "nstar_hi": res["nstar_hi"],
            "frac_unresolved_bs": res["frac_unresolved_bs"],
        })

    pdf = pd.DataFrame(rows)
    print("\n=== Per-pair cluster-bootstrap CIs (B=%d, K=14, seed=%d) ===" % (B, SEED))
    cols = ["rank_a", "rank_b", "delta_pp", "icc_pt", "icc_lo", "icc_hi",
            "DE_pt", "DE_lo", "DE_hi", "nstar_pt", "nstar_lo", "nstar_hi",
            "frac_unresolved_bs"]
    with pd.option_context("display.float_format", "{:.4g}".format):
        print(pdf[cols].to_string(index=False))

    # Distribution of unresolved-pair count across the 9 pairs per bootstrap.
    counts = unresolved_matrix.sum(axis=1)
    unique, freq = np.unique(counts, return_counts=True)
    print("\n=== Bootstrap distribution of unresolved-pair count (out of 9) ===")
    for u, f in zip(unique, freq):
        print(f"  count={u}: {f/B*100:.1f}% ({f}/{B})")
    print(f"  median: {int(np.median(counts))}")
    print(f"  5-95th pct interval: [{int(np.percentile(counts, 5))}, {int(np.percentile(counts, 95))}]")
    print(f"  Pr(unresolved >= 5 / 9) = {(counts >= 5).mean():.3f}")
    print(f"  Pr(unresolved >= 6 / 9) = {(counts >= 6).mean():.3f}")
    print(f"  Pr(unresolved >= 7 / 9) = {(counts >= 7).mean():.3f}")

    pdf.to_csv(HERE / "real_icc_mmlupro_bootstrap.csv", index=False)
    np.savetxt(HERE / "real_icc_unresolved_count_bootstrap.csv",
               counts, fmt="%d", header="unresolved_count", comments="")
    print("\nSaved real_icc_mmlupro_bootstrap.csv")
    print("Saved real_icc_unresolved_count_bootstrap.csv")


if __name__ == "__main__":
    main()
