"""Sensitivity of the MMLU-Pro cluster-corrected unresolved count to the
choice of cluster definition. Addresses reviewer concern that subject
categories are one of many possible clusterings.

Cluster definitions:
  CD1: subject categories (K=14) — the paper's baseline
  CD2: random clusters of same K=14 (null check; should give DE≈1)
  CD3: difficulty quartiles (K=4), per-item mean accuracy across top-10
  CD4: subject sub-clusters (K=28), each subject split in two by doc_id parity

For each definition, recompute per-pair ICC(D), design effect, cluster N*,
and the unresolved-pair count out of 9 adjacent-rank pairs.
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
SEED = 42


def load_data():
    df = pd.read_parquet(PER_ITEM)
    df["doc_id_int"] = df["doc_id"].astype(int)
    cats = pd.read_csv(CATS)
    cats["doc_id_int"] = cats["pos_1idx"]
    df = df.merge(cats[["doc_id_int", "category", "question_id"]], on="doc_id_int", how="left")
    return df


def icc_one_way(values: np.ndarray, clusters: np.ndarray) -> tuple[float, float, float]:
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


def n_star_paired(p_a, p_b, rho):
    delta = p_a - p_b
    if abs(delta) < 1e-12:
        return float("inf")
    qa, qb = 1 - p_a, 1 - p_b
    sd2 = max(p_a*qa + p_b*qb - 2*rho*math.sqrt(p_a*qa*p_b*qb), 1e-12)
    z_alpha = norm.ppf(1 - ALPHA/2)
    z_beta = norm.ppf(POWER)
    return (z_alpha + z_beta)**2 * sd2 / delta**2


def build_cluster_defs(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Build alternative cluster assignments. Returns dict mapping
    name -> Series indexed by doc_id_int.
    """
    doc_ids = sorted(df["doc_id_int"].unique())
    rng = np.random.default_rng(SEED)

    # CD1: subject categories (baseline)
    cd1 = df.drop_duplicates("doc_id_int").set_index("doc_id_int")["category"].sort_index()

    # CD2: random clusters of K=14
    perm = rng.permutation(doc_ids)
    K2 = 14
    cd2_assign = {doc: f"rand_{i % K2}" for i, doc in enumerate(perm)}
    cd2 = pd.Series(cd2_assign, name="random_14").reindex(doc_ids)

    # CD3: difficulty quartiles by per-item mean accuracy across top-10 models
    overall = df.groupby("model")["score"].mean().sort_values(ascending=False)
    top10 = overall.head(10).index.tolist()
    diff_score = df[df.model.isin(top10)].groupby("doc_id_int")["score"].mean()
    q_edges = np.percentile(diff_score, [0, 25, 50, 75, 100])
    q_edges[-1] += 1e-9  # include max
    cd3_assign = np.digitize(diff_score.values, q_edges[1:-1])
    cd3 = pd.Series(
        [f"diff_q{q+1}" for q in cd3_assign],
        index=diff_score.index,
        name="difficulty_q4",
    ).reindex(doc_ids)

    # CD4: subject sub-clusters (each subject split in 2 by doc_id parity → K=28)
    cd4_assign = {
        doc: f"{cat}_{doc % 2}"
        for doc, cat in cd1.items()
    }
    cd4 = pd.Series(cd4_assign, name="subject_subsplit_28").reindex(doc_ids)

    return {
        "CD1: subject (K=14)": cd1,
        "CD2: random (K=14)": cd2,
        "CD3: difficulty quartile (K=4)": cd3,
        "CD4: subject sub-split (K=28)": cd4,
    }


def main():
    df = load_data()
    overall = df.groupby("model")["score"].mean().sort_values(ascending=False)
    top10 = overall.head(10).index.tolist()

    cluster_defs = build_cluster_defs(df)

    # Precompute the 9 paired-difference series.
    pair_data = []
    for i in range(9):
        m_a, m_b = top10[i], top10[i+1]
        d_a = df[df.model == m_a][["doc_id_int", "score"]].rename(columns={"score": "score_a"})
        d_b = df[df.model == m_b][["doc_id_int", "score"]].rename(columns={"score": "score_b"})
        merged = d_a.merge(d_b, on="doc_id_int", how="inner")
        merged["D"] = merged["score_a"] - merged["score_b"]
        pa = float(merged["score_a"].mean())
        pb = float(merged["score_b"].mean())
        rho = float(np.corrcoef(merged["score_a"], merged["score_b"])[0, 1])
        nstar_iid = n_star_paired(pa, pb, rho)
        pair_data.append({
            "rank_a": i+1, "rank_b": i+2,
            "merged": merged, "pa": pa, "pb": pb, "rho": rho,
            "nstar_iid": nstar_iid,
        })

    print("\n=== Cluster-definition sensitivity ===\n")
    summary_rows = []
    for def_name, def_series in cluster_defs.items():
        K_eff = def_series.nunique()
        n_unresolved = 0
        icc_vals = []
        for p in pair_data:
            merged = p["merged"].copy()
            merged["clust"] = merged["doc_id_int"].map(def_series)
            merged = merged.dropna(subset=["clust"])
            icc, DE, m_bar = icc_one_way(merged["D"].values, merged["clust"].values)
            nstar_cluster = p["nstar_iid"] * DE
            icc_vals.append(icc)
            if nstar_cluster > N_ACTUAL:
                n_unresolved += 1
        summary_rows.append({
            "definition": def_name,
            "K": K_eff,
            "median_ICC": float(np.median(icc_vals)),
            "max_ICC": float(np.max(icc_vals)),
            "unresolved_count": n_unresolved,
        })
        print(f"{def_name:35s}  K={K_eff:3d}  ICC med={np.median(icc_vals):+.4f}  ICC max={np.max(icc_vals):+.4f}  unresolved={n_unresolved}/9")

    pd.DataFrame(summary_rows).to_csv(HERE / "cluster_def_sensitivity.csv", index=False)
    print("\nSaved cluster_def_sensitivity.csv")


if __name__ == "__main__":
    main()
