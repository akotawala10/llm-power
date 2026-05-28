"""Sensitivity of the resolved/unresolved verdict to misspecification of
the within-pair Bernoulli correlation rho. Addresses the reviewer concern
that the diagnostic depends on rho_hat, which is itself estimated.

For each OLL v1 pair and each MMLU-Pro adjacent pair, recompute N* at
rho_hat, rho_hat - 0.1, and rho_hat + 0.1 (clamped to the Frechet-admissible
interval); report the verdict count at each setting.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

OLL_PATH = Path("/Users/ananykotawala/Research/HTW/a1-power-failures/icml-power/experiments/reanalysis_actual_vs_required.csv")
MMLU_PATH = Path("/Users/ananykotawala/Research/HTW/a1-power-failures/icml-power/experiments/a3_mmlupro_mcnemar.csv")
MMLU_N = 12_032
ALPHA = 0.05
POWER = 0.80
RHO_DELTA = 0.10


def frechet_bounds(p_a: float, p_b: float) -> tuple[float, float]:
    qa, qb = 1 - p_a, 1 - p_b
    rho_max_num = min(p_a * qb, qa * p_b)
    rho_max_den = max(p_a * qb, qa * p_b)
    rho_max = math.sqrt(rho_max_num / rho_max_den) if rho_max_den > 0 else 1.0
    rho_min_num = min(p_a * p_b, qa * qb)
    rho_min_den = max(p_a * p_b, qa * qb)
    rho_min = -math.sqrt(rho_min_num / rho_min_den) if rho_min_den > 0 else -1.0
    return rho_min, rho_max


def n_star(p_a: float, p_b: float, rho: float) -> float:
    delta = p_a - p_b
    if abs(delta) < 1e-12:
        return float("inf")
    qa, qb = 1 - p_a, 1 - p_b
    sd2 = p_a*qa + p_b*qb - 2*rho*math.sqrt(p_a*qa*p_b*qb)
    if sd2 <= 0:
        return 0.0
    z_alpha = norm.ppf(1 - ALPHA/2)
    z_beta = norm.ppf(POWER)
    return (z_alpha + z_beta)**2 * sd2 / delta**2


def analyze(name: str, df: pd.DataFrame, n_col: str):
    """df must have columns: p_a, p_b, rho, n (using n_col for n)."""
    rows = []
    for _, r in df.iterrows():
        p_a, p_b, rho_hat, n_actual = r["p_a"], r["p_b"], r["rho"], r[n_col]
        rho_min, rho_max = frechet_bounds(p_a, p_b)
        rho_lo = max(rho_hat - RHO_DELTA, rho_min)
        rho_hi = min(rho_hat + RHO_DELTA, rho_max)
        nstar_pt = n_star(p_a, p_b, rho_hat)
        nstar_lo_rho = n_star(p_a, p_b, rho_lo)  # higher rho → smaller N*
        nstar_hi_rho = n_star(p_a, p_b, rho_hi)
        rows.append({
            "pair": r.get("pair_label", f"{r.get('model_a', '?')}/{r.get('model_b', '?')}"),
            "p_a": p_a, "p_b": p_b,
            "delta_pp": (p_a - p_b) * 100,
            "rho_hat": rho_hat,
            "rho_lo_clamped": rho_lo,
            "rho_hi_clamped": rho_hi,
            "n_actual": n_actual,
            "nstar_pt": nstar_pt,
            "nstar_at_rho_lo": nstar_lo_rho,
            "nstar_at_rho_hi": nstar_hi_rho,
            "unres_pt": int(nstar_pt > n_actual),
            "unres_lo": int(nstar_lo_rho > n_actual),
            "unres_hi": int(nstar_hi_rho > n_actual),
        })
    out = pd.DataFrame(rows)
    n_total = len(out)
    print(f"\n=== {name}: rho sensitivity (rho_hat ± {RHO_DELTA}) ===")
    print(f"  unresolved at rho_hat:       {out['unres_pt'].sum()}/{n_total}")
    print(f"  unresolved at rho_hat - 0.1: {out['unres_lo'].sum()}/{n_total}")
    print(f"  unresolved at rho_hat + 0.1: {out['unres_hi'].sum()}/{n_total}")
    flips = out[(out["unres_pt"] != out["unres_lo"]) | (out["unres_pt"] != out["unres_hi"])]
    print(f"  pairs that flip verdict: {len(flips)}/{n_total}")
    if len(flips) > 0:
        print("\n  flipping pairs:")
        for _, r in flips.iterrows():
            print(f"    {r['pair']:50s} |δ|={r['delta_pp']:5.2f}pp "
                  f"ρ̂={r['rho_hat']:.2f} "
                  f"pt={r['unres_pt']} lo={r['unres_lo']} hi={r['unres_hi']} "
                  f"N*=[{r['nstar_at_rho_hi']:.0f},{r['nstar_pt']:.0f},{r['nstar_at_rho_lo']:.0f}]")
    return out


def main():
    # OLL v1
    oll = pd.read_csv(OLL_PATH)
    oll = oll.rename(columns={"rho_paired": "rho"})
    oll["pair_label"] = oll["task"] + ": " + oll["model_a"].str.split("/").str[-1] + "/" + oll["model_b"].str.split("/").str[-1]
    oll_out = analyze("OLL v1 (40 pairs)", oll, n_col="actual_n")

    # MMLU-Pro
    mmlu = pd.read_csv(MMLU_PATH)
    mmlu = mmlu.rename(columns={"rho_emp": "rho"})
    mmlu["pair_label"] = mmlu["rank_a"].astype(str) + " vs " + mmlu["rank_b"].astype(str)
    mmlu["n_actual"] = MMLU_N
    mmlu_out = analyze("MMLU-Pro top-10 (9 pairs)", mmlu, n_col="n_actual")

    Path("./rho_sensitivity_oll.csv").write_text(oll_out.to_csv(index=False))
    Path("./rho_sensitivity_mmlu.csv").write_text(mmlu_out.to_csv(index=False))
    print("\nSaved rho_sensitivity_oll.csv and rho_sensitivity_mmlu.csv")


if __name__ == "__main__":
    main()
