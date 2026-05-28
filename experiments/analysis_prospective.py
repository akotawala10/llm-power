"""Prospective experiment: pick real OLL v1 pairs near/above the resolution
boundary, compute N* from the framework, bootstrap-subsample existing per-
question scores to size N* (with replacement), run McNemar at alpha=0.05
across M=1000 trials. Verify empirical power ~ 0.80.

Outputs:
  prospective_results.csv
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2, norm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "a1-power-failures" / "icml-power" / "data"

ALPHA = 0.05
POWER = 0.80
M = 1000
RNG = np.random.default_rng(0)

TASKS = {
    "ARC-Challenge": "harness_arc_challenge_25.csv",
    "HellaSwag":     "harness_hellaswag_10.csv",
    "Winogrande":    "harness_winogrande_5.csv",
    "GSM8K":         "harness_gsm8k_5.csv",
}


def mcnemar_chi2_p(b: int, c: int) -> float:
    """Asymptotic McNemar chi^2_1 p-value (two-sided, no continuity correction)."""
    n = b + c
    if n == 0:
        return 1.0
    stat = (b - c) ** 2 / n
    return float(1.0 - chi2.cdf(stat, 1))


def n_star_paired(p_a: float, p_b: float, rho: float,
                  z_alpha_half: float, z_beta: float) -> float:
    delta = p_a - p_b
    if abs(delta) < 1e-12:
        return float("inf")
    qa, qb = 1 - p_a, 1 - p_b
    sd2 = max(p_a*qa + p_b*qb - 2*rho*math.sqrt(p_a*qa*p_b*qb), 1e-12)
    return float((z_alpha_half + z_beta) ** 2 * sd2 / delta ** 2)


# Targets: a span of (task, model_a, model_b) pairs by delta and rho.
TARGETS = [
    ("HellaSwag",   "Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.2"),  # mid delta, high rho
    ("ARC-Challenge", "Meta-Llama-3-8B", "gemma-7b-it"),  # mid-large delta
    ("HellaSwag",   "Meta-Llama-3-8B", "gemma-7b-it"),  # large delta
]


def load_pair(task: str, model_a: str, model_b: str):
    df = pd.read_csv(DATA / TASKS[task])
    cols = list(df.columns)
    assert model_a in cols, f"{model_a} not in {cols}"
    assert model_b in cols, f"{model_b} not in {cols}"
    xa = df[model_a].astype(float).values
    xb = df[model_b].astype(float).values
    pa, pb = float(xa.mean()), float(xb.mean())
    if pa < pb:
        xa, xb = xb, xa
        pa, pb = pb, pa
        model_a, model_b = model_b, model_a
    rho = float(np.corrcoef(xa, xb)[0, 1]) if np.var(xa) > 0 and np.var(xb) > 0 else 0.0
    return {"task": task, "a": model_a, "b": model_b,
            "xa": xa, "xb": xb, "pa": pa, "pb": pb, "rho": rho,
            "n_full": len(xa)}


def run_experiment(target_info: dict, n_target: int, M: int = 1000,
                   rng=None) -> dict:
    if rng is None:
        rng = np.random.default_rng(0)
    xa, xb = target_info["xa"], target_info["xb"]
    n_full = len(xa)
    rejections = 0
    for _ in range(M):
        # Bootstrap with replacement to size n_target.
        idx = rng.integers(0, n_full, size=n_target)
        a_sub = xa[idx]
        b_sub = xb[idx]
        # Compute discordant counts.
        bc = int(((a_sub == 1) & (b_sub == 0)).sum())
        cc = int(((a_sub == 0) & (b_sub == 1)).sum())
        p = mcnemar_chi2_p(bc, cc)
        if p < ALPHA:
            rejections += 1
    return {"empirical_power": rejections / M, "M": M, "n_target": n_target}


def main():
    z_alpha = norm.ppf(1 - ALPHA / 2)
    z_beta = norm.ppf(POWER)

    rows = []
    for (task, a, b) in TARGETS:
        info = load_pair(task, a, b)
        nstar = n_star_paired(info["pa"], info["pb"], info["rho"],
                              z_alpha, z_beta)
        nstar_ceil = int(math.ceil(nstar))

        # Empirical power at N* and at slightly below / above for robustness.
        rng = np.random.default_rng(42)
        res_at = run_experiment(info, nstar_ceil, M=M, rng=rng)
        rng = np.random.default_rng(42)
        res_below = run_experiment(info, int(round(0.8 * nstar)), M=M, rng=rng)
        rng = np.random.default_rng(42)
        res_above = run_experiment(info, int(round(1.2 * nstar)), M=M, rng=rng)

        print(f"\n{task}: {info['a']}  vs  {info['b']}")
        print(f"  p_a={info['pa']:.4f}  p_b={info['pb']:.4f}  "
              f"delta={info['pa']-info['pb']:.4f}  rho={info['rho']:.3f}  "
              f"actual_N={info['n_full']}")
        print(f"  framework N* = {nstar:.1f}  (rounded {nstar_ceil})")
        print(f"  empirical power at N*    = {res_at['empirical_power']:.3f}  (target 0.80)")
        print(f"  empirical power at 0.8 N* = {res_below['empirical_power']:.3f}")
        print(f"  empirical power at 1.2 N* = {res_above['empirical_power']:.3f}")

        rows.append({
            "task": task, "model_a": info["a"], "model_b": info["b"],
            "p_a": info["pa"], "p_b": info["pb"],
            "delta": info["pa"] - info["pb"], "rho": info["rho"],
            "actual_N": info["n_full"], "n_star": nstar_ceil,
            "power_at_n_star": res_at["empirical_power"],
            "power_at_0.8_n_star": res_below["empirical_power"],
            "power_at_1.2_n_star": res_above["empirical_power"],
        })

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "prospective_results.csv", index=False)
    print(f"\nSaved prospective_results.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
