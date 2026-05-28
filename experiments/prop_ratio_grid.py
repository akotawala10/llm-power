"""Numerical verification of Proposition 1 (factor-of-two gap).

Evaluates n_h / n* on two grids:

(a) full grid: p_A, p_B in [0.2, 0.95], rho in [0, 0.9], any delta > 0
(b) small-effect regime: same p, rho, restricted to delta in (0, 0.05]
(c) realistic-leaderboard regime: p in [0.3, 0.9], delta in (0, 0.2],
    rho in [0.1, 0.9]

Prints min/max/median on each, which are the numerical statements in
the paper's Proposition 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    parametric_required_n_proportions,
    parametric_required_n_paired_binary,
)


def sweep(p_range, rho_range, delta_max, label, n_p=30, n_rho=10):
    pa_grid = np.linspace(*p_range, n_p)
    pb_grid = np.linspace(*p_range, n_p)
    rho_grid = np.linspace(*rho_range, n_rho)
    ratios = []
    for pa in pa_grid:
        for pb in pb_grid:
            d = pa - pb
            if not (1e-4 < d <= delta_max):
                continue
            for rho in rho_grid:
                nh = parametric_required_n_proportions(
                    pa, pb, paired=True, rho=rho,
                )
                ne = parametric_required_n_paired_binary(pa, pb, rho=rho)
                ratios.append(nh / ne)
    r = np.asarray(ratios, dtype=float)
    print(f"{label}")
    print(f"  grid points:         {len(r):>6d}")
    print(f"  min / median / max:  {r.min():.4f} / {np.median(r):.4f} / {r.max():.4f}")
    return r


if __name__ == "__main__":
    print("Proposition 1 numerical verification:\n")
    sweep((0.2, 0.95), (0.0, 0.9), 1.0,
          "(a) full grid, any delta")
    print()
    sweep((0.2, 0.95), (0.0, 0.9), 0.05,
          "(b) small-effect: delta in (0, 0.05]")
    print()
    sweep((0.3, 0.9), (0.1, 0.9), 0.2,
          "(c) realistic-leaderboard: p in [0.3,0.9], delta<=0.2, rho>=0.1")
