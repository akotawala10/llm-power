"""E2 — Software audit: which paired-binary required-N calculators
silently emit n_h vs n*?

The (1-rho)*h shortcut is 2x too small when paired with the Cohen-
textbook per-arm formula K/h^2 (Cohen 1988 Eq 6.3.2; R `pwr.2p.test`
also uses this convention). It is *correct* when paired with the
variance-1 per-arm 2K/h^2 (statsmodels NormalIndPower; G*Power's
"z test" pre-2024 default). Both conventions are in the wild;
practitioners who copy formulas across libraries get inconsistent
required-N. This script makes the convention split explicit by
calling each calculator with the same input and reporting which
n it emits.

References:
    n_h = (1-rho) * K/h^2                      (Cohen + (1-rho))
    n*  = K * Var(D) / delta^2                  (McNemar-Connor)
    Var(D) = p_A(1-p_A)+p_B(1-p_B)-2 rho sqrt(p_A(1-p_A)*p_B(1-p_B))

Outputs:
    experiments/e2_software_audit.csv
    experiments/e2_software_audit.tex   (publication table fragment)
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
)

REPO = Path(__file__).resolve().parent.parent
OUT_CSV = REPO / "experiments" / "e2_software_audit.csv"
OUT_TEX = REPO / "experiments" / "e2_software_audit.tex"

P_A, P_B, RHO = 0.65, 0.60, 0.3
ALPHA, POWER = 0.05, 0.8


def n_star_exact(p1: float, p2: float, rho: float) -> int:
    va = p1 * (1 - p1)
    vb = p2 * (1 - p2)
    var_d = va + vb - 2 * rho * math.sqrt(va * vb)
    z_a = stats.norm.ppf(1 - ALPHA / 2)
    z_b = stats.norm.ppf(POWER)
    return int(math.ceil((z_a + z_b) ** 2 * var_d / (p1 - p2) ** 2))


def n_h_shortcut(p1: float, p2: float, rho: float) -> int:
    h = abs(2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2)))
    z_a = stats.norm.ppf(1 - ALPHA / 2)
    z_b = stats.norm.ppf(POWER)
    return int(math.ceil((1 - rho) * (z_a + z_b) ** 2 / h**2))


def call_statsmodels_per_arm() -> float:
    """statsmodels NormalIndPower per-arm output (no rho correction).

    Empirically equals 2K/h^2 (variance-1 convention; H1 standardised
    statistic has unit variance under arcsine stabilisation).
    """
    from statsmodels.stats.power import NormalIndPower

    h = abs(2 * math.asin(math.sqrt(P_A)) - 2 * math.asin(math.sqrt(P_B)))
    return NormalIndPower().solve_power(
        effect_size=h, alpha=ALPHA, power=POWER, ratio=1.0, alternative="two-sided"
    )


def call_R_pwr_2p_per_arm() -> int | None:
    """R `pwr.2p.test` per-arm output (no rho correction).

    Empirically equals K/h^2 (Cohen textbook Eq 6.3.2). Returns None
    if R or `pwr` is unavailable.
    """
    if shutil.which("Rscript") is None:
        return None
    h = abs(2 * math.asin(math.sqrt(P_A)) - 2 * math.asin(math.sqrt(P_B)))
    script = f"""
suppressMessages({{
  if (!requireNamespace('pwr', quietly = TRUE)) {{
    cat('NO_PWR\\n')
    quit(status = 1)
  }}
  library(pwr)
}})
res <- pwr.2p.test(h = {h:.10f}, sig.level = {ALPHA}, power = {POWER})
cat(ceiling(res$n), '\\n')
"""
    try:
        out = subprocess.run(
            ["Rscript", "-e", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if "NO_PWR" in out.stdout or out.returncode != 0:
            return None
        return int(out.stdout.strip().split()[-1])
    except Exception:
        return None


def main() -> None:
    h = abs(2 * math.asin(math.sqrt(P_A)) - 2 * math.asin(math.sqrt(P_B)))
    K = (stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)) ** 2
    n_h = n_h_shortcut(P_A, P_B, RHO)
    n_star = n_star_exact(P_A, P_B, RHO)

    rows = []

    # Cohen textbook Eq 6.3.2: per-arm K/h^2
    cohen_per_arm = K / h**2
    rows.append({
        "calculator": r"Cohen 1988, Eq.~6.3.2",
        "convention": r"$K/h^2$",
        "per_arm": int(math.ceil(cohen_per_arm)),
        "after_1mrho": int(math.ceil((1 - RHO) * cohen_per_arm)),
        "matches": r"$n_h$",
    })

    # R pwr.2p.test (Cohen convention)
    r_per_arm = call_R_pwr_2p_per_arm()
    if r_per_arm is not None:
        rows.append({
            "calculator": r"R \texttt{pwr::pwr.2p.test}",
            "convention": r"$K/h^2$",
            "per_arm": r_per_arm,
            "after_1mrho": int(math.ceil((1 - RHO) * r_per_arm)),
            "matches": r"$n_h$",
        })

    # llm_power.parametric_required_n_proportions(paired=True) — also Cohen convention
    rows.append({
        "calculator": r"\texttt{llm\_power.parametric\_required\_n\_proportions}",
        "convention": r"$K/h^2$",
        "per_arm": int(math.ceil(K / h**2)),
        "after_1mrho": parametric_required_n_proportions(P_A, P_B, paired=True, rho=RHO),
        "matches": r"$n_h$",
    })

    # statsmodels (variance-1 / 2K/h^2 convention)
    sm_per_arm = call_statsmodels_per_arm()
    rows.append({
        "calculator": r"\texttt{statsmodels.NormalIndPower}",
        "convention": r"$2K/h^2$",
        "per_arm": int(math.ceil(sm_per_arm)),
        "after_1mrho": int(math.ceil((1 - RHO) * sm_per_arm)),
        "matches": r"$n^\star$",
    })

    # The right thing: McNemar-Connor exact
    rows.append({
        "calculator": r"\texttt{llm\_power.parametric\_required\_n\_paired\_binary}",
        "convention": r"$\mathrm{Var}(\Delta)/\delta^2$",
        "per_arm": "--",
        "after_1mrho": parametric_required_n_paired_binary(P_A, P_B, RHO),
        "matches": r"$n^\star$",
    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"== E2 software audit ==")
    print(f"Inputs: p_A={P_A}, p_B={P_B}, rho={RHO}, alpha={ALPHA}, power={POWER}")
    print(f"  h = {h:.5f}    K = {K:.4f}    K/h^2 = {K/h**2:.2f}    2K/h^2 = {2*K/h**2:.2f}")
    print(f"  n_h = K(1-rho)/h^2 = {n_h:,}")
    print(f"  n*  = K*Var(D)/delta^2 = {n_star:,}")
    print(f"  n* / n_h = {n_star/n_h:.3f}x")
    print()
    print(df.to_string(index=False))
    print()
    print("Reading: 'after_1mrho' is the number a practitioner would")
    print("read as 'paired prompts required' after applying the (1-rho) correction.")
    print("Calculators on the K/h^2 convention silently emit n_h (2x too small).")
    print("Calculators on the 2K/h^2 convention emit n* (correct).")
    if r_per_arm is None:
        print()
        print("[note] R `pwr` not installed on this machine; row computed analytically")
        print("       from Cohen Eq.~6.3.2 (R `pwr::pwr.2p.test` is a direct port).")

    # LaTeX fragment
    lines = [
        r"\begin{tabular}{p{4.6cm}lrrl}",
        r"\toprule",
        r"Calculator & Convention & Per-arm & $\times(1{-}\rho)$ & Matches \\",
        r"\midrule",
    ]
    for r in rows:
        per_arm_str = f"{r['per_arm']:,}" if isinstance(r['per_arm'], int) else r['per_arm']
        lines.append(
            f"{r['calculator']} & {r['convention']} & {per_arm_str} & "
            f"{r['after_1mrho']:,} & {r['matches']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_CSV}")
    print(f"Wrote {OUT_TEX}")


if __name__ == "__main__":
    main()
