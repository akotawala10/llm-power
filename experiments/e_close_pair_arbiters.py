"""E -- Multi-arbiter agreement on close OLL v1 pairs.

Reviewer concern: "the paper relies on the bootstrap as its empirical
arbiter; what about exact tests?" We run four arbiters on every close
($|\\delta| \\leq 2\\%$) ordered pair across the four OLL v1 tasks and verify
they reach the same rejection decision at $\\alpha = 0.05$:

  1. Asymptotic McNemar $\\chi^2_1$
  2. Exact two-sided conditional binomial (== randomization on signs)
  3. Mid-$p$ binomial
  4. Paired percentile bootstrap on $\\bar D$

For binary outcomes, randomization on discordant signs is identical to
the exact conditional binomial test; we keep them as a single column.

Outputs:
    experiments/e_close_pair_arbiters.csv
    experiments/e_close_pair_arbiters_table.tex
    experiments/e_close_pair_arbiters_summary.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
OUT_CSV = REPO / "experiments" / "e_close_pair_arbiters.csv"
OUT_TEX = REPO / "experiments" / "e_close_pair_arbiters_table.tex"
OUT_JSON = REPO / "experiments" / "e_close_pair_arbiters_summary.json"

ALPHA = 0.05
BOOT_RESAMPLES = 5000
CLOSE_THRESHOLD = 0.02  # |delta| <= 2%

TASKS = {
    "ARC-Challenge": REPO / "data" / "harness_arc_challenge_25.csv",
    "HellaSwag":     REPO / "data" / "harness_hellaswag_10.csv",
    "Winogrande":    REPO / "data" / "harness_winogrande_5.csv",
    "GSM8K":         REPO / "data" / "harness_gsm8k_5.csv",
}


def discordant_counts(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    n_ab = int(((a == 1) & (b == 0)).sum())
    n_ba = int(((a == 0) & (b == 1)).sum())
    return n_ab, n_ba


def p_chi2(n_ab: int, n_ba: int) -> float:
    d = n_ab + n_ba
    if d == 0:
        return 1.0
    stat = (n_ab - n_ba) ** 2 / d
    return float(stats.chi2.sf(stat, 1))


def p_exact(n_ab: int, n_ba: int) -> float:
    d = n_ab + n_ba
    if d == 0:
        return 1.0
    k = min(n_ab, n_ba)
    return min(2.0 * float(stats.binom.cdf(k, d, 0.5)), 1.0)


def p_midp(n_ab: int, n_ba: int) -> float:
    d = n_ab + n_ba
    if d == 0:
        return 1.0
    k = min(n_ab, n_ba)
    p_ex = min(2.0 * float(stats.binom.cdf(k, d, 0.5)), 1.0)
    return p_ex - float(stats.binom.pmf(k, d, 0.5))


def bootstrap_reject(
    a: np.ndarray, b: np.ndarray, alpha: float, n_resamples: int, rng
) -> tuple[bool, float, float]:
    """Paired percentile-bootstrap CI on E[D]; reject if 0 not in CI."""
    diff = (a - b).astype(np.float64)
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return (lo > 0.0 or hi < 0.0), lo, hi


def main() -> None:
    rng = np.random.default_rng(42)

    rows = []
    for task, path in TASKS.items():
        df = pd.read_csv(path)
        models = [c for c in df.columns if c != "prompt_id"]
        n_obs = len(df)
        # Enumerate ordered pairs with p_A > p_B and |delta| <= threshold.
        accs = {m: float(df[m].mean()) for m in models}
        for i, ma in enumerate(models):
            for j, mb in enumerate(models):
                if i == j:
                    continue
                if accs[ma] <= accs[mb]:
                    continue
                delta = accs[ma] - accs[mb]
                if abs(delta) > CLOSE_THRESHOLD:
                    continue
                a = df[ma].astype(int).to_numpy()
                b = df[mb].astype(int).to_numpy()
                n_ab, n_ba = discordant_counts(a, b)
                p1 = p_chi2(n_ab, n_ba)
                p2 = p_exact(n_ab, n_ba)
                p3 = p_midp(n_ab, n_ba)
                rej_b, ci_lo, ci_hi = bootstrap_reject(a, b, ALPHA, BOOT_RESAMPLES, rng)
                rows.append({
                    "task": task,
                    "model_a": ma, "model_b": mb,
                    "p_a": accs[ma], "p_b": accs[mb], "delta": delta,
                    "n_obs": n_obs,
                    "n_ab": n_ab, "n_ba": n_ba,
                    "p_chi2": p1, "p_exact": p2, "p_midp": p3,
                    "boot_ci_lo": ci_lo, "boot_ci_hi": ci_hi,
                    "rej_chi2": int(p1 < ALPHA),
                    "rej_exact": int(p2 < ALPHA),
                    "rej_midp": int(p3 < ALPHA),
                    "rej_boot": int(rej_b),
                })

    out_df = pd.DataFrame(rows).sort_values(["task", "delta"]).reset_index(drop=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n{len(out_df)} close pairs (|delta| <= {CLOSE_THRESHOLD*100:.0f}%) found.")

    # Agreement check
    cols = ["rej_chi2", "rej_exact", "rej_midp", "rej_boot"]
    out_df["all_agree"] = (out_df[cols].nunique(axis=1) == 1).astype(int)
    n_agree = int(out_df["all_agree"].sum())
    print(f"All-four arbiters agree on rejection: {n_agree}/{len(out_df)} pairs")
    print(f"All-four arbiters fail to reject: {((out_df[cols] == 0).all(axis=1)).sum()}/{len(out_df)} pairs")
    print(f"Any arbiter rejects: {(out_df[cols].sum(axis=1) > 0).sum()}/{len(out_df)} pairs")

    # Print per-pair details
    print("\nPer-pair p-values and verdicts:")
    cols_view = ["task", "model_a", "model_b", "delta",
                 "p_chi2", "p_exact", "p_midp", "rej_boot"]
    print(out_df[cols_view].to_string(
        index=False,
        formatters={
            "delta": "{:+.4f}".format,
            "p_chi2": "{:.3f}".format,
            "p_exact": "{:.3f}".format,
            "p_midp": "{:.3f}".format,
        },
    ))

    # LaTeX table fragment (compact, headlines only)
    rep = out_df.copy()
    rep["pair_short"] = rep.apply(
        lambda r: f"{r['model_a'].split('-')[0][:6]} vs {r['model_b'].split('-')[0][:6]}",
        axis=1,
    )
    lines = [
        r"\begin{tabular}{llrrrrrl}",
        r"\toprule",
        r"Task & Pair & $\delta$ & $p_{\chi^2}$ & $p_{\mathrm{exact}}$ & $p_{\text{mid-}p}$ & boot 95\% CI on $\bar D$ & verdict \\",
        r"\midrule",
    ]
    for _, r in rep.iterrows():
        verdict = "fail to reject" if r["all_agree"] and r["rej_chi2"] == 0 else (
            "reject" if r["all_agree"] and r["rej_chi2"] == 1 else "split"
        )
        ci = f"$[{r['boot_ci_lo']:+.4f}, {r['boot_ci_hi']:+.4f}]$"
        lines.append(
            f"{r['task']} & {r['pair_short']} & ${r['delta']*100:+.2f}\\%$ & "
            f"${r['p_chi2']:.2f}$ & ${r['p_exact']:.2f}$ & ${r['p_midp']:.2f}$ & "
            f"{ci} & {verdict} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    OUT_TEX.write_text("\n".join(lines) + "\n")

    summary = {
        "n_pairs": int(len(out_df)),
        "n_all_agree": n_agree,
        "n_fail_to_reject_all": int(((out_df[cols] == 0).all(axis=1)).sum()),
        "n_any_reject": int((out_df[cols].sum(axis=1) > 0).sum()),
        "alpha": ALPHA,
        "close_threshold": CLOSE_THRESHOLD,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {OUT_CSV}\nWrote {OUT_TEX}\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
