"""Re-analysis of real per-prompt benchmark CSVs.

For each task in data/, compute:
  (1) Pairwise summary (Cohen's h, paired bootstrap CI for delta, observed
      delta, paired correlation) for every ordered (A, B) pair with
      mean(A) > mean(B).
  (2) Required-N at target deltas 1%, 2%, 5% using the EXACT paired
      formula (parametric_required_n_paired_binary), tabulated per pair.
  (3) Headline: for each task and on the pooled data, fraction of observed
      pairwise comparisons with |delta| <= THRESHOLD that are formally
      underpowered (required_n > actual_n). Uncertainty is quantified by
      bootstrap resampling of the MODEL SET with replacement.

Figures:
  fig_actual_vs_required.pdf   -- scatter of actual vs required n for
                                  every pair; color = task, size ~ |delta|.
  fig_required_n_bar.pdf       -- median required-n per task at each
                                  target delta, IQR bars.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42  # ICML: embed TrueType, avoid Type-3
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_power.power import (
    parametric_required_n_paired_binary,
    parametric_required_n_proportions,
)
from llm_power.reanalysis import load_csv, summarize


REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGS = REPO / "paper" / "figures"
LOCAL_FIGS = REPO / "figures"
EXPER = REPO / "experiments"
FIGS.mkdir(parents=True, exist_ok=True)
LOCAL_FIGS.mkdir(parents=True, exist_ok=True)

TASKS = [
    ("harness_arc_challenge_25.csv", "ARC-Challenge"),
    ("harness_hellaswag_10.csv", "HellaSwag"),
    ("harness_winogrande_5.csv", "Winogrande"),
    ("harness_gsm8k_5.csv", "GSM8K"),
]

DELTAS = (0.01, 0.02, 0.05)
ALPHA = 0.05
POWER = 0.8
UNDERPOWER_THRESHOLD = 0.02  # |delta| <= 2% = "close leaderboard comparison"
N_BOOTSTRAP = 500              # model-set bootstrap replicates
N_PAIR_BOOTSTRAP = 500         # per-pair prompt-bootstrap replicates


def _safe_rho(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r):
        return 0.0
    return max(min(r, 0.999), -0.999)


def _required_n_exact(pa: float, pb: float, rho: float) -> float:
    """Thin wrapper that swallows the degenerate cases and returns inf."""
    if pa == pb:
        return np.inf
    try:
        return float(parametric_required_n_paired_binary(
            pa, pb, rho=rho, alpha=ALPHA, power=POWER,
        ))
    except ValueError:
        return np.inf


def per_pair_prompt_bootstrap(a: np.ndarray, b: np.ndarray,
                              B: int = N_PAIR_BOOTSTRAP,
                              seed: int = 0) -> dict:
    """Prompt-level bootstrap CI on required-N for a single pair.

    Resamples prompt indices with replacement B times; on each resample
    recomputes (p_a, p_b, rho) and the exact paired-Bernoulli required-N.
    Returns median / 5th / 95th / fraction of resamples where delta
    flipped sign or collapsed to zero (required-N infinite).
    """
    rng = np.random.default_rng(seed)
    n = len(a)
    reqs = np.empty(B, dtype=float)
    n_zero = 0
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        aa, bb = a[idx], b[idx]
        pa_bs = float(aa.mean())
        pb_bs = float(bb.mean())
        if pa_bs == pb_bs:
            reqs[i] = np.inf
            n_zero += 1
            continue
        if np.std(aa) == 0 or np.std(bb) == 0:
            rho_bs = 0.0
        else:
            r = float(np.corrcoef(aa, bb)[0, 1])
            rho_bs = 0.0 if not np.isfinite(r) else max(-0.999, min(0.999, r))
        reqs[i] = _required_n_exact(pa_bs, pb_bs, rho_bs)
        if not np.isfinite(reqs[i]):
            n_zero += 1
    # Percentiles over finite draws; report inf for 95th when >5% are inf.
    finite_mask = np.isfinite(reqs)
    finite = reqs[finite_mask]
    if len(finite) == 0:
        return {"point": np.inf, "lo": np.inf, "hi": np.inf,
                "frac_inf": 1.0, "B": B}
    med = float(np.median(finite)) if finite_mask.all() else float(
        np.percentile(finite, 50.0 * len(reqs) / max(1, len(finite)))
    )
    # Honest percentiles: if >5% of draws are infinite, hi should be inf.
    frac_inf = float((~finite_mask).mean())
    if frac_inf > 0.05:
        hi = np.inf
    else:
        hi = float(np.percentile(finite, 95.0))
    lo = float(np.percentile(finite, 5.0))
    return {"point": med, "lo": lo, "hi": hi, "frac_inf": frac_inf, "B": B}


def all_pairs_table(bench, pair_bootstrap: bool = True) -> pd.DataFrame:
    """Compute one row per ordered pair (A, B) with mean(A) > mean(B)."""
    rows = []
    n_actual = bench.scores.shape[0]
    for i, ma in enumerate(bench.models):
        for j, mb in enumerate(bench.models):
            if i == j:
                continue
            a, b = bench.scores[:, i], bench.scores[:, j]
            pa, pb = float(a.mean()), float(b.mean())
            if pa <= pb:
                continue
            delta = pa - pb
            rho = _safe_rho(a, b)
            req_paired = _required_n_exact(pa, pb, rho)
            # Cohen's-h-based paired N for cross-reference.
            try:
                req_cohen = parametric_required_n_proportions(
                    pa, pb, alpha=ALPHA, power=POWER, paired=True, rho=rho,
                )
            except ValueError:
                req_cohen = np.nan
            row = {
                "model_a": ma, "model_b": mb,
                "p_a": pa, "p_b": pb, "delta": delta,
                "rho_paired": rho,
                "actual_n": n_actual,
                "required_n_paired": req_paired,
                "required_n_cohen_approx": req_cohen,
                "ratio": req_paired / n_actual,
            }
            if pair_bootstrap:
                bs = per_pair_prompt_bootstrap(a, b, B=N_PAIR_BOOTSTRAP,
                                               seed=17 * (i + 1) + j)
                row["required_n_lo"] = bs["lo"]
                row["required_n_hi"] = bs["hi"]
                row["required_n_bs_median"] = bs["point"]
                row["frac_bs_inf"] = bs["frac_inf"]
            rows.append(row)
    return pd.DataFrame(rows)


def required_n_at_targets(pa_grid: np.ndarray, delta: float,
                          rho_grid: np.ndarray) -> np.ndarray:
    """Return required-N at the given target delta for every pair,
    holding the pair's observed p_a and rho fixed."""
    out = np.zeros_like(pa_grid, dtype=float)
    for k, (pa, rho) in enumerate(zip(pa_grid, rho_grid)):
        pb = max(0.0, min(1.0, pa - delta))
        if pa == pb:
            out[k] = np.inf
            continue
        try:
            out[k] = parametric_required_n_paired_binary(
                pa, pb, rho=rho, alpha=ALPHA, power=POWER,
            )
        except ValueError:
            out[k] = np.inf
    return out


def bootstrap_conditional_fraction(pair_df: pd.DataFrame,
                                   models: list[str],
                                   threshold: float,
                                   n_bootstrap: int,
                                   seed: int = 0) -> dict:
    """Resample the MODEL SET with replacement. For each resample, count
    the fraction of induced pairs with |delta| <= threshold that are
    underpowered (ratio > 1). Returns median / 5th / 95th percentiles.

    The resampled statistic operationalises the reviewer's point: if
    you shift the model set by one model, how much does 'fraction
    underpowered at small delta' move?
    """
    rng = np.random.default_rng(seed)
    models_arr = np.array(models)
    k = len(models_arr)
    pair_lookup = {
        (r["model_a"], r["model_b"]): r for _, r in pair_df.iterrows()
    }

    fracs = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(models_arr, size=k, replace=True)
        # Build ordered pairs from the resample, deduplicating within
        # the resample to avoid double-counting identical draws.
        seen = set()
        rows = []
        for i, ma in enumerate(sampled):
            for j, mb in enumerate(sampled):
                if i == j or ma == mb:
                    continue
                if (ma, mb) in seen:
                    continue
                seen.add((ma, mb))
                if (ma, mb) in pair_lookup:
                    rows.append(pair_lookup[(ma, mb)])
        if not rows:
            continue
        sub = pd.DataFrame(rows)
        close = sub[sub["delta"].abs() <= threshold]
        if len(close) == 0:
            continue
        underpowered = (close["ratio"] > 1.0).sum()
        fracs.append(underpowered / len(close))
    fracs = np.asarray(fracs, dtype=float)
    if len(fracs) == 0:
        return {"n_bs": 0}
    return {
        "n_bs": int(len(fracs)),
        "point": float(np.median(fracs)),
        "lo": float(np.percentile(fracs, 5.0)),
        "hi": float(np.percentile(fracs, 95.0)),
        "mean": float(np.mean(fracs)),
    }


def main():
    summary_rows = []
    pair_rows_all = []
    required_rows = []

    per_task_pair_df = {}   # pretty -> DataFrame of all pairs for that task
    per_task_models = {}    # pretty -> list[str]

    for fname, pretty in TASKS:
        path = DATA / fname
        if not path.exists():
            print(f"[skip] {pretty}: missing {path}")
            continue
        bench = load_csv(str(path), name=pretty)
        n_actual = bench.scores.shape[0]
        print(f"\n=== {pretty}  (n={n_actual}, models={len(bench.models)}) ===")

        s = summarize(bench)
        s.insert(0, "task", pretty)
        summary_rows.append(s)

        pdf = all_pairs_table(bench)
        pdf.insert(0, "task", pretty)
        pair_rows_all.append(pdf)
        per_task_pair_df[pretty] = pdf
        per_task_models[pretty] = list(bench.models)

        # Required-N at fixed target deltas, per pair.
        for d in DELTAS:
            req_target = required_n_at_targets(
                pdf["p_a"].to_numpy(), d, pdf["rho_paired"].to_numpy(),
            )
            tgt = pdf.copy()
            tgt["target_delta"] = d
            tgt["required_n_at_target"] = req_target
            required_rows.append(tgt)

    if not summary_rows:
        print("no data loaded; aborting")
        return

    summary_df = pd.concat(summary_rows, ignore_index=True)
    pairs_df = pd.concat(pair_rows_all, ignore_index=True)
    required_df = pd.concat(required_rows, ignore_index=True)

    summary_df.to_csv(EXPER / "reanalysis_summary.csv", index=False)
    pairs_df.to_csv(EXPER / "reanalysis_actual_vs_required.csv", index=False)
    required_df.to_csv(EXPER / "reanalysis_required_n.csv", index=False)
    print("\n[wrote]")
    print("  reanalysis_summary.csv")
    print("  reanalysis_actual_vs_required.csv")
    print("  reanalysis_required_n.csv")

    # ------------------------------------------------------------------
    # Headline (conditional): fraction of |delta| <= threshold pairs
    # that are underpowered, with model-set bootstrap CI.
    # ------------------------------------------------------------------
    headline = []
    for pretty, pdf in per_task_pair_df.items():
        close = pdf[pdf["delta"].abs() <= UNDERPOWER_THRESHOLD]
        total = len(close)
        under = int((close["ratio"] > 1.0).sum()) if total else 0
        bs = bootstrap_conditional_fraction(
            pdf, per_task_models[pretty], UNDERPOWER_THRESHOLD,
            n_bootstrap=N_BOOTSTRAP, seed=1,
        )
        headline.append({
            "task": pretty,
            "n_close_pairs": int(total),
            "n_underpowered": under,
            "fraction_underpowered": under / total if total else np.nan,
            "bs_median": bs.get("point", np.nan),
            "bs_lo": bs.get("lo", np.nan),
            "bs_hi": bs.get("hi", np.nan),
        })

    # Pooled across tasks.
    pooled_close = pairs_df[pairs_df["delta"].abs() <= UNDERPOWER_THRESHOLD]
    pooled_total = len(pooled_close)
    pooled_under = int((pooled_close["ratio"] > 1.0).sum()) if pooled_total else 0
    # Pool bootstrap draws from per-task bootstraps (stratified).
    pooled_fracs = []
    rng = np.random.default_rng(2)
    for _ in range(N_BOOTSTRAP):
        rows = []
        for pretty, pdf in per_task_pair_df.items():
            models_arr = np.array(per_task_models[pretty])
            k = len(models_arr)
            sampled = rng.choice(models_arr, size=k, replace=True)
            seen = set()
            for i, ma in enumerate(sampled):
                for j, mb in enumerate(sampled):
                    if i == j or ma == mb or (ma, mb) in seen:
                        continue
                    seen.add((ma, mb))
                    sub = pdf[(pdf["model_a"] == ma) & (pdf["model_b"] == mb)]
                    if not sub.empty:
                        rows.append(sub.iloc[0])
        if not rows:
            continue
        joined = pd.DataFrame(rows)
        close = joined[joined["delta"].abs() <= UNDERPOWER_THRESHOLD]
        if len(close) == 0:
            continue
        pooled_fracs.append(float((close["ratio"] > 1.0).mean()))
    pooled_fracs = np.asarray(pooled_fracs, dtype=float)
    pooled_bs = {
        "point": float(np.median(pooled_fracs)) if len(pooled_fracs) else np.nan,
        "lo": float(np.percentile(pooled_fracs, 5.0)) if len(pooled_fracs) else np.nan,
        "hi": float(np.percentile(pooled_fracs, 95.0)) if len(pooled_fracs) else np.nan,
    }
    headline.append({
        "task": "POOLED",
        "n_close_pairs": pooled_total,
        "n_underpowered": pooled_under,
        "fraction_underpowered": pooled_under / pooled_total if pooled_total else np.nan,
        "bs_median": pooled_bs["point"],
        "bs_lo": pooled_bs["lo"],
        "bs_hi": pooled_bs["hi"],
    })
    headline_df = pd.DataFrame(headline)
    headline_df.to_csv(EXPER / "headline_conditional.csv", index=False)
    print("\nHeadline (conditional): fraction of pairs with |delta| <= "
          f"{int(UNDERPOWER_THRESHOLD*100)}% that are underpowered")
    print(headline_df.to_string(index=False))

    # Also keep the older bucket-style summary for backward comparison.
    bucket_rows = []
    for pretty, pdf in per_task_pair_df.items():
        if pdf.empty:
            continue
        sub = pdf.sort_values("delta")
        bucket_rows.append({"task": pretty, "bucket": "smallest",
                            "delta": float(sub.iloc[0]["delta"]),
                            "ratio": float(sub.iloc[0]["ratio"])})
        bucket_rows.append({"task": pretty, "bucket": "median",
                            "delta": float(sub.iloc[len(sub)//2]["delta"]),
                            "ratio": float(sub.iloc[len(sub)//2]["ratio"])})
        bucket_rows.append({"task": pretty, "bucket": "largest",
                            "delta": float(sub.iloc[-1]["delta"]),
                            "ratio": float(sub.iloc[-1]["ratio"])})
    bucket_df = pd.DataFrame(bucket_rows)
    ratios = bucket_df.groupby("bucket")["ratio"].agg(["median", "mean", "min", "max"])
    ratios.to_csv(EXPER / "headline_ratios.csv")
    print("\nBucket ratios (for back-compat / appendix):")
    print(ratios.to_string())

    # ------------------------------------------------------------------
    # Figure: required-N per-task IQR at each target delta
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    tasks_present = list(per_task_pair_df.keys())
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(DELTAS)))
    width = 0.25
    x = np.arange(len(tasks_present))
    for k, (d, color) in enumerate(zip(DELTAS, colors)):
        vals_med = []
        vals_lo = []
        vals_hi = []
        for t in tasks_present:
            sub = required_df[
                (required_df["task"] == t)
                & (required_df["target_delta"] == d)
            ]["required_n_at_target"]
            arr = sub.replace(np.inf, np.nan).dropna().to_numpy()
            if len(arr) == 0:
                vals_med.append(np.nan); vals_lo.append(np.nan); vals_hi.append(np.nan)
                continue
            vals_med.append(float(np.median(arr)))
            vals_lo.append(float(np.percentile(arr, 25)))
            vals_hi.append(float(np.percentile(arr, 75)))
        bar = ax.bar(x + (k - 1) * width, vals_med, width=width,
                     color=color, label=f"$\\delta={int(d*100)}\\%$",
                     edgecolor="black", linewidth=0.4)
        # IQR errorbars (asymmetric about median).
        err_lo = np.asarray(vals_med) - np.asarray(vals_lo)
        err_hi = np.asarray(vals_hi) - np.asarray(vals_med)
        ax.errorbar(x + (k - 1) * width, vals_med,
                    yerr=[err_lo, err_hi], fmt="none",
                    ecolor="black", lw=0.6, capsize=2)
    # Overlay actual-n dashes per task.
    for j, t in enumerate(tasks_present):
        pdf = per_task_pair_df[t]
        if pdf.empty:
            continue
        n_actual = int(pdf["actual_n"].iloc[0])
        ax.hlines(n_actual, j - 1.5 * width, j + 1.5 * width,
                  colors="crimson", lw=1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks_present, rotation=12, ha="right", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("Required $n$ (exact paired formula)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Required sample size to detect $\\delta$ "
                 "(bars: median, whiskers: IQR across pairs; red: actual $n$)",
                 fontsize=9)
    fig.tight_layout()
    out = FIGS / "fig_required_n_bar.pdf"
    fig.savefig(out, dpi=200)
    fig.savefig(LOCAL_FIGS / "fig_required_n_bar.pdf", dpi=200)
    plt.close(fig)
    print(f"  fig_required_n_bar.pdf")

    # ------------------------------------------------------------------
    # Figure (headline): actual vs required n, ALL pairs, colored by task.
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    task_palette = {
        "ARC-Challenge": "#1f77b4",
        "HellaSwag": "#2ca02c",
        "Winogrande": "#d62728",
        "GSM8K": "#9467bd",
    }
    max_finite_req = float(
        pairs_df["required_n_paired"].replace(np.inf, np.nan).max()
    )
    max_xy = max(max_finite_req, float(pairs_df["actual_n"].max()))
    cap_top = max_xy * 3.0  # y-axis clip for infinite or extreme hi bounds
    for t, pdf in per_task_pair_df.items():
        color = task_palette.get(t, "gray")
        size = 25 + 350 * np.clip(pdf["delta"].abs(), 0.0, 0.15)
        # Per-pair 5th/95th CI from prompt bootstrap.
        y = pdf["required_n_paired"].to_numpy(dtype=float)
        lo_arr = pdf["required_n_lo"].to_numpy(dtype=float)
        hi_arr = pdf["required_n_hi"].to_numpy(dtype=float)
        hi_clipped = np.minimum(np.where(np.isfinite(hi_arr), hi_arr, cap_top),
                                cap_top)
        err_lo = np.clip(y - lo_arr, 0.0, None)
        err_hi = np.clip(hi_clipped - y, 0.0, None)
        # Grey error bars first so markers draw on top.
        ax.errorbar(
            pdf["actual_n"], y, yerr=[err_lo, err_hi],
            fmt="none", ecolor=color, elinewidth=0.7, alpha=0.4, capsize=1.5,
        )
        ax.scatter(
            pdf["actual_n"], y,
            s=size, color=color, alpha=0.75, edgecolor="black", linewidth=0.4,
            label=f"{t} ({len(pdf)} pairs)",
        )
    # Diagonal y=x and resolved/unresolved shading.
    lo = 50
    ax.plot([lo, max_xy * 2], [lo, max_xy * 2], "k:", lw=0.8, label="$y=x$")
    ax.fill_between([lo, max_xy * 2], [lo, max_xy * 2],
                    [cap_top, cap_top], color="red", alpha=0.04, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual benchmark $n$")
    ax.set_ylabel(r"Required $n$ at observed $\delta$ ($\alpha{=}0.05,\,1{-}\beta{=}0.8$)")
    ax.set_ylim(lo, cap_top)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax.set_title("Resolution diagnostic: actual vs.\\ required $n$ "
                 "(prompt bootstrap CIs, $B{=}500$)", fontsize=9)
    ax.text(max_xy * 0.9, max_xy * 1.6, "unresolved",
            fontsize=9, color="darkred", ha="right", alpha=0.85, weight="bold")
    ax.text(max_xy * 1.7, lo * 1.4, "resolved",
            fontsize=8, color="darkgreen", ha="right", alpha=0.6)

    # Inset zoom on the y=x boundary band, placed in the lower-right
    # quadrant where there are few main-plot data points (the legend
    # already occupies the upper-left).
    inset = ax.inset_axes([0.56, 0.07, 0.40, 0.40])
    inset.plot([lo, max_xy * 2], [lo, max_xy * 2], "k:", lw=0.7)
    inset.fill_between([lo, max_xy * 2], [lo, max_xy * 2],
                       [cap_top, cap_top], color="red", alpha=0.05, zorder=0)
    for t, pdf in per_task_pair_df.items():
        color = task_palette.get(t, "gray")
        size = 18 + 200 * np.clip(pdf["delta"].abs(), 0.0, 0.15)
        ratio = pdf["required_n_paired"] / pdf["actual_n"]
        mask = (ratio > 0.1) & (ratio < 10) & np.isfinite(pdf["required_n_paired"])
        if mask.any():
            inset.scatter(pdf.loc[mask, "actual_n"],
                          pdf.loc[mask, "required_n_paired"],
                          s=size[mask], color=color, alpha=0.75,
                          edgecolor="black", linewidth=0.3)
    inset.set_xscale("log")
    inset.set_yscale("log")
    inset.set_xlim(900, max_xy * 1.05)
    inset.set_ylim(150, max_xy * 1.05)
    inset.tick_params(axis="both", which="both", labelsize=6, length=2.5)
    inset.set_title("zoom near $y{=}x$", fontsize=7.5, pad=2)

    fig.tight_layout()
    out = FIGS / "fig_actual_vs_required.pdf"
    fig.savefig(out, dpi=200)
    fig.savefig(LOCAL_FIGS / "fig_actual_vs_required.pdf", dpi=200)
    plt.close(fig)
    print(f"  fig_actual_vs_required.pdf")


if __name__ == "__main__":
    main()
