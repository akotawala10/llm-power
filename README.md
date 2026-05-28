# llm-power

Resolution diagnostics for **paired LLM benchmark comparisons**.
Companion code to *Resolution Diagnostics for Paired LLM Evaluation*
(Anany Kotawala, Princeton University; **ICML 2026 Workshop on
Hypothesis Testing**).

## What it does

Given two systems' per-prompt scores on a benchmark, `llm-power`
answers three questions:

* **Resolution ratio** `q = N / N*`. Does the benchmark have enough
  shared prompts to distinguish the displayed gap from sampling
  noise at conventional `(α, 1−β) = (0.05, 0.8)`?
* **Required paired sample size** `N*`. How many shared prompts are
  needed to detect a target gap at conventional power?
* **Minimum detectable effect** `δ_MDE`. At the current `N`, what is
  the smallest gap the benchmark can distinguish from noise?

These are the three quantities in the paper's **reporting
checklist (Table 8)**.

## Install

```bash
pip install -e .
```

Dependencies: `numpy >= 1.23`, `scipy >= 1.10`, `pandas >= 2.0`,
`matplotlib >= 3.6`. Pure CPU; no GPU needed.

## Quick start

```python
import numpy as np
from llm_power import (
    cohens_h,
    paired_bootstrap_delta,
    parametric_required_n_proportions,   # shortcut n_h (Cohen-h + (1-rho))
    parametric_required_n_paired_binary, # correct N* from paired-difference variance
    required_n_mcnemar,
    bootstrap_power,
)

# Two models with pass rates 0.65 and 0.60 at within-pair correlation rho=0.30.
print(parametric_required_n_proportions(0.65, 0.60, paired=True, rho=0.30))
# 515   --- the (1-rho)-shortcut; half the correct N*.

print(parametric_required_n_paired_binary(0.65, 0.60, rho=0.30))
# 1028  --- the correct paired-binary N* (Eq. 6 in the paper).

# This 2x deficit is Lemma 1 of the paper.

# Empirical power at n=500 using actual per-prompt scores:
a = np.random.binomial(1, 0.65, size=5000).astype(float)
b = np.random.binomial(1, 0.60, size=5000).astype(float)
res = bootstrap_power(a, b, n=500, n_trials=300, n_resamples=300)
print(res.power, "+/-", res.se)
```

## Reproducing the paper

The full pipeline runs end-to-end on a laptop in under 15 minutes.

1. **Install and run the tests** (26 unit tests, should all pass):
   ```bash
   pip install -e .
   pytest tests/
   ```

2. **Fetch the cached per-question OLL v1 scores**
   (5 open-weights models on 4 tasks: ARC-Challenge, HellaSwag,
   Winogrande, GSM8K). Cached CSVs ship with the repo under
   `data/`; if you want to re-pull from the HuggingFace
   `open-llm-leaderboard/details_*` repos:
   ```bash
   python experiments/fetch_real_data.py
   ```

3. **Lemma 1 numerical verification** (paper §4 numerical check
   and Appendix A):
   ```bash
   python experiments/e6_ratio_heatmap.py
   ```
   Produces `experiments/e6_ratio_heatmap.csv` over the
   `(p, ρ, δ)` grid that verifies the `O(δ²)` bound.

4. **Calculator-misuse audit** (paper Table 1):
   ```bash
   python experiments/e2_software_audit.py
   ```
   Compares Cohen 1988, G\*Power 3.1, R `pwr`,
   `statsmodels.NormalIndPower`, and `llm_power` at the worked
   example `(p_A, p_B, ρ) = (0.65, 0.60, 0.30)`.

5. **Finite-sample calibration grid** (paper Table 2):
   ```bash
   python experiments/e7_variant_calibration.py
   ```

6. **OLL v1 reanalysis** (paper Figure 1, Figure 2, Table 3,
   Table 5):
   ```bash
   python experiments/d_miller_vs_paired.py     # Figure 1
   python experiments/reanalysis_real.py        # Figure 2 + Table 3
   python experiments/e_close_pair_arbiters.py  # Table 5
   ```

7. **Prospective validation** (paper Table 4):
   ```bash
   python experiments/analysis_prospective.py
   ```

8. **MMLU-Pro paired item-level analysis** (paper Figure 3,
   Table 6, Table 10):
   ```bash
   python experiments/a3_mmlupro_mcnemar.py     # Figure 3 + Table 10
   python experiments/analysis_real_icc.py      # Table 6 (IID)
   python experiments/analysis_icc_bootstrap.py # Appendix G
   python experiments/analysis_cluster_definitions.py # §6.4 sensitivity
   python experiments/analysis_rho_sensitivity.py     # §6.2 ρ-sensitivity
   ```

9. **Anytime-valid e-process** (paper Figure 4, Appendix C):
   ```bash
   python experiments/c_cluster_robustness.py
   ```

10. **Closed-source frontier panel** (paper Appendix D).
    This requires Azure API access; copy `.env.example` to `.env`
    and fill in your credentials, then:
    ```bash
    python experiments/f1_frontier_mcnemar.py
    ```

11. **Synthetic validation** (paper Appendix B, Figures 5 and 6):
    ```bash
    python experiments/synthetic_validation.py  # Figure 5
    python experiments/synthetic_graded.py      # Figure 6
    ```

## Repository layout

```
icml-power/
├── pyproject.toml
├── README.md
├── LICENSE                       # MIT
├── llm_power/                    # the pip-installable package
│   ├── __init__.py
│   ├── effect_sizes.py           # Cohen's h, log OR, paired bootstrap
│   ├── power.py                  # parametric required-N + bootstrap engine
│   └── reanalysis.py             # CSV loaders, required-N tables
├── tests/                        # 26 unit tests, pytest
├── experiments/                  # scripts that produce every figure + table
├── data/                         # cached per-prompt CSVs (4 OLL v1 tasks)
└── figures/                      # PDF figures used by the paper
```

## API summary

| Function | Purpose |
|---|---|
| `cohens_h(p1, p2)` | Cohen's *h* for two proportions. |
| `log_odds_ratio(wins_a, wins_b, ties=0, tie_split=0.5)` | log OR for pairwise preferences with Haldane correction. |
| `paired_bootstrap_delta(scores_a, scores_b, n_resamples=10000)` | Mean(a-b) with bootstrap CI. |
| `parametric_required_n_proportions(p1, p2, alpha, power, paired=False, rho=0)` | Shortcut `n_h` (Cohen-h + (1-ρ) family). |
| `parametric_required_n_paired_binary(p1, p2, rho, alpha, power)` | Correct paired-binary `N*` from Eq. 6 of the paper. |
| `required_n_mcnemar(n_ab, n_ba, n_observed, alpha, power)` | Discordance-form McNemar required-N. |
| `parametric_required_n_paired(mean_diff, sd_diff, alpha, power)` | Paired-*t* required-N for graded paired diffs. |
| `bootstrap_power(a_pop, b_pop, n, n_trials, n_resamples, alpha, paired)` | Empirical Monte-Carlo power. |
| `bootstrap_required_n(a_pop, b_pop, target_power, n_grid)` | Smallest grid N achieving target empirical power. |
| `required_n(effect, alpha, power, kind)` | Unified dispatcher for parametric formulas. |
| `reanalysis.load_csv(path)` | Load a per-prompt score matrix from CSV. |
| `reanalysis.required_n_table(bench, A, B, target_deltas)` | Tabulate required-N at multiple effect sizes. |

## Citation

```bibtex
@inproceedings{kotawala2026resolution,
  title     = {Resolution Diagnostics for Paired {LLM} Evaluation},
  author    = {Kotawala, Anany},
  booktitle = {ICML 2026 Workshop on Hypothesis Testing},
  year      = {2026}
}
```

## License

MIT. See `LICENSE`.
