"""Unit tests for llm_power.reanalysis."""

import numpy as np

from llm_power.reanalysis import (
    required_n_table,
    summarize,
    synthetic_pair_bernoulli,
)


def test_synthetic_pair_marginals():
    bench = synthetic_pair_bernoulli(n_prompts=20000, p_a=0.65, p_b=0.55, rho=0.4, seed=0)
    a, b = bench.pair("A", "B")
    assert abs(a.mean() - 0.65) < 0.02
    assert abs(b.mean() - 0.55) < 0.02
    rho_hat = float(np.corrcoef(a, b)[0, 1])
    # Tetrachoric -> Bernoulli weakens correlation; just check sign and magnitude.
    assert 0.1 < rho_hat < 0.6


def test_required_n_table_columns():
    bench = synthetic_pair_bernoulli(n_prompts=500, p_a=0.62, p_b=0.60, rho=0.4, seed=0)
    df = required_n_table(bench, "A", "B", target_deltas=(0.01, 0.02, 0.05))
    expected_cols = {
        "target_delta", "p_a_observed", "p_b_implied", "rho_paired",
        "required_n_unpaired", "required_n_paired", "actual_n",
        "ratio_required_to_actual",
    }
    assert expected_cols.issubset(set(df.columns))
    # Required N should monotonically decrease as detectable delta grows.
    assert df.iloc[0]["required_n_unpaired"] > df.iloc[-1]["required_n_unpaired"]


def test_summarize_basic():
    bench = synthetic_pair_bernoulli(n_prompts=500, p_a=0.62, p_b=0.60, rho=0.4, seed=0)
    df = summarize(bench)
    assert len(df) == 2  # one row per ordered pair
    assert "cohens_h" in df.columns
