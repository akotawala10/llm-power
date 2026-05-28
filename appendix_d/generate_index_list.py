"""Reproduce the seed-42 3,000-item MMLU-Pro index list for Appendix D.

The frontier-panel evaluation samples 3,000 items uniformly at random
from the MMLU-Pro test split with seed=42. This script writes the
resulting (doc_id, category) pairs to `index_seed42.csv`.

The exact ordering depends on the `datasets` library version because
HuggingFace's shuffle hash changed between major versions; this script
was validated with `datasets >= 2.18`.

Usage:
    pip install datasets pandas
    python generate_index_list.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUT = Path(__file__).parent / "index_seed42.csv"
SEED = 42
SAMPLE = 3000


def main() -> None:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    n_full = len(ds)
    ds = ds.shuffle(seed=SEED).select(range(min(SAMPLE, n_full)))
    df = pd.DataFrame({
        "doc_id": ds["question_id"],
        "category": ds["category"],
    })
    df.to_csv(OUT, index=False)
    print(
        f"Wrote {len(df)} rows to {OUT.name} "
        f"(MMLU-Pro test split size = {n_full}, seed = {SEED})"
    )


if __name__ == "__main__":
    main()
