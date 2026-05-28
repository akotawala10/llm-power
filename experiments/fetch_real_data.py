"""Fetch per-question accuracy CSVs for several open-weights models from the
Open LLM Leaderboard "details" repos on HuggingFace.

Outputs: data/<task>.csv with one row per question and one column per model
(values are 0/1 metric.acc; the prompt id is the (full_prompt) hash).
"""

from __future__ import annotations

import hashlib
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
from datasets import load_dataset

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Models -- chosen because their details repos are all populated for the
# tasks below. All are publicly downloadable open-weights models.
MODELS = [
    "meta-llama__Meta-Llama-3-8B-Instruct",
    "meta-llama__Meta-Llama-3-8B",
    "mistralai__Mistral-7B-Instruct-v0.2",
    "mistralai__Mistral-7B-v0.1",
    "google__gemma-7b-it",
    "google__gemma-7b",
]

# Tasks: harness names with their stable splits.
TASKS = [
    ("harness_arc_challenge_25", "acc_norm"),
    ("harness_hellaswag_10", "acc_norm"),
    ("harness_winogrande_5", "acc"),
    ("harness_gsm8k_5", "acc"),
]


def _prompt_id(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


def _model_label(repo_short: str) -> str:
    # Convert "meta-llama__Meta-Llama-3-8B-Instruct" -> "Llama-3-8B-Instruct"
    return repo_short.split("__")[-1]


def fetch_one(model: str, task: str, metric_key: str) -> pd.DataFrame | None:
    repo = f"open-llm-leaderboard/details_{model}"
    try:
        ds = load_dataset(repo, task, split="latest")
    except Exception as e:
        print(f"  [skip] {model}/{task}: {type(e).__name__}: {str(e)[:120]}")
        return None
    rows = []
    for r in ds:
        m = r.get("metrics") or {}
        if metric_key not in m:
            continue
        rows.append({
            "prompt_id": _prompt_id(r.get("full_prompt", "")),
            _model_label(model): float(m[metric_key]),
        })
    return pd.DataFrame(rows)


def fetch_task(task: str, metric_key: str) -> pd.DataFrame:
    print(f"[task] {task} (metric={metric_key})")
    merged = None
    for model in MODELS:
        print(f"  fetching {model}")
        df = fetch_one(model, task, metric_key)
        if df is None or df.empty:
            continue
        # Drop dup prompt_ids within a single model (keep first).
        df = df.drop_duplicates(subset=["prompt_id"])
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on="prompt_id", how="outer")
    return merged if merged is not None else pd.DataFrame()


def main():
    summary = []
    for task, metric_key in TASKS:
        df = fetch_task(task, metric_key)
        if df.empty:
            print(f"  ! no data for {task}")
            continue
        n_models = df.shape[1] - 1
        n_full = df.dropna().shape[0]
        out = DATA_DIR / f"{task}.csv"
        df.to_csv(out, index=False)
        print(f"  -> {out}  shape={df.shape}, fully-paired rows={n_full}")
        summary.append({
            "task": task, "n_prompts": df.shape[0],
            "n_fully_paired": n_full, "n_models": n_models,
        })
    pd.DataFrame(summary).to_csv(DATA_DIR / "summary.csv", index=False)
    print("\n[done]")


if __name__ == "__main__":
    main()
