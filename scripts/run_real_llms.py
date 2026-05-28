"""F1 frontier-panel runner for Power Failures.

Runs paired-binary correctness on MMLU-Pro for the four-model frontier panel:

  - GPT-5.4                                   (Azure Cognitive Services)
  - GPT-5.5                                   (Azure Cognitive Services, separate resource)
  - DeepSeek-V3.2                             (Azure AI Foundry)
  - Llama-4-Maverick-17B-128E-Instruct-FP8    (Azure AI Foundry)

Output:
    data/benchmarks/mmlupro_frontier_per_item.parquet
        columns: (doc_id, model, score)  -- same schema as
        data/benchmarks/mmlupro_per_item.parquet so the existing
        a3_mmlupro_mcnemar.py pipeline can read it directly.

Per-item caching to data/cache/frontier/<model>/<doc_id>.json -- re-runs are
free; partial runs resume.

Usage:
    pip install python-dotenv openai httpx datasets pandas pyarrow tqdm
    python scripts/run_real_llms.py [--limit N] [--models gpt55,gpt54,deepseek,llama4]
                                    [--shots 5] [--workers 8]

Notes on the prompt protocol:
  - Default is 5-shot CoT, with shots drawn per-category from the MMLU-Pro
    validation split (matches the lm-eval-harness `mmlu_pro` task convention
    used by the OLL v2 leaderboard).
  - Pass `--shots 0` for zero-shot.
  - All four models receive the *same* prompt; correctness is paired across
    them, which is the only thing the paired-McNemar pipeline needs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from openai import AzureOpenAI
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "data" / "cache" / "frontier"
OUT = REPO / "data" / "benchmarks" / "mmlupro_frontier_per_item.parquet"
load_dotenv(REPO / ".env")


# ---------------------------------------------------------------------------
# Provider routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    label: str
    provider: str           # "azure_openai" | "azure_foundry"
    deployment: str
    api_key: str
    endpoint: str
    api_version: Optional[str] = None


def model_specs(only: Optional[set[str]] = None) -> list[ModelSpec]:
    """Build the F1 panel from .env. ``only`` filters by short alias."""
    pool = {
        "gpt54": lambda: ModelSpec(
            label="GPT-5.4",
            provider="azure_openai",
            deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        ),
        "gpt55": lambda: ModelSpec(
            label="GPT-5.5",
            provider="azure_openai",
            deployment=os.environ["AZURE_GPT55_DEPLOYMENT"],
            api_key=os.environ["AZURE_GPT55_API_KEY"],
            endpoint=os.environ["AZURE_GPT55_ENDPOINT"],
            api_version=os.environ["AZURE_GPT55_API_VERSION"],
        ),
        "deepseek": lambda: ModelSpec(
            label="DeepSeek-V3.2",
            provider="azure_foundry",
            deployment=os.environ["AZURE_FOUNDRY_DEPLOYMENT_DEEPSEEK_V32"],
            api_key=os.environ["AZURE_FOUNDRY_API_KEY"],
            endpoint=os.environ["AZURE_FOUNDRY_ENDPOINT"],
        ),
        "llama4": lambda: ModelSpec(
            label="Llama-4-Maverick-17B-128E-Instruct-FP8",
            provider="azure_foundry",
            deployment=os.environ["AZURE_FOUNDRY_DEPLOYMENT_LLAMA4"],
            api_key=os.environ["AZURE_FOUNDRY_API_KEY"],
            endpoint=os.environ["AZURE_FOUNDRY_ENDPOINT"],
        ),
    }
    keys = list(pool.keys()) if only is None else [k for k in pool if k in only]
    return [pool[k]() for k in keys]


# ---------------------------------------------------------------------------
# MMLU-Pro prompt + answer extraction
# ---------------------------------------------------------------------------


LETTERS = "ABCDEFGHIJ"
# Tried in order; first hit wins, last match within the chosen pattern wins.
_ANSWER_PATTERNS = [
    # "answer is X" with optional markdown bold / parens / braces between
    # "is" and the letter:  e.g. "the answer is (X)", "the answer is **(X)**",
    # "the answer is **X**", "answer is \\boxed{X}".
    re.compile(r"answer\s+is[^A-Za-z]*([A-J])\b", re.IGNORECASE),
    # "matches X" / "matches option X" / "Matches option **I**". Covers chat
    # models that paraphrase the conclusion instead of using the canonical
    # "the answer is X" terminator.
    re.compile(r"matches\b[^A-Za-z]*(?:option\b[^A-Za-z]*)?([A-J])\b", re.IGNORECASE),
    # Trailing numbered-list fallback: a final "N. X" at end of response,
    # for chat models that emit a "Final answers:" summary list.
    re.compile(r"(?:^|\n)\s*\d+\.\s*\*{0,2}([A-J])\b\.?\*{0,2}\s*$", re.MULTILINE),
]


def format_prompt(question: str, options: list[str], category: str, shots: list[dict]) -> str:
    """Format an MMLU-Pro prompt in the lm-eval-harness `mmlu_pro` style.

    Uses explicit "Question:" / "Answer:" headers to keep the model from
    treating the target item as the next entry in a numbered sequence
    (which we observed produces final-answers lists without the
    "the answer is X" terminator).
    """
    parts = [
        f"The following are multiple choice questions (with answers) about {category}. "
        'Think step by step and then finish your answer with "the answer is (X)" '
        "where X is the correct letter choice.\n"
    ]
    for s in shots:
        opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(s["options"]))
        cot = s.get("cot", "").strip()
        ans = LETTERS[s["answer_index"]]
        parts.append(
            f"\nQuestion:\n{s['question']}\nOptions:\n{opts}\n"
            f"Answer: Let's think step by step. {cot} The answer is ({ans}).\n"
        )
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))
    parts.append(f"\nQuestion:\n{question}\nOptions:\n{opts}\nAnswer: Let's think step by step.")
    return "".join(parts)


def extract_answer(response: str) -> Optional[str]:
    if not response:
        return None
    for pat in _ANSWER_PATTERNS:
        matches = pat.findall(response)
        if matches:
            return matches[-1].upper()
    return None


# ---------------------------------------------------------------------------
# API calls
# ---------------------------------------------------------------------------


def call_azure_openai(spec: ModelSpec, prompt: str) -> str:
    client = AzureOpenAI(
        api_key=spec.api_key,
        api_version=spec.api_version,
        azure_endpoint=spec.endpoint,
    )
    # GPT-5.x are reasoning models on the new Responses API: they require
    # `max_completion_tokens` (not `max_tokens`), default temperature is fixed
    # at 1.0, and the budget covers both hidden reasoning and the visible
    # response — so we give it plenty of headroom for 5-shot CoT MMLU-Pro.
    resp = client.chat.completions.create(
        model=spec.deployment,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=8192,
    )
    return resp.choices[0].message.content or ""


def call_azure_foundry(spec: ModelSpec, prompt: str) -> str:
    headers = {"Authorization": f"Bearer {spec.api_key}", "Content-Type": "application/json"}
    body = {
        "model": spec.deployment,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.0,
    }
    # The openai SDK auto-retries on 429/5xx; httpx does not. Hand-roll
    # exponential backoff for the foundry endpoint.
    max_attempts = 4
    for attempt in range(max_attempts):
        try:
            resp = httpx.post(spec.endpoint, headers=headers, json=body, timeout=180)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                wait = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"] or ""
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            if attempt < max_attempts - 1:
                time.sleep((2 ** attempt) + random.uniform(0, 1))
                continue
            raise
    raise RuntimeError(f"foundry call failed after {max_attempts} attempts")


def call_model(spec: ModelSpec, prompt: str) -> str:
    if spec.provider == "azure_openai":
        return call_azure_openai(spec, prompt)
    if spec.provider == "azure_foundry":
        return call_azure_foundry(spec, prompt)
    raise ValueError(f"unknown provider: {spec.provider}")


# ---------------------------------------------------------------------------
# Per-item runner with caching
# ---------------------------------------------------------------------------


def doc_id(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", label)


def cache_path(label: str, doc: str) -> Path:
    return CACHE / safe_label(label) / f"{doc}.json"


def run_one(spec: ModelSpec, item: dict, shots: list[dict]) -> dict:
    doc = doc_id(item["question"])
    cp = cache_path(spec.label, doc)
    if cp.exists():
        try:
            rec = json.loads(cp.read_text())
            # Re-extract the answer if the cache has the model's response but
            # no score (e.g. earlier regex was too strict). Saves API spend
            # whenever we improve `extract_answer`.
            if rec.get("response") and rec.get("score") is None:
                pred = extract_answer(rec["response"])
                truth = rec.get("truth") or LETTERS[item["answer_index"]]
                rec.update({
                    "pred": pred,
                    "truth": truth,
                    "score": int(pred == truth) if pred is not None else None,
                })
                cp.write_text(json.dumps(rec))
            return rec
        except json.JSONDecodeError:
            cp.unlink(missing_ok=True)
    prompt = format_prompt(item["question"], item["options"], item["category"], shots)
    rec: dict = {"doc_id": doc, "model": spec.label, "category": item["category"]}
    try:
        response = call_model(spec, prompt)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:240]}"
        rec["score"] = None
        # Cache errors too, so a follow-up run can inspect failures without
        # re-burning API spend; delete the cache file when retrying.
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(rec))
        return rec
    pred = extract_answer(response)
    truth = LETTERS[item["answer_index"]]
    rec.update({
        "pred": pred,
        "truth": truth,
        "score": int(pred == truth) if pred is not None else None,
        "response": response,
    })
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(rec))
    return rec


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def load_shot_pool(n_shots: int) -> dict[str, list[dict]]:
    """Per-category list of validation examples with CoT for few-shot prompting."""
    if n_shots <= 0:
        return {}
    val = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    by_cat: dict[str, list[dict]] = {}
    for ex in val:
        by_cat.setdefault(ex["category"], []).append({
            "question": ex["question"],
            "options": list(ex["options"]),
            "answer_index": ex["answer_index"],
            "cot": ex.get("cot_content", "") or "",
        })
    return by_cat


def main() -> None:
    ap = argparse.ArgumentParser(description="F1 frontier-panel runner.")
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate only the first N test items (smoke test)")
    ap.add_argument("--sample", type=int, default=None,
                    help="random subsample of N test items (preserves the same item set across models via fixed seed)")
    ap.add_argument("--seed", type=int, default=20260507,
                    help="random seed for --sample (fixed default so repeated runs reuse the cache)")
    ap.add_argument("--models", type=str, default=None,
                    help="comma-separated subset of {gpt54, gpt55, deepseek, llama4}")
    ap.add_argument("--shots", type=int, default=5, help="few-shot examples (0 = zero-shot)")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent in-flight calls per model")
    args = ap.parse_args()

    only = set(args.models.split(",")) if args.models else None
    specs = model_specs(only=only)
    if not specs:
        print(f"No models selected (filter: {args.models}).", file=sys.stderr)
        sys.exit(1)

    print("Loading MMLU-Pro test split...")
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    if args.sample:
        ds = ds.shuffle(seed=args.seed).select(range(min(args.sample, len(ds))))
    elif args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"  {len(ds)} items")

    print(f"Loading shot pool (--shots {args.shots})...")
    shot_pool = load_shot_pool(args.shots)

    rows: list[dict] = []
    for spec in specs:
        print(f"\n== {spec.label}  (deployment: {spec.deployment}) ==")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = []
            for item in ds:
                shots = shot_pool.get(item["category"], [])[:args.shots]
                futures.append(ex.submit(run_one, spec, item, shots))
            for f in tqdm(as_completed(futures), total=len(futures), desc=spec.label):
                rows.append(f.result())

    df = pd.DataFrame(rows)
    errors = df[df.get("error").notna()] if "error" in df.columns else df.iloc[:0]
    if len(errors):
        print(f"\n[warn] {len(errors)} items errored across all models")

    df_scored = df.dropna(subset=["score"])
    df_out = df_scored[["doc_id", "model", "score"]].copy()
    df_out["score"] = df_out["score"].astype(int)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(OUT, index=False)
    print(f"\nWrote {OUT}")
    print(f"  rows: {len(df_out):,}  models: {df_out['model'].nunique()}  unique items: {df_out['doc_id'].nunique():,}")
    print("\nPer-model accuracy:")
    print(df_out.groupby("model")["score"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
