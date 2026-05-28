# Appendix D — Closed-source frontier panel (reproduction receipts)

This directory documents the closed-source frontier panel reported in
**Appendix D** of *Resolution Diagnostics for Paired LLM Evaluation*.

The frontier panel is **illustrative** (deployments rotate, and the
exact GPT-5.4/5.5 endpoints will not be stable long-term). The
load-bearing claim is that Lemma 1's factor-of-two pattern replicates
on a different model class and evaluation route, not that any specific
model ranking is durable.

## Setup

* **Models.** Four pay-walled API models:
  * `GPT-5.5` — Azure OpenAI (one resource)
  * `GPT-5.4` — Azure OpenAI (separate resource within the same account)
  * `DeepSeek-V3.2` — Azure AI Foundry
  * `Llama-4-Maverick-17B-128E-Instruct-FP8` — Azure AI Foundry
* **Benchmark.** MMLU-Pro test split.
* **Subsample.** 3,000 items drawn uniformly at random from the
  MMLU-Pro test split, with seed = 42.
* **All-four-scored items.** After dropping any item where at least one
  model errored or did not emit a parseable answer, `N = 1,350`
  paired-correct items remain.
* **Date.** 2026-05-09.
* **Prompt protocol.** 5-shot chain-of-thought, with shots drawn
  per-category from the MMLU-Pro validation split (the
  `lm-evaluation-harness mmlu_pro` task convention used by the OLL v2
  leaderboard). All four models receive the same prompt; correctness
  is paired across them.

## Files in this directory

* `README.md` — this file.
* `models.json` — exact API model identifier strings, endpoints, and
  call timestamps. **(see file; some fields are placeholders pending
  redaction review)**
* `prompt_template.md` — verbatim 5-shot CoT prompt template (with
  the per-category shot pool placeholder). **(see file)**
* `index_seed42.csv` — 3,000-item index list into the MMLU-Pro test
  split (the actual rows sampled). **(reproduce via the script below;
  see "Reproducing the index list" for the seed/version caveat)**

## Headline numbers from Appendix D

The three adjacent-rank pairs on the panel:

| Pair | Models | Gap (pp) | ρ̂ | Shortcut / N\* | Verdict |
|---|---|---:|---:|---:|---|
| rank 1 vs 2 | GPT-5.5 vs GPT-5.4 | … | … | ≈ 0.50 | resolved |
| rank 2 vs 3 | GPT-5.4 vs Llama-4-Maverick | … | … | ≈ 0.50 | resolved |
| **rank 3 vs 4** | **Llama-4-Maverick vs DeepSeek-V3.2** | **2.8** | **0.48** | **≈ 0.50** | **unresolved at N=1,350** |

Shortcut/N\* ratio across the three pairs: `[0.496, 0.500]` (median
`0.497`). Lemma 1's factor-of-two prediction holds on a different
model class.

The full per-pair table is in `../experiments/f1_frontier_mcnemar.csv`.
The figure is `../figures/fig_mcnemar_frontier.pdf`.

## Reproducing the panel

The full pipeline:

```bash
# 1. Pull cached per-item correctness from the four-model panel
#    (requires Azure credentials in .env; see ../.env.example)
python ../scripts/run_real_llms.py \
    --sample 3000 --seed 42 --shots 5 \
    --models gpt55,gpt54,deepseek,llama4

# 2. Compute paired McNemar required-N for the adjacent-rank pairs
python ../experiments/f1_frontier_mcnemar.py
```

`scripts/run_real_llms.py` caches per-item responses under
`../data/cache/frontier/<model>/<doc_id>.json`, so re-runs are free
and partial runs resume.

## Reproducing the index list

The 3,000-item sample is `datasets.shuffle(seed=42).select(range(3000))`
on the `mmlu_pro` test split as published on the HuggingFace hub. The
exact ordering depends on the `datasets` library version (the hash
algorithm changed between major versions); the headline `N = 1,350`
all-four-scored count was produced with `datasets >= 2.18`.

To regenerate the index file:

```bash
pip install datasets
python -c "
from datasets import load_dataset
ds = load_dataset('TIGER-Lab/MMLU-Pro', split='test')
ds = ds.shuffle(seed=42).select(range(3000))
import pandas as pd
pd.DataFrame({'doc_id': ds['question_id']}).to_csv(
    'index_seed42.csv', index=False)
"
```

## Verbatim prompt template

See `prompt_template.md` for the full template. The per-category shot
pool is the standard `lm-evaluation-harness mmlu_pro` 5-shot CoT pool,
drawn from the MMLU-Pro validation split with deterministic ordering.

## Security / reproducibility notes

* `../.env` is gitignored. It contains live Azure API keys. Copy
  `../.env.example` and fill in your credentials to reproduce.
* The four frontier models are subject to silent deployment rotation
  by their providers. The 2026-05-09 snapshot in `models.json`
  records the exact API endpoint and `model` identifier string that
  was reachable at that moment. If those endpoints have moved by the
  time you read this, the numbers in Appendix D will not exactly
  replicate; the *shortcut/N\* ≈ 0.50* pattern should replicate on
  any four-model frontier panel, since it is a consequence of
  Lemma 1, not of any specific model.
