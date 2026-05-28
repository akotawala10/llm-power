# Data directory

This directory holds per-prompt score CSVs pulled from publicly available
benchmark runs. Nothing is shipped in the repo (HuggingFace's licensing
varies and the parquet caches are large); everything is downloaded by the
fetcher.

## How to populate

```bash
python ../experiments/fetch_real_data.py
```

Pulls 4 tasks × 5 open-weights models from `open-llm-leaderboard/details_*`
on HF Hub. About 1.5 min on a warm cache; ~5 MB total.

## CSV schema

| column      | type   | meaning                                           |
| ----------- | ------ | ------------------------------------------------- |
| `prompt_id` | str    | first 16 hex of MD5(`full_prompt`); stable per Q  |
| `<model>`   | float  | per-question score, typically 0.0/1.0 acc-or-norm |

One row per question, one column per model, NaN for missing.

## Verified per-prompt sources we use

| Task                       | HF dataset config              | metric key | n     |
| -------------------------- | ------------------------------ | ---------- | ----- |
| ARC-Challenge (25-shot)    | `harness_arc_challenge_25`     | `acc_norm` | 1172  |
| HellaSwag (10-shot)        | `harness_hellaswag_10`         | `acc_norm` | 10042 |
| Winogrande (5-shot)        | `harness_winogrande_5`         | `acc`      | 1267  |
| GSM8K (5-shot CoT)         | `harness_gsm8k_5`              | `acc`      | 1319  |

## Other benchmarks we considered but did not use

* **MMLU**: per-question scores are split across 57 sub-task configs in the
  same details repos (`harness_hendrycksTest-*`); aggregating into a single
  CSV is mechanical but adds ~150 LOC and was deferred for the workshop
  draft. **Mark in punch list.**
* **GPQA / GPQA-Diamond**: details for current frontier models are in
  per-model leaderboard "details" repos under the `leaderboard_gpqa_*`
  configs. Not yet implemented in the fetcher; the existing engine works
  on those CSVs unmodified once fetched. **Mark in punch list.**
* **MATH-500**: per-prompt correctness is published by lm-eval-harness for
  some models; the schema differs slightly (uses `extracted_answer` rather
  than `acc`). Not yet wired in.
* **HumanEval**: per-task pass@1 results are typically stored in BigCode's
  evaluation harness output, not in the Open LLM Leaderboard details. A
  loader for the BigCode JSON format is straightforward but not yet
  written.
