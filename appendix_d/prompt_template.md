# 5-shot Chain-of-Thought prompt template (Appendix D frontier panel)

The frontier-panel evaluation uses the
`lm-evaluation-harness mmlu_pro` 5-shot CoT task as its prompt
protocol. This is the same task definition the Open LLM Leaderboard v2
uses to score open-weights models on MMLU-Pro, so the open-weights
analysis in §6.2 and the closed-source frontier panel in Appendix D
share the prompt protocol exactly.

## Template (per item)

For a test question `q` in category `c`, the full prompt sent to
each model is:

```
The following are multiple choice questions (with answers) about {category}.

Question: {shot_1.question}
Options: A. {shot_1.A}
         B. {shot_1.B}
         ...
Answer: Let's think step by step. {shot_1.cot_reasoning}
The answer is ({shot_1.correct_letter}).

Question: {shot_2.question}
Options: A. {shot_2.A}
         B. {shot_2.B}
         ...
Answer: Let's think step by step. {shot_2.cot_reasoning}
The answer is ({shot_2.correct_letter}).

... (3 more shots, all from category {c}) ...

Question: {q.question}
Options: A. {q.A}
         B. {q.B}
         ...
Answer: Let's think step by step.
```

The model is expected to emit one or more sentences of reasoning,
followed by a final line of the form `The answer is (X).` for
`X ∈ {A, B, ..., letter for the last option}`. Correctness is judged
by exact-match on the parenthesised letter on the final non-empty
line.

## Shot selection

* The 5 shots for each test item come from the MMLU-Pro **validation**
  split, restricted to items sharing the test item's category.
* Within a category, the 5 shots are drawn in deterministic order
  (sorted by `question_id` ascending), so the same test category
  always sees the same 5 shots across all four models.
* This is identical to the harness's default 5-shot ordering for the
  `mmlu_pro` task — no per-model or per-item shuffling.

## Parsing convention

* The final line matching the regex
  `r"the answer is \(?([A-J])\)?"` (case-insensitive) is taken as the
  model's predicted letter.
* If no match is found in the model's completion, the item is recorded
  as a parse failure and dropped from the `all_four_scored` set.

## Where to find the exact prompt strings used

The full text of each rendered prompt (one file per `doc_id`, per
model) is cached at:

```
../data/cache/frontier/<model_alias>/<doc_id>.json
```

Each cache file is a JSON object with fields:

```json
{
  "doc_id": "...",
  "category": "...",
  "prompt": "<full rendered 5-shot CoT prompt>",
  "completion": "<model's raw completion>",
  "parsed_answer": "B",
  "gold_answer": "B",
  "correct": 1
}
```

These cache files are the source of truth for "the verbatim 5-shot CoT
prompt" referenced in Appendix D of the paper.
