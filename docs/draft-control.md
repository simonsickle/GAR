# Does drafting still help after the first search?

This exploratory follow-up was specified after scoring the 1,500 primary HotpotQA questions and before running the scored MuSiQue, SQuAD and smaller-model comparisons. The [original design](iterations.md) and its prespecified test are unchanged.

On HotpotQA, the same loop reached 970 exact answers with the up-front guesses and 968 without them. It used about 4.78 seconds per question with guesses and 2.67 seconds without. The small gap in score could reflect that particular dataset or model. The earlier pilots and the original study were also available when choosing this comparison.

## Follow-up

Run `refine-rag` on every question in each of the cohorts below. It uses the same planner, retrieval updates, four-pass limit and sentence-based reader as `igar`. It begins with the question search and skips the three initial guesses and their search probes. The planner can still generate hypotheses from the evidence. This tests the added value of the **opening** generation and its searches.

| Cohort | Questions | Model | Outcome |
|---|---:|---|---|
| MuSiQue-Ans | 600 | Qwen4 | Exact answer, also by chain length |
| SQuAD 1.1 | 500 | Qwen4 | Exact answer |
| SQuAD with reference removed | 229 | Qwen4 | Abstention |
| HotpotQA subset | 750 | Qwen3.5-4B | Exact answer |

Reuse the same questions, ordering, reference labels, pinned model, corpus, top five, code and inference settings as each corresponding iterative GAR run. Check equality of the initial question search on every pair. Use 5,000 paired resamples, report switches in both directions, and keep the direction of each comparison as iterative GAR minus RAG with follow-up. Inspect passage coverage, exact answers with exactly the annotated citations, partial-credit F1 and cost alongside the primary metric for answerable items. Keep all cohorts separate.

These calls are timed separately after the original runs, outside their randomized order. They add no new questions. Wall times may reflect differences in machine load. Calls and generated tokens are more comparable across sessions. The original comparisons, summary tables and totals stay intact. Supplementary exports live under `controls/`, with separate timing records. The combined `analysis.json` lists them under `controls` and the explorer labels the additional comparisons.

## Reproduce

Follow the [main study setup](../README.md#run-the-iterative-benchmark), then use these commands. The first two run just the extra control on two new local ports. The third reconciles tokens and timings with both server logs. The last command rebuilds the full report, including the original runs, using the recorded responses. Each timing import expects fresh uninterrupted logs.

```sh
GAR_PORT=18195 .venv/bin/python -m scripts.iteration_study --controls --trials musique squad withheld
GAR_PORT=18196 .venv/bin/python -m scripts.iteration_study --controls --trials small
.venv/bin/python -m scripts.runtime_check --controls --root .cache/loop-runs \
    --qwen4-log .cache/ask-18195.log --small-log .cache/ask-18196.log
.venv/bin/python -m scripts.iteration_results --raw .cache/loop-runs \
    --out .cache/iterative-report --full
```

If the main run used a custom directory, pass it to both study commands with `--out` and use that same directory for `--root` and `--raw`. Adding `--controls` to either study command puts the extra results in a subdirectory separate from the original checkpoints.
