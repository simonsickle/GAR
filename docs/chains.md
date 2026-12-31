# Can generating the intermediate claims help?

This follow-up was designed after scoring the [answer-first loop](../results/iterations/REPORT.md) on HotpotQA and MuSiQue. It asks a different question. If the model proposes individual links **before** retrieval, can it find the whole chain of evidence more often? This is a new experiment. The earlier results and the [original test](iterations.md) stay separate.

## Why try this?

On 200 four-step MuSiQue questions, Qwen4 iterative GAR got 41 exact answers. Only four of those 41 came with exactly the reference passage set. All four target passages were present in the union of the top 20 results of the actual searches on 111 questions. The reader saw all of them, even spread across passes, on just 12 questions. It had all four together in the final five on eight.

This suggested two changes. Give distinct checks a chance to contribute passages and carry earlier findings forward while looking up the next link. The difference between 111 and 12 motivates the work. It is measured using labels after the fact. An inference system cannot know which of the many retrieved passages is the target.

## Primary decision

Before testing the new systems on the scored questions, fix the primary comparison to **Chain GAR versus iterative GAR on 400 four-source 2WikiMultihopQA comparisons**, using **normalized exact answer plus exactly the reference set of passages cited**. Use a two-sided exact McNemar test at 0.05 and a paired 95% bootstrap interval with 5,000 draws. Report switches both ways. This new primary comparison is separate from the earlier study.

The main metric is deliberately strict. A lucky guess can score on exact answer alone. A correct response with a redundant citation misses the joint metric. Conversely, a citation can point to the correct document yet fail to justify the answer. Inspect both outcomes along with the selected sentences.

Secondary measures include exact answer, token F1, full reference coverage in the final five, calls, tokens, mean and 95th percentile latency, first-round coverage and stopping depth. Include results for each MuSiQue chain length and check uncertainty by resampling connected groups of questions sharing a reference title. Keep the datasets separate. All secondary analyses are exploratory.

## Comparisons

Run seven methods, with fresh calls in a reproducibly shuffled order on each question. All receive the same local Qwen4 model, corpus and SQLite FTS5 index.

| Method | Opening | After opening |
|---|---|---|
| `rag` | Search the question | Answer once |
| `gar` | Draft three possible answers | Retrieve and verify once |
| `igar` | Draft three possible answers | Plan a search, then review and revise |
| `refine-rag` | Search the question without drafting | Same planner and reader as iterative GAR |
| `matched-rag` | Search before drafting the same three answers | Same planner and reader as iterative GAR |
| `chain-gar` | Generate checks and tentative intermediate values with no passages | Search and review missing links |
| `chain-rag` | Show five question matches before generating the checks | Same chain algorithm |

The first five systems use the prompts, retrieval and decision rules of the earlier study. The last two test a different unit of generation. A plan might ask which firm acquired a brand, who founded that firm and where the founder was born. It can refer to the result of an earlier check without fixing that result to the model's first guess.

Each check can contribute a search with its tentative value and an independent search with the proposed value terms removed. Keep a small selection from each priority queue. A reader sees the numbered evidence and the proposed questions, with guesses withheld. It can identify intermediate values, request one more search, give an answer supported by sentence references or abstain. Values appearing in the selected sentence or title can replace tentative names in later searches. Only references explicitly selected in the final reading count as citations.

Use at most four evidence passes, at most five passages per reading and the first 2,400 characters of each passage. Also score shorter chain policies using actual prefixes. In a separate retrieval-only diagnostic, remove the explicit guessed values while retaining the generated check texts and compare the first retrieval. This replay cannot establish how the final answer would change.

Chain GAR versus iterative GAR changes several components at once. Chain RAG isolates access to the first five passages during plan generation. The systems have the same context limit per reading but may use different amounts of computation. Use the same quantization, llama.cpp runtime, greedy decoding, seed, disabled prompt caching, timing rules and scoring conventions as in the [iterative study](iterations.md). Log every generation and replay the returned choices, sentence references and searches.

## Questions selected before inference

[Preparation code](../scripts/chain_data.py) fixes seed 20270101. Model input is limited to the question and actual retrievals. The model gets no reference answer, group, decomposition, support flags, gold article titles, source IDs or question-specific candidate list.

| Cohort | Questions | Corpus | Selection |
|---|---:|---:|---|
| 2WikiMultihopQA | 400 | 56,687 | Bridge comparisons with four distinct supporting paragraphs |
| MuSiQue-Ans | 450 | 21,100 | 150 questions each with two, three and four steps |
| HotpotQA | 300 | 66,581 | 251 bridge and 49 comparison questions |

**2WikiMultihopQA.** Pool all development contexts before selecting the questions. Draw 20 pilot and 400 scored questions. All 1,600 scored reference titles are distinct, with no reference title in the pilot or in the earlier HotpotQA, MuSiQue or SQuAD passage pools, after folding underscores, whitespace and case. The questions have a particular comparison structure. Results should not be generalized to every four-step problem.

**MuSiQue.** Exclude the 45 pilots and 600 earlier questions, normalized question duplicates and any repeated full set of reference passages. The new combinations still draw from the same pool. Among 150 four-step cases, 47 use four individual paragraphs that appeared in the earlier references, 93 reuse three, nine reuse two and one reuses one. Distinct questions alone do not make these observations independent.

**HotpotQA.** Exclude the pilot and the first 3,750 evaluation questions. Require 600 distinct reference titles, none previously used as a reference in this project. The underlying retrieval pool is unchanged.

All three are custom pooled-search tests. Public questions may have appeared in training. One file per cohort stores the reference questions separately from the index. SHA-256 digests of the prepared scored question files are fixed below.

| Cohort | SHA-256 |
|---|---|
| 2WikiMultihopQA | `ccf3078207182da50df267e5862862d9c305a8a11344676e5d7b91e6e4055e9b` |
| MuSiQue | `49ca280ab59408f419beb57ae28c914b3849a6c261ec97ed9c231c2862b10569` |
| HotpotQA | `b34248ad9c9b5c056abeef3b9c8ccc16fe22c95fa7712bf80d7f22ba0418d89b` |

## Development boundaries

Earlier study outputs, separate pilot questions and synthetic fixtures may inform the implementation. On the 45 MuSiQue pilot cases, I also used the annotated decomposition, idealized guesses and an idealized passage selector to diagnose ranking. A bonus for seeing a proposed value alongside a named subject improved four-source retrieval in that diagnostic. Those artificial inputs never enter scored inference, and those figures are excluded from model results. The implementation can be refined on pilots before the scored run. No scored response will be used to choose a prompt, checkpoint or method configuration for this comparison.

[Self-ask](https://aclanthology.org/2023.findings-emnlp.378/) is related work on generating follow-up questions and using search for subproblems. The question here is how this particular generation and evidence-selection procedure performs against the local controls. See [input sources and modifications](../data/README.md).
