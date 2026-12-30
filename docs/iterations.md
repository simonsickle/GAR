# Can GAR benefit from searching again?

This is the plan for a second study, fixed before running its scored questions. The [first study](experiment.md) found that the original retrieval-first, two-call system answered more HotpotQA questions correctly than one-pass GAR. That motivates testing both the order of retrieval and the value of another round.

## Decision and comparisons

**Primary question.** On 1,500 fresh multi-document questions with Qwen4, does iterative GAR improve normalized exact match over the original GAR? Compare both systems on every question. Report the difference, paired 95% interval, switches in both directions and a two-sided exact McNemar test at 0.05.

The result of that test alone cannot explain a gain. The loop also changes how the model reads evidence. Use these secondary comparisons to separate the effects.

| Comparison with iterative GAR | What it asks |
|---|---|
| Original RAG (`rag`) | How far does the complete system get beyond a single search and answer? |
| Original iterative RAG (`iterative`) | Can it improve on the strongest system from the first study? |
| One pass of the new GAR reader | What changes when it can refine the search while keeping the same reader? |
| `refine-rag` | What does the up-front hypothesis call add when the other system can do the same subsequent work? |
| `matched-rag` | What changes if the first three guesses get to see the question search results? |
| `igar --early-stop` | Is it worth trying to answer before explicitly planning a follow-up? |
| Two-pass prefix of `igar` | How often does a later round change a decision? |

On the primary set, also evaluate the combination of question-only search and the new one-pass reader. Together with the new GAR one-pass reader and both refinement conditions this forms a two-by-two comparison. Report how the value of drafting changes when refinement is available. The added calls cost time, so report real tokens, mean and tail latency and evidence coverage beside accuracy. No oracle selects an answer, a stopping point or a subset of questions.

## Algorithms

All searches use SQLite FTS5 BM25 over a pooled corpus. Keep five passages at a time and at most 2,400 characters of each body. Use the same [fusion algorithm](experiment.md#fixed-run) as before. Each draft gives one affirmative query and an independent query with the proposed answer words removed. An independent query is an opportunity to find counterevidence. It cannot guarantee contradiction detection.

1. **Opening.** `igar` generates three hypotheses with only the question in view. Search for the question and the three pairs of probes. The opening matches original GAR. `matched-rag` first retrieves five passages for the drafter and reuses the question ranking, as in original iterative RAG. `refine-rag` skips drafting and starts with the top five question matches.
2. **Revision.** Given the question and the current passages, a planner selects up to three useful passages and suggests one or two new hypotheses. It can follow an intermediate entity that no original guess named. Query the corpus again. Preserve selected evidence up to four slots, keep up to the first two question matches if space allows, and prefer new passages before other earlier results. Before filling remaining slots, take the best new fused hit, then allow one fresh direct match per revised subject. A direct match must be the first result of its independent check or support probe, in that order, and contain every indexed subject term in the visible title or body. This gives a second entity a chance when one name dominates the ranking. Save the actual rankings and selected context separately.
3. **Review.** The reader gets the original question and numbered text from the current passages. It cannot see the guesses. It chooses sentence references, gives a short answer or requests another search for a missing link. Return only an answer with in-range references and no outstanding lookup. Copy the displayed evidence directly from the cited sentences. If a reviewer asks for more evidence, prioritize its cited passages in the next search.
4. **Stopping.** Bound the number of passes over evidence. A planning pass counts as one. If the planner cannot find anything new, review the existing context once. After that, an empty context, insufficient evidence, repeated probes, an exhausted search or hitting the cap without a supported answer produces an abstention. A third or later pass can only follow a review that requested more evidence. A user may set a cap from one to five.

The early-stop variant uses the reader immediately in place of the first planner. The one-pass setting uses the same immediate reader. The round limit never enters the prompt. This allows shorter policies to be scored by cutting the actual longer trace before the next search. For a one-pass policy, take the immediate reader from the **early-stop** run. For a two-pass policy, take the first two passes of the **planned** run. No planning pass is repurposed as an answer. Use the measured cumulative time up to the decision when truncating a run. Recheck these prefixes with the same inference code and recorded model responses.

To keep a chain connected, the loop can carry forward one additional passage from an earlier pass. It must mention a proposed multiword subject in its visible body, include at least two other question terms in its title or visible text, and contribute a subject term absent from the question. Choose the one with the most overlapping other question terms, using the first on ties. The model's selected evidence has priority. From pass three onward the reader is reminded to cite the whole path starting with the original subject. An automatically retained passage is never automatically cited.

## Fixed questions

Prepare [the data](../data/README.md) with the pinned scripts. Offsets are zero-based in the prepared evaluation files, after the pilot split. Each question goes into the pipeline as a string. IDs, answer aliases, support labels, chain lengths and the original question-specific shortlists are withheld.

| Trial | Chat model | Source | Offset | Questions | Methods |
|---|---|---|---:|---:|---|
| hotpot | Qwen4 | HotpotQA | 2,250 | 1,500 | RAG, GAR, iterative RAG, iterative GAR, matched RAG, RAG with follow-up |
| early | Qwen4 | Same HotpotQA cases | 2,250 | 1,500 | Iterative GAR and RAG with follow-up, both with early stopping |
| musique | Qwen4 | MuSiQue-Ans | 0 | 600 | First five methods |
| squad | Qwen4 | SQuAD 1.1 | 7,100 | 500 | First five methods |
| withheld | Qwen4 | Earlier missing-source stress test | 0 | 229 | Iterative GAR with previously recorded controls |
| small | Qwen3.5-4B | Subset of the new HotpotQA cases | 2,250 | 750 | First five methods |

The primary sample consists of 1,218 bridge and 282 comparison questions. Exclude the 2,250 HotpotQA questions in previous experiments. Use the first block of 500 SQuAD questions at a multiple of 100 after the earlier sample with distinct normalized questions and no overlap with the previous sample, pilot or date intervention. For this split check, fold case and whitespace. MuSiQue-Ans has 200 questions each requiring two, three or four hops. Pool all 21,100 distinct title and paragraph pairs from 2,417 development questions before retrieval. These are custom search tasks. Do not compare the numbers to official leaderboard scores.

Use a cap of four passes for all loops to measure the effect of deeper search. Also evaluate two- and three-pass prefixes on each trial. This is a ceiling. An accepted answer stops the run immediately.

The 229 previously used missing-source questions are a stress test for abstention. Removing the labeled passage does not rule out another source answering the question. The small model and early stopping reuse questions for paired diagnostics. They add no independent questions to the sample.

## Inference and scoring

Use the pinned Q4_K_M chat models with llama.cpp b13810, loopback HTTP, temperature zero, seed 42, thinking off, prompt caching off and one request at a time. Always make fresh calls for the listed methods. Shuffle their order deterministically per question. Record each call's input and generated token counts. Measure wall time from the start of the pipeline, excluding loading the server and building the shared index. Five final passages do not imply equal compute or equal numbers of passages viewed during the entire run.

Report the [original scoring rules](experiment.md#design) including normalized exact match, best token F1 across aliases, retrieval of all reference passages in the final five, and exact answer with **exactly** the reference passage set cited. Score empty answers as misses except in the missing-source stress test. Passage overlap and verbatim quotes are auditable proxies. Neither metric checks semantic entailment. Keep exact-match disagreements from alias length or wording in the score.

Use 5,000 question-paired bootstrap draws with seed 20261230. Check sensitivity to dependence by resampling connected components of questions that share an annotated source title. Treat secondary intervals, model transfer, slices and ablations as exploratory. Do not pool scores across datasets. Report counterexamples and losses alongside recoveries.

Checkpoints are complete question pairs. On a failed request, resume from the last complete row using the same configuration. Save manifests with input and inference source digests. Keep all scored rows. Verify answer citations, passage selection, stop decisions, prompts' evidence references, scoring and lexical retrieval by replay. Do not use the model to grade itself.

## Development decisions

The field notes, original pilot and first 240 already published HotpotQA rows were available during design. I also used the separate 45-question MuSiQue pilot. No pilot contributes to the new answerable scores. Prototype comparisons sometimes reused an earlier draft or read the same final passages. The scored trials use fresh calls for each listed method.

An immediate reader could answer before discovering a missing reference. That motivated a planning pass as the default and the separate early-stop comparison. When a model-generated quotation differed from the source, I switched to numbered evidence. On the 240 reused contexts the quote reader had 158 exact answers. The two sentence-number readers had 156 and 151. The selected reader had 156, used fewer generated tokens and lets the program copy exact source text. These are development figures. A repeated search phrase in a pilot also motivated per-field length limits on follow-up hypotheses.

On the 45 MuSiQue pilot questions, allowing a direct hit for each revised subject raised complete coverage from 15 to 16 and exact answers from 12 to 13. Exact answers with the exact supporting set fell from 9 to 8. I kept the change because two separate subjects could otherwise compete for a single search ranking. All three outcomes require a fresh test.

The synthetic lighthouse example surfaced a missing citation at the beginning of a three-step chain. Keeping the earlier connecting passage and asking the reader to start from the original subject recovered that citation. With those changes the pilot had 14 exact answers and 8 with exactly the reference sources. The lighthouse example is a development fixture and is excluded from scoring.

## Related work

Other systems interleave language generation and search. [IRCoT](https://aclanthology.org/2023.acl-long.557/) uses reasoning steps to guide multi-step retrieval. [Iter-RetGen](https://aclanthology.org/2023.findings-emnlp.620/) feeds earlier responses into retrieval. [FLARE](https://aclanthology.org/2023.emnlp-main.495/) uses predicted upcoming sentences to decide what to retrieve. This study tests a specific combination of competing guesses, independent checks, preservation of selected evidence and a reader that sees only the current sources. Its baselines are local controls for that design.
