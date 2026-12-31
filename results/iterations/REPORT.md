# Does iterative GAR give better answers?

**Yes on the main two-source test.** Qwen4 gave **970 exact answers out of 1,500** with iterative GAR, up from **751** with one-pass GAR. It also beat the two-call iterative RAG from the original study by 78 answers. The largest gains came when the loop found a missing passage.

**The first guesses were optional on this task.** Starting the same loop with just the question search yielded 968 exact answers and saved 2.10 seconds per question. Showing search results to the drafter gave 978. Neither comparison establishes an advantage for generating before search. For similar work on this machine, I would start with `--method refine-rag`.

![HotpotQA exact answers, exact answers with matching sources, and mean latency](comparison.svg)

[Download the offline explorer](https://raw.githubusercontent.com/simonsickle/GAR/main/results/iterations/index.html) · [Design fixed before scoring](../../docs/iterations.md) · [Data and credits](../../data/README.md) · [Scores](hotpot/scores.csv) · [Paired estimates](hotpot/summary.json) · [Diagnostics](hotpot/diagnostics.json) · [Raw predictions](hotpot/predictions.jsonl.gz)

## A fair test of another search

Every method answered the same 1,500 HotpotQA questions with the same quantized Qwen4-35B-A3B model. We held these questions out of the first study and development, then searched a pool of 66,581 passages. All methods used the same BM25 index and five final passage slots. The model never received the answer key or a question-specific reading list. Extra model calls and searches counted toward elapsed time.

Iterative GAR proposes three possible answers **before search**, as GAR does. For each guess it looks for supporting evidence and also searches with the proposed answer terms removed. The planner can then keep a useful source, change the hypothesis, and request a new search. A reader that cannot see the guesses answers from numbered sentences or asks for another missing link. Accepted answers have exact source excerpts. A request that still lacks evidence at the limit ends in an abstention.

Two controls use the same refinement loop. **Matched RAG** lets the drafter see five passages before it makes its three guesses. **RAG with follow-up** skips those guesses entirely. Its planner can still generate hypotheses from the first search. **Iterative RAG** is the earlier retrieval-first system with a drafter and a verifier.

## The primary comparison

The prespecified test was iterative GAR against GAR on normalized exact match. **261** misses became exact answers and **42** exact answers were lost. The other **1,197** kept the same score. The net change was **+14.6 percentage points** with a 95% paired bootstrap interval of **+12.5 to +16.8**. The two-sided exact McNemar test gives *p* = 8.76 × 10⁻⁴⁰.

| Compared with | Iterative GAR wins | Losses | Net exact answers | Difference in points | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| One-pass RAG | 393 | 32 | +361 | +24.1 | +21.7 to +26.4 |
| One-pass GAR | 261 | 42 | +219 | +14.6 | +12.5 to +16.8 |
| Iterative RAG | 132 | 54 | +78 | +5.2 | +3.5 to +6.9 |
| RAG with follow-up | 40 | 38 | +2 | +0.1 | −1.0 to +1.3 |
| Matched RAG | 26 | 34 | −8 | −0.5 | −1.5 to +0.5 |

The bottom two intervals include zero. That leaves room for small effects in either direction. The two systems with 970 and 968 exact answers disagreed on exactness 78 times. Similar aggregate scores can hide different failures.

Resampling questions in 1,461 groups connected by shared reference titles gave a primary interval of **+12.5 to +16.9** points. Most titles occurred in just one question. Both approaches used 5,000 paired draws. The primary test was specified in advance. All other estimates, including the breakdowns below, are exploratory.

## What improved, and what got worse?

| Method | Exact | Token F1 | Found both sources | Exact + citations | Other answer | Blank |
|---|---:|---:|---:|---:|---:|---:|
| One-pass RAG | 609 | 50.6% | 50.1% | 444 | 365 | 526 |
| One-pass GAR | 751 | 62.4% | 72.9% | 596 | 406 | 343 |
| Iterative RAG | 892 | 73.3% | 88.9% | 739 | 455 | 153 |
| RAG with follow-up | 968 | 78.7% | 92.2% | 828 | 483 | 49 |
| Matched RAG | 978 | 79.4% | 93.2% | 845 | 475 | 47 |
| **Iterative GAR** | **970** | **79.1%** | **92.9%** | **834** | **475** | **55** |

“Exact + citations” requires the exact answer and exactly the reference passage set cited. It rose from **39.7% to 55.6%** against GAR, a gain of 15.9 points (95% interval 13.5 to 18.3). This is a check on passage selection. The text may still fail to support the answer.

**Abstentions fell sharply.** Of 261 new exact answers, 194 replaced blanks and 67 replaced nonmatching answers. Iterative GAR also produced **69 more nonmatching answers** overall than GAR. Among attempted answers, exact match rose from 64.9% to 67.1%. The extra nonmatching answers matter if errors are costlier than a refusal. Some misses are partial answers or alternative wording. Token F1 captures partial overlap.

On the 1,218 questions that required following a link, GAR went from 46.1% to 63.0% with iteration. On 282 comparison questions it went from 67.0% to 72.0%.

## What did the first three guesses add?

We ran the same 1,500 questions again with the reader allowed to answer immediately. That lets us compare **the same reader** under three policies, each with and without initial guesses. Each cell shows exact matches and mean seconds per question.

| Policy | Question search first | Three guesses first | Effect of guesses | Paired 95% interval |
|---|---:|---:|---:|---:|
| Stop after the first reading | 633 · 42.2% · 1.14 s | 797 · 53.1% · 3.20 s | +10.9 points | +8.9 to +12.9 |
| Search again only if the reader asks | 899 · 59.9% · 1.51 s | 929 · 61.9% · 3.41 s | +2.0 points | +0.5 to +3.5 |
| Plan a follow-up before answering | 968 · 64.5% · 2.67 s | 970 · 64.7% · 4.78 s | +0.1 points | −1.0 to +1.3 |

**Guessing helped most when there was only one chance to retrieve.** Compared with a single round, planning a follow-up reduced the estimated advantage of drafting by **10.8 points** (95% interval 8.6 to 13.0). A plausible explanation is that a second search lets the model discover the intermediate name directly in a passage. The next section shows how often evidence actually changed.

The original GAR verifier and the new reader differ. Keeping GAR's opening retrieval and swapping in the new reader for one pass improved exact match by 3.1 points (46 answers). Refinement with that reader added another 11.5 points (173 answers, 95% interval 9.7 to 13.4 points). So the original gain of 219 includes both changes. This comparison uses the same initial queries and results on all 1,500 questions.

**If speed matters**, `--method refine-rag --early-stop` averaged 1.33 model calls and 50 generated tokens. It came within seven exact answers of the older iterative RAG while using 1.51 seconds instead of 4.20. It gave 688 exact answers with exactly the reference citations, below the older system's 739. For evidence-sensitive work, planning the follow-up was worthwhile here.

[Immediate reader traces](early/predictions.jsonl.gz) · [Decisions at each round limit](early/diagnostics.json) · [Paired comparisons and interaction](analysis.json)

The first row truncates each early-stop run just before any follow-up search. Only a blank can proceed to another pass under that policy. The planned runs in the third row start with a different decision and can change what the immediate reader would have answered. Their initial search rankings matched the early-stop runs. Timings for shorter policies use cumulative time up to their last decision.

## When more evidence helped

The three initial guesses, opening queries, rankings and first five passages were identical for GAR and iterative GAR on **every question**, even though the model ran separately for each method. The following breakdown groups questions by whether each method's final five included both reference passages.

| Complete evidence in the final five | Questions | GAR exact | Iterative GAR exact | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Only iterative GAR | 308 | 38 | 218 | 180 | 0 |
| Only GAR | 9 | 6 | 6 | 0 | 0 |
| Both | 1,085 | 690 | 724 | 73 | 39 |
| Neither | 98 | 17 | 22 | 8 | 3 |

**180 of the 219 net extra exact answers** occurred where only iterative GAR retrieved both sources. These groups are defined by the observed outputs. They describe where things changed, and cannot separate the effects of the new reader and the new search.

On **967** questions none of the three guesses matched the answer key. Iterative GAR recovered **503** exact answers from those cases, **445** with exactly the reference passages cited. Conversely, it lost **28** of the **384** initially exact first guesses. A draft can be useful, misleading or dispensable.

## Time and stopping

| Method | Model calls | Distinct passages seen | Input tokens | Output tokens | Mean seconds | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|
| One-pass RAG | 1.00 | 5.00 | 832 | 19 | 0.75 | 0.97 |
| One-pass GAR | 2.00 | 5.00 | 1,298 | 254 | 4.00 | 4.68 |
| Iterative RAG | 2.00 | 6.72 | 1,935 | 245 | 4.20 | 4.97 |
| RAG with follow-up | 2.05 | 6.88 | 2,008 | 114 | 2.67 | 3.73 |
| Matched RAG | 3.04 | 7.56 | 2,902 | 253 | 4.93 | 6.21 |
| **Iterative GAR** | **3.05** | **6.54** | **2,274** | **265** | **4.78** | **6.00** |

Values are per question on an Apple M5 Max. Mean times exclude model loading and indexing. Method order was shuffled within each question. The reader saw at most five passages at a time, each limited to the first 2,400 characters of the body. An iterative system can read more than five distinct passages over the whole run.

**Most of the work finished in two passes.** The planner searched and a reader reviewed the result. Of the 1,500 questions, 63 reached a third pass and 17 reached a fourth. A two-pass cap gave 950 exact answers in 4.71 seconds on average. A three-pass cap gave 968 in 4.76 seconds. The full run gave 970 in 4.78 seconds. The last two passes recovered 20 exact answers and produced 9 more nonmatching answers. These are shorter replays of the recorded decisions. Once the reader accepts an answer, it stops.

## Longer questions on MuSiQue

**Iterative GAR recovered 132 misses and lost 15 exact answers** relative to GAR on 600 MuSiQue-Ans questions. That raised exact match from **14.0% to 33.5%**. The paired 95% interval for the gain was **15.8 to 23.2 points**. These questions reuse some evidence. Resampling the 198 groups connected by a shared reference title gave an interval of **15.4 to 23.9 points**. The largest group contained 31 questions.

Each method searched the same 21,100 paragraphs. Each row below counts answers to the same 600 questions. Matched RAG answered 12 more correctly than iterative GAR. The difference for iterative GAR was −2.0 points, with a paired interval from −5.0 to +1.0.

| Method | Exact | Token F1 | Exact + citations | Other answer | Blank | Mean time |
|---|---:|---:|---:|---:|---:|---:|
| One-pass RAG | 62 | 12.5% | 29 | 59 | 479 | 0.74 s |
| One-pass GAR | 84 | 17.1% | 42 | 78 | 438 | 3.94 s |
| Iterative RAG | 146 | 28.2% | 81 | 99 | 355 | 4.16 s |
| Matched RAG | 213 | 44.0% | 115 | 189 | 198 | 6.20 s |
| **Iterative GAR** | **201** | **42.5%** | **105** | **189** | **210** | **6.16 s** |

**Another search was most useful here.** Ending iterative GAR after the second pass would have yielded 166 exact answers. The third added 25 and the fourth added 10, at a combined cost of 0.98 seconds per question. Those last two passes also added 33 nonmatching answers. Overall, moving from GAR to iterative GAR produced almost as many additional nonmatching answers (111) as additional exact answers (117).

### Where the evidence went

For each group, we checked whether **all** supporting paragraphs appeared in the combined top 20 from each individual search, in any of the contexts the model saw over time, and in the last five displayed together. Each count is out of 200. The first column can include many passages per question. It uses the answer key after inference to diagnose retrieval.

| Steps | All in raw search results | All shown across passes | All in last five | Exact answer | Exact + citations |
|---|---:|---:|---:|---:|---:|
| Two | 192 | 151 | 147 | 100 | 75 |
| Three | 168 | 71 | 65 | 60 | 26 |
| Four | 111 | 12 | 8 | 41 | 4 |

The four-step results expose a bottleneck. On **99 questions** the searches surfaced all four paragraphs but the model never saw the full set, even across multiple passes. It could also produce an exact answer from incomplete evidence. Only **4 of 41** exact answers included exactly the four reference paragraphs. That motivates a [separate test of generating intermediate claims](../../docs/chains.md) and allocating retrieval slots to each missing link.

[MuSiQue scores](musique/scores.csv) · [Paired estimates](musique/summary.json) · [Stage counts](musique/diagnostics.json) · [Saved predictions](musique/predictions.jsonl.gz)

## Three cases to inspect

The links below open individual predictions in the local copy of this report. On GitHub, download the explorer, open it in a recent browser and search for the case ID. The HTML includes the results, excerpts and search history.

**Following the right name.** For a question about Tom Shearn's team, the drafts pointed to Wigan Warriors, Salford Red Devils and London Broncos. The first search still found Shearn's record. The planner picked out Louisville Bats and searched for its former name. The second passage supplied **Louisville RiverBats**. Both one-pass methods abstained. RAG with follow-up solved it too. [Case `5a87ee7b55429938390d3eb6`](index.html#hotpot/5a87ee7b55429938390d3eb6/gar/em).

**Recovering on the third pass.** A question about Susan B. Landau asked which actor's last film released during his lifetime was a sports comedy she produced. The first guesses were three other movies. A second lookup still pursued the wrong movie, but the model kept Landau's filmography and searched again. It found *Cool Runnings* and answered **John Candy** with both references. [Case `5ae80d25554299540e5a5709`](index.html#hotpot/5ae80d25554299540e5a5709/gar/em).

**Citing the right passages and getting the answer wrong.** For a band membership comparison, the selected lines describe DC Talk as a trio and list four members for Manchester Orchestra. One-pass GAR chose Manchester Orchestra. Iterative GAR cited both lines and incorrectly chose DC Talk. Even exact quotes from both reference passages cannot guarantee a valid conclusion. [Case `5ae151985542990adbacf74d`](index.html#hotpot/5ae151985542990adbacf74d/gar/em).

## Verification and scope

The main comparison has 9,000 answers or abstentions and 19,725 local model calls. The token counts match the local server log, which recorded no truncated prompts. Every lexical search, source selection and stopping decision was replayed from the inputs and saved model outputs. Shorter policies were checked against the same code. To repeat the primary audit after [preparing the inputs](../../README.md#run-the-iterative-benchmark), run the following from the project root.

```sh
.venv/bin/python -m scripts.iteration_results --raw results/iterations \
    --out .cache/primary-replay --trials hotpot --full
```

Public validation questions may have appeared in model training. The pooled search task, selected passages and normalization differ from official leaderboard settings. These findings describe this model, corpus, prompts and search budget. A different reader, retrieval engine or tolerance for missing answers could change the best choice.
