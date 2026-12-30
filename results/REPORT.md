# Where generating first helped

On 1,500 multi-document questions, **GAR returned 154 more exact answers than one-pass RAG**. It found both supporting articles much more often. The strongest result came from letting the model read a first set of passages before planning its follow-up searches.

[Explore the measured answers and sources](index.html) · [Read the experiment design](../docs/experiment.md) · [Reproduce the run](../README.md)

**Practical takeaway.** For questions that need a missing link between two sources, try generating search terms and giving the reader just the resulting passages (`--method blind`). If accuracy matters more than latency, try `--method iterative`. For simple lookups where search already finds the right passage, start with `--method rag`.

## HotpotQA with 66,581 pooled articles

Every method answered the same questions with local Qwen4-35B-A3B Q4_K_M. One-pass RAG received the first five BM25 results. GAR protected two of those results and used up to three other slots for evidence about its hypotheses. Wide RAG read ten passages. Iterative RAG had two model calls like GAR, but the drafter read the original five passages. The blind reader received GAR's five passages without seeing the guesses.

| Method | Exact | Token F1 | All sources found | Exact + exact citations | Mean time | Mean chat tokens |
|---|---:|---:|---:|---:|---:|---:|
| RAG | 39.7% | 49.2% | 49.5% | 28.3% | 0.78 s | 843 |
| Wide RAG | 45.4% | 56.1% | 62.9% | 35.0% | 1.16 s | 1,535 |
| **GAR** | **50.0%** | **61.5%** | **72.7%** | **39.4%** | **4.09 s** | **1,542** |
| GAR search + blind reader | 51.0% | 62.7% | 72.7% | 41.3% | 2.94 s | 1,264 |
| Iterative RAG | 59.7% | 73.3% | 89.9% | 48.4% | 4.28 s | 2,162 |

GAR scored 750 exact answers against RAG’s 596. It won 215 pairs, lost 61, and tied 1,224. The **10.3 percentage point gain** has a paired 95% bootstrap interval of **+8.1 to +12.4 points**. Compared with wide RAG, GAR gained 4.6 points at nearly equal total token volume. It still took 3.5 times as long because it generated more tokens. Compared with iterative RAG, GAR lost 9.7 points at similar latency.

GAR also attempted more answers. Its 185 fewer abstentions came with 154 more exact matches and 31 more non-matching answers. Of the answers actually given, 65.6% matched for GAR and 62.2% for RAG. An exact-match miss can be a correct paraphrase.

### The main gain came from finding missing sources

| Methods retrieving every labeled source | Questions | RAG exact | GAR exact | Net exact answers |
|---|---:|---:|---:|---:|
| Both | 704 | 463 | 453 | −10 |
| GAR only | 387 | 77 | 240 | +163 |
| RAG only | 38 | 22 | 9 | −13 |
| Neither | 371 | 34 | 48 | +14 |

These groups describe observed outcomes. They do not assign a cause to each prediction. Among GAR's 215 wins, 175 also cited exactly the labeled source set.

The search replay used the same saved proposals and ranked lists, changing only which probes contributed. The original question alone retrieved all required documents for 49.5% of questions. Reranking by title cues alone reached 63.3%. A single generated hypothesis with both probes reached 60.3%. Three support probes reached 66.3%. Adding the independent checks raised this to **72.7%**. These percentages measure retrieval only.

### The first answer was often disposable

The first proposal matched the reference on 364 questions. GAR fixed 426 initial misses but lost 40 initial matches. On **317 questions**, its final answer was correct even though none of its guesses had matched.

Withholding the guesses from the final reader saved 1.15 seconds on average. The exact-match difference between full GAR and the blind reader was −1.0 point, with a paired 95% interval from −2.4 to +0.4. The data do not establish an accuracy benefit from showing the reader the guesses.

The model sometimes disagreed with itself. On 125 questions, at least one guess labeled contradicted matched the final answer after normalization. On 88 of those, the final answer matched the dataset reference. The report flags these disagreements. Inspect the sources before treating a verdict as reliable.

### Three questions to inspect

- [A wrong guess supplies a useful name](index.html#hotpot/5ab2342a5542993be8fa98c3). The question asks about the area of the community around a school. None of the guesses gives the right acreage, but a probe names Summerlin. The article moves from rank 15 to rank 3. GAR and the blind reader recover **22,500 acres** and cite both articles. Neither ordinary nor wide RAG answers. Expand “Same question with spacing cleaned up” to see how easily this success disappeared.
- [All three guesses miss](index.html#hotpot/5ae53de455429908b6326599). Three proposed rivers are wrong. The second source, Brodhead Creek, moves from rank 7 to rank 4. GAR answers **Delaware River**. Wide RAG also succeeds, which shows that a larger context can recover some of the same cases.
- [The search loses the connecting article](index.html#hotpot/5a7e05ba5542995f4f402392). GAR pursues game-show guesses and drops the source connecting the host to the Irish show. It abstains. Ordinary RAG retains the link and answers **The Late Late Show**.

[HotpotQA scores](hotpot/scores.csv) · [Paired intervals and diagnostics](hotpot/summary.json) · [Complete prediction traces](hotpot/predictions.jsonl.gz)

## SQuAD with 2,067 pooled passages

Here, ordinary retrieval already found the labeled passage in 472 of 500 cases. Switching to GAR recovered nine passages and lost nine others. One-pass RAG and GAR had **identical 94.4% retrieval coverage**. GAR abstained 51 times and one-pass RAG abstained 30 times.

| Method | Exact | Token F1 | All sources found | Exact + exact citations | Mean time |
|---|---:|---:|---:|---:|---:|
| RAG | 72.0% | 84.1% | 94.4% | 65.8% | 0.91 s |
| Wide RAG | 73.2% | 85.3% | 96.0% | 67.2% | 1.40 s |
| GAR | 68.8% | 79.5% | 94.4% | 59.8% | 4.08 s |
| GAR search + blind reader | 71.6% | 84.0% | 94.4% | 64.4% | 2.99 s |
| Iterative RAG | 72.8% | 83.5% | 96.2% | 64.2% | 4.47 s |

GAR won 23 pairs and lost 39, a **3.2-point observed deficit**. The paired bootstrap interval was −6.4 to −0.2 points, but the exact two-sided McNemar test gave p = 0.056. Resampling by article instead of by question gave an interval from −6.25 points to zero. With just 48 source articles, the safest conclusion is that this test showed no advantage to generating first.

As a sensitivity check, keeping HotpotQA questions that shared any labeled article together yielded a 95% interval of +8.2 to +12.3 points for GAR’s exact-match gain. The multi-document finding was stable under both approaches.

[SQuAD scores](squad/scores.csv) · [Paired comparisons](squad/summary.json) · [Article-level sensitivity](squad/sensitivity.json) · [HotpotQA sensitivity](hotpot/sensitivity.json)

## Did the reader follow evidence that contradicted its first guess?

In a separate test, both readers saw the same single relevant paragraph for each of 80 year questions. I either kept the date, changed it by 7 or 13 years, or replaced it with a placeholder. GAR saw the same three initial guesses each time. The edited years are fictional. This measures how the readers used a supplied passage, independently of search.

| Reader | Original year correct | Edited year followed | Old year repeated after edit | Abstained after edit | Abstained with year hidden |
|---|---:|---:|---:|---:|---:|
| RAG | 79/80 | 74/80 | 1/80 | 5/80 | 80/80 |
| GAR | 77/80 | 68/80 | 1/80 | 11/80 | 79/80 |

GAR followed the edit in 19 of the 22 cases where its first guess had matched the original year. The ordinary reader did so in 20. Each repeated an old year once, on different questions. When the year was hidden, GAR copied the placeholder once. Neither reader supplied the missing year from memory in that condition.

The observed difference in following edits was mostly extra GAR abstentions. There were just ten discordant pairs, two favoring GAR and eight favoring RAG, with a two-sided exact p of 0.109. This small, highly selected test supplies no evidence that showing the guesses improved adherence.

[Inspect the edits](index.html#intervention) · [Counts](intervention/summary.json) · [All reader responses](intervention/predictions.jsonl)

## Testing on 750 fresh HotpotQA questions

On a separate sample, GAR returned **381** exact answers and RAG returned **314**. The increase was **8.9 percentage points**, with a 95% paired interval from +6.0 to +12.0. GAR alone succeeded on 101 questions. RAG alone succeeded on 34. GAR found both sources on 550 questions compared with RAG’s 377. On the stricter exact-answer-and-citations score, GAR reached 40.7% versus 29.1%.

The most consistent gains were on **bridge questions**, where one article points to the second entity needed to answer. GAR gained 112 exact answers on 1,204 primary bridge questions (+9.3 points) and 57 on 595 fresh ones (+9.6 points). For questions comparing two entities, the corresponding gains were 42 on 296 (+14.2 points) and 10 on 155 (+6.5 points). The smaller comparison groups make the size of that effect less certain.

[Explore the replication](index.html#repeat) · [Scores](repeat/scores.csv) · [Intervals](repeat/summary.json)

### Can we save time by only retrying unanswered questions?

Keep RAG’s answer if it provides one. When it abstains, start a new GAR attempt from the question alone. I chose this rule after looking at the primary sample and fixed it before the 750-question replication.

| Sample | RAG abstentions | Extra exact | Extra non-matches | Still blank | Retry exact | Estimated mean | Estimated p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary HotpotQA | 542 | 173 | 91 | 278 | 51.3% | 2.24 s | 5.14 s |
| Fresh HotpotQA | 252 | 84 | 47 | 121 | 53.1% | 2.12 s | 5.10 s |
| SQuAD | 30 | 4 | 0 | 26 | 72.8% | 1.13 s | 3.99 s |

This is a replay of the actual decisions, adding both measured times whenever the second attempt is needed. On the fresh sample the mean was 48% below running GAR every time, but the slowest 5% took at least 5.10 seconds, compared with 4.63 for GAR. Keeping a non-empty RAG answer saved 34 exact answers that GAR would have lost and missed 17 that GAR would have supplied.

All these questions have reference answers. Replacing a blank cannot lower overall exact match on this task. The 47 additional non-matches on the fresh sample matter if an unsupported answer is worse than declining. Use `--method retry` to run the policy locally.

## Does a stronger search engine change the result?

The following comparisons reuse the **same 750 questions**. Each row gives the same search engine and final passage budget to both methods.

| Search | Passages | RAG exact | GAR exact | Gain in points (95% interval) | All sources, RAG → GAR | Mean seconds, RAG → GAR |
|---|---:|---:|---:|---:|---:|---:|
| [BM25](repeat/summary.json) | 5 | 41.9% | 50.8% | +8.9 (+6.0 to +12.0) | 50.3% → 73.3% | 0.77 → 4.07 |
| [BM25 with title links](links/summary.json) | 5 | 47.5% | 52.3% | +4.8 (+2.3 to +7.5) | 67.7% → 74.5% | 0.80 → 4.10 |
| [Hybrid BM25 and embeddings](hybrid5/summary.json) | 5 | 45.5% | 51.3% | +5.9 (+3.2 to +8.7) | 58.9% → 76.7% | 0.79 → 4.14 |
| [Hybrid BM25 and embeddings](hybrid10/summary.json) | 10 | 50.4% | 53.2% | +2.8 (+0.3 to +5.3) | 70.0% → 81.9% | 1.22 → 4.58 |

Following literal article titles in the first few matches improved RAG by 5.6 points. GAR's improvement was 1.5 points. GAR still won 68 pairs and lost 32. Its lead shrank by 4.1 points, with a paired 95% interval for the change from −7.5 to −0.9. The three drafts were identical between these two runs on all 750 questions. A cheap way to follow article references recovered some of the same evidence as generation.

Adding [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) cosine search to BM25 also narrowed the lead. At five passages, GAR won 79 pairs and lost 35. Exact match with the complete citation set rose from 33.2% to 40.3%. The one-time build of the 66,581 × 1,024 vector matrix took about 14 minutes and added 260 MiB on disk. The table includes per-question embedding time and excludes that initial build. Gains are calculated before rounding.

At ten passages, GAR kept all of the original five matches on every question. The drafts and the seven search lists were identical to the five-passage hybrid run. Doubling the budget raised RAG's exact-match rate by 4.9 points and GAR's by 1.9. At ten, GAR scored 55 unique wins and 34 losses. Its advantage on exact answers **with the exact labeled citations** was 2.4 points, with an interval of −0.5 to +5.3. Interpret the smaller differences cautiously given the number of exploratory comparisons.

[Paired changes between settings](contrasts.json)

## When the original passages are gone

The original SQuAD answer strings for 229 questions appeared in only one paragraph each. I removed all 218 of those paragraphs from a copy of the shared index and ran the five methods again over the remaining 1,849. None of the methods reproduced a removed reference exactly.

| Method | Answered before | Answered after | Abstained after |
|---|---:|---:|---:|
| RAG | 213 | 32 | 86.0% |
| Wide RAG | 220 | 39 | 83.0% |
| GAR | 204 | 27 | 88.2% |
| GAR search + blind reader | 215 | 39 | 83.0% |
| Iterative RAG | 216 | 36 | 84.3% |
| RAG with GAR retry, replayed | 216 | 40 | 82.5% |

GAR abstained in 13 cases where RAG answered. RAG abstained in eight cases where GAR answered. The net gap was **+2.2 points** with a paired interval of −1.7 to +6.1 and exact p = 0.38. There is no clear difference in abstention between those two methods here. Retrying added eight responses after the supporting paragraphs were gone.

Some responses still had textual support. In [the water pump example](index.html#withheld/57115b2850c2381900b54a82), both readers found a passage explicitly describing Newcomen’s engine as an improvement over Savery’s pump. The removed paragraph names another inventor. A different error is visible in [the X-ray question](index.html#withheld/56e08d32231d4119001ac2af). RAG supplied a name for the rays themselves when the question asked for the imaging process. GAR abstained. These counts measure willingness to answer. They cannot measure a hallucination rate on their own.

[Before-and-after counts](withheld/comparison.json) · [Paired intervals](withheld/summary.json) · [Missing-source examples](index.html#withheld)

## Does the order of the verifier's decisions matter?

The original reader labels the guesses and then answers. In a separate replay I changed only the required JSON output order, putting the answer and citations first. I gave the reader exactly the same question, passages, guesses and prompt. These rows were already used for the primary analysis, so this is exploratory.

| Dataset | Original exact | Answer first | Change (95% interval) | Exact + citations, original → first | Conflicts, original → first |
|---|---:|---:|---:|---:|---:|
| [HotpotQA](order/hotpot/summary.json) | 50.0% | 52.2% | +2.2 (+1.0 to +3.4) | 39.4% → 40.6% | 125 → 130 |
| [SQuAD](order/squad/summary.json) | 68.8% | 68.6% | −0.2 (−2.4 to +2.0) | 59.8% → 59.0% | 11 → 12 |

On HotpotQA, answering first produced 33 more exact answers and 38 more non-matches by reducing abstentions from 357 to 286. It did not resolve the model's tendency to contradict its own verdicts. In [the Irish TV example](index.html#hotpot/5a7e05ba5542995f4f402392), it now gave the exact answer but still lacked the connecting article and cited only Gay Byrne. Expand “Same passages with the answer written first” to compare them.

On SQuAD the change cost one exact answer across 500 pairs. There were 15 wins and 16 losses.

Of 1,393 original HotpotQA guesses judged supported, just 536 matched a reference after normalization. With the answer first, 583 of 1,317 matched. Different phrasing and multiple valid answers can lower that fraction. It is a warning against using the model’s verdict as a fact check. The alternative is available locally with `--answer-first`.

## Does GAR work with a 3 GB model?

The smaller [Qwen3.5-4B](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) installation used the same five conditions. Its HotpotQA run shares the 750 replication questions. The SQuAD questions match the primary run. In both datasets, the opening RAG passages are fixed independently of the chat model.

| Dataset | One-pass RAG | Wide RAG | GAR | GAR search + blind reader | Iterative RAG |
|---|---:|---:|---:|---:|---:|
| [HotpotQA](small/summary.json) | 40.7% | 44.8% | 41.9% | 46.3% | 51.6% |
| [SQuAD](small_squad/summary.json) | 73.6% | 73.8% | 65.6% | 74.2% | 65.4% |

On HotpotQA, full GAR recovered both articles more often (63.3% versus 50.3%) and improved the strict answer-plus-citations score from 15.1% to 19.1%. The exact-answer gain was only **1.2 points**, with a 95% interval from −1.7 to +4.1. GAR won 69 pairs and lost 60. The estimated gain was 7.7 points smaller than Qwen4's on the identical questions.

The smaller blind reader improved on ordinary RAG by **5.6 points** (+3.3 to +7.9) and on full GAR by **4.4 points** (+2.0 to +6.9). Its mean time was 2.16 s, compared with 0.49 s for RAG and 2.68 s for full GAR. Using the hypotheses for search only worked better here than asking the same reader to judge them.

On SQuAD the smaller full GAR lost **8.0 points** against one-pass RAG (−11.6 to −4.4). Its blind reader scored 0.6 points above one-pass RAG (−1.4 to +2.6). Here the ordinary reader was the safer choice for latency, with no clear gain from generation before retrieval.

**Scoring check.** Two SQuAD questions include a bare period among their accepted answers. In [one of these cases](index.html#small_squad/57340d124776f419006617bf), the small GAR abstained. Normalizing a period to an empty string and crediting the blank would give 65.8%. I kept the predeclared rule that every abstention on an answerable question scores zero, yielding 65.6%. This was the sole exact-match discrepancy when comparing 22,250 ordinary predictions with the standalone normalization check. Token F1 matched throughout.

## Can GAR improve an existing RAG reader?

**Yes, on these multi-document questions.** I gave each reader three different sets of five passages for each of the same 750 questions. In every case, it saw the ordinary RAG prompt and no guesses. The columns change only which passages the search returned and their order. Each cell reports exact answers.

| Reader | Question alone | GAR search by Qwen4 | GAR search by Qwen3.5-4B |
|---|---:|---:|---:|
| [Qwen4](cross/qwen4/summary.json) | 41.9% (314) | **52.5% (394)** | 48.4% (363) |
| [Qwen3.5-4B](cross/small/summary.json) | 40.7% (305) | **48.8% (366)** | 46.3% (347) |

With Qwen4 as the reader, switching to Qwen4's GAR search gained **10.7 points** (95% paired interval +8.0 to +13.3). The same search gained **8.1 points** (+5.3 to +10.9) with the smaller reader. On the stricter measure requiring both an exact answer and the exact citation set, Qwen4's GAR search raised the score from 29.1% to 41.6% for Qwen4 and from 15.1% to 21.6% for the smaller reader.

The smaller model's searches also helped both readers. Qwen4 gained **6.5 points** (+3.9 to +9.2) and the smaller reader gained **5.6 points** (+3.3 to +7.9). This makes the search step useful on its own. The Python function `gar.retrieve` returns the ranked documents for an existing reader.

Both readers exactly reproduced all 750 original RAG answers and citations. The compact reader also reproduced all 750 earlier blind-reader outputs. One compact request timed out while the Mac slept. I resumed at the unfinished question and scored only complete rows. The readers ran sequentially with saved passage sets under different power conditions, so this test does not estimate the latency of running two models together.

## Can two spaces change an answer?

I changed **only whitespace** in 193 primary HotpotQA questions. I trimmed the ends, collapsed repeated whitespace and removed spaces before punctuation. The ordinary search produced the identical ranked list every time. At least one field in GAR's three drafts changed on 189 questions. The final passage order or membership changed on 134. On 113, a different set of documents reached the reader.

| Method | Answers changed | Exact before | Exact after | Gained | Lost | Full sample after |
|---|---:|---:|---:|---:|---:|---:|
| RAG | 17 | 65 | 61 | 0 | 4 | 39.5% |
| GAR | 32 | 92 | 92 | 9 | 9 | 50.0% |
| GAR search + blind reader | 28 | 95 | 96 | 10 | 9 | 51.1% |

The first five numeric columns count cases among the 193 edited questions. Changes in answer text use the same normalization as exact match. The final column keeps the original 1,307 unedited predictions. Over all 1,500 questions the gain was **10.5 points** (+8.3 to +12.7). GAR's total score held steady, even as nine fresh successes displaced nine earlier ones.

In [the Summerlin case](index.html#hotpot/5ab2342a5542993be8fa98c3) I removed a leading space and a space before the question mark. GAR lost Summerlin and abstained. The blind reader gave **107 acres** from another school's campus. This failure prompted the test. For a deployment, include real variations of each important question when evaluating consistency.

[Paired counts and intervals](spacing/comparison.json) · [Edited responses and queries](spacing/predictions.jsonl.gz)

## Scope and limitations

- These are custom retrieval experiments with pooled validation contexts from [HotpotQA](https://hotpotqa.github.io/) and [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/). They are not leaderboard scores. A web-scale corpus or private collection may behave differently. Both models may have seen public QA material during training.
- The reader receives up to 2,400 characters per passage. Complete coverage means all annotated documents appear in the reader’s context. Matching their IDs does not guarantee that each required sentence is visible or that every claim is supported.
- Exact match rewards concise reference wording. Token F1 gives partial credit. Neither measure independently settles whether a paraphrase is correct. The intervention and missing-source checks also do not establish a general rate of hallucinations.
- The primary comparison was specified before scoring. The title links, hybrid settings, retry policy, compact model, reader and spacing experiments are follow-ups. They share questions. Their individual intervals are exploratory, with no adjustment for multiple tests.
- The reported times are means on an Apple M5 Max with 128 GiB of unified memory, using local llama.cpp b13810 with one request at a time. They include query-time retrieval and model calls. They exclude startup, building the index and loading weights. Both generators use Q4_K_M quantization. The roughly 33 GB Qwen4 model activates about 3B parameters per token. The compact model uses a roughly 3 GB weight file.
