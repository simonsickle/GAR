# Evaluation plan

Written before inspecting evaluation outcomes. Pilot rows are for engineering and excluded from scoring.

**Question.** For a fixed small local inference budget, does forming falsifiable hypotheses before searching help recover missing evidence and improve answers? Could a gain instead be explained by more context, or by an additional inference pass?

## Design

- Primary task is multi-document QA on the [HotpotQA distractor validation split](https://huggingface.co/datasets/hotpotqa/hotpot_qa). Pool **all** contexts and keep one paragraph per article title, preferring longer versions, breaking ties lexicographically. The reader never gets the benchmark's per-question shortlist. This is a new retrieval task, not the official distractor or full-Wikipedia leaderboard.
- Secondary task is [SQuAD 1.1 validation](https://huggingface.co/datasets/rajpurkar/squad), with all unique paragraphs pooled. These questions are usually answerable from one source. Do not pool scores across the tasks.
- Sort by question ID, shuffle with a private Python RNG seeded with 20261230, reserve the first 40 from each dataset for pilot runs. Use consecutive prefixes of the remaining rows, no exclusions based on retrieval or answer. All methods see identical questions. Only the scorer receives the labels.
- Run pinned Qwen4-35B-A3B Q4_K_M on a Mac via llama.cpp b13810. Use greedy decoding, thinking disabled, prompt reuse disabled and one request at a time. Give each method the same corpus, tokenizer, BM25 weights, reader instructions, context truncation of 2,400 characters per passage and five final slots. Log per-call prompt and completion tokens and end-to-end wall time. Exclude model loading and index construction.
- Primary comparison is GAR vs one-pass RAG on normalized exact match. Secondary metrics are answer token F1, coverage of every labeled document in the final five, and exact answer with exactly the labeled document set cited. Report paired 95% percentile bootstrap intervals and discordant counts. Treat secondary comparisons as exploratory. The source labels are document-level proxies, not claim entailment. A missing label may still be defensible and a matching ID does not prove a statement.
- Controls include iterative RAG (same two model calls and same follow-up algorithm, but sees the first five passages before generating hypotheses), wide RAG (one call, ten passages) and a reader blinded to GAR's guesses (identical GAR search, ordinary RAG reader). Charge the blind control the shared first-stage cost. Record changes from best initial guess to final answer and count correct final answers not proposed at all.
- Audit cases where the original retrieval got both documents but GAR removed a useful one. Check the opposite direction too. A correct answer without annotated evidence is not counted as a success on the strict joint metric.

## Fixed run

Use 1,500 HotpotQA questions and 500 SQuAD questions, all five conditions on each.
Run order is shuffled per question, except that the blind reader must follow GAR. The
two-sided exact McNemar test uses only discordant EM pairs. Confidence intervals use
5,000 paired resamples with replacement. No thresholds or prompts change after
starting the scored run. Keep all rows, including abstentions. A broken connection
is a failed run and is resumed at the unfinished question.

In the pilot I tightened the abstention format and adjusted fusion so specific
candidate titles and names in the question's top three results could win a slot
over incidental matches. The model first drafts three hypotheses, each specifying
a short answer, a subject and an independent check. For each hypothesis, search
the subject plus the answer, then the subject plus the check with answer terms
removed. All queries retrieve up to 20 documents. Reserve two question-only hits.
For remaining slots use a reciprocal rank of 1/(4 + rank), a 60% weight on
question rank and the largest candidate contribution. Candidate contribution
is 45% support rank plus 55% check rank, with bonuses for title matches to
a subject or answer (0.22) or check (0.14) and a title in the initial passages
but absent from the question (0.18). Downweight proposals two and three by 20%.
The verifier can reject every draft. Verdicts are predictions and are not used
as truth for scoring.

Also replay the saved retrieval lists with a single hypothesis or without
independent checks to see whether these design choices matter for finding
the annotated evidence. This replay measures retrieval only.

## Follow-up checks

Designed after observing early primary examples, including a regression in which
GAR lost the fourth original article. These are separate from the primary analysis.

- Use HotpotQA evaluation rows 1,501–2,250 (one-based), disjoint from the 1,500
  primary rows, to compare RAG and GAR with a stronger hybrid retriever. Use the
  same two methods and prompts at both k=5 and k=10. GAR at k=10 automatically
  protects the entire original top five and uses up to five more slots to
  investigate its hypotheses. RAG at k=10 gets the same number of passages.
  Compare methods within this sample, not across different question sets.
  Combine the top 50 SQLite BM25 and top 50 cosine matches by equal-weight
  reciprocal rank fusion with constant 60. Encode the title and passage with the
  local [Qwen3-Embedding-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)
  model. The generator stays Qwen4. Exclude the one-time embedding build from
  question latency. Token accounting is for the chat model only.
- On each corpus, also replay title-based reordering without generated terms.
  Use the question in place of the candidate subject and use the original
  top 20 for both probes. This isolates how much a cheap title match alone
  might recover. There is no reader pass for this diagnostic.
- Probe anchoring on a separate SQuAD slice. Keep one question per previously
  unused paragraph, require one agreed four-digit answer, a year/when question,
  just one four-digit string in the paragraph, none in question or title, and
  a paragraph that fits the reader. Show both readers only the labeled passage
  with the year intact, replaced by a different year, or withheld. Reuse the
  same three question-only hypotheses across conditions. Measure adherence to
  the edited passage and abstention separately. The changed dates are synthetic
  and are never included in either main corpus. This experiment tests the
  reader with controlled evidence, not end-to-end retrieval.

Run two more lexical controls on the same 750 follow-up questions to isolate the
effect of the retriever. First repeat the primary RAG/GAR pair without changes.
Then use text-derived article links for both systems, with five final slots.
The link heuristic was developed on the separate 40-question pilot. It recognizes
literal spans of up to nine words matching titles, omits short, numeric or
highly ambiguous titles and strips parenthetic disambiguators. Keep the first
two BM25 hits. For additional slots, consider articles referenced in the first
three hits, preferring reciprocal mentions, multi-word titles and coverage of
missing query terms. These are inferred links, not gold annotations or an
external Wikipedia graph. Apply this to both question and hypothesis searches.
The four follow-up runs share questions. Do not treat them as independent samples.

A post-hoc diagnostic flags final answers whose normalized text equals a proposal
the verifier labeled contradicted. It was added after inspecting early output.
It does not change the prompts, retrieval, answer, or primary score. Repeated
answers can have different subjects or checks, so the flag is a cue to read the
sources. A model-generated label is not evidence of factual truth.

A secondary bootstrap resamples connected sets of questions sharing any annotated
article title. For each draw, take the sum of within-question GAR minus RAG exact
scores over the selected sets and divide by the total number of questions drawn.
This allows related paragraphs to move together. The primary analysis still
uses individual question pairs. Run `.venv/bin/python -m scripts.sensitivity results/hotpot --data data/hotpot`
or substitute `squad` in both paths to reproduce the sensitivity calculation.

## Smaller-model check

After completing the two primary datasets, add a [Qwen3.5-4B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)
run to test the same approach with a smaller memory footprint. The chat model
is the only change. Use all five original BM25 conditions with the same prompts
and settings on the 750 HotpotQA replication questions and the original 500
SQuAD questions. No new question sample is introduced here. Report this as a
separate transfer check and compare model results on matching rows only. Keep
the generators' timed runs sequential. Treat latency as a measurement on the
test Mac, with the model already loaded.

## Exploratory retry policy

A replay of the primary rows suggested that using GAR only when one-pass RAG
abstains could recover many of the missed answers at lower mean cost. Before
the fresh HotpotQA run, fix the rule as follows. Keep every non-empty answer
from RAG. If the answer is empty, run ordinary GAR from the question alone.
Keep its result even if it abstains. Charge both stages on a retry. Apply the
rule without labels, with no threshold or question classifier. Evaluate the
unchanged rule on the 750 fresh BM25 pairs.

This policy starts with retrieval. Report it separately from pure GAR. Replay
uses the actual predictions and the sum of the measured stage times, without a
new latency trial. All scored questions are answerable, so filling a blank can
only improve or leave exact match unchanged. Count newly wrong answers as well
as recoveries and remaining abstentions. Results cannot establish that retrying
would be beneficial when the corpus lacks an answer.

## Missing-source stress test

After the first HotpotQA replication, add a separate abstention check suggested
by the retry analysis. From the 500 original SQuAD questions, retain those for
which **every** accepted answer, after the usual normalization, is at least
three characters, appears as a complete word sequence in the labeled passage
(including the title), appears in no other indexed passage and is absent from
the question. This deterministic filter selects 229 questions in 218 passages.
Remove all 218 passages from the common index, leaving 1,849. Keep all five
original methods, prompts and settings, run Qwen4 again and compare with the
same questions in the unmodified primary run.

Use abstention as the outcome in this test only. Record any non-empty answer,
including exact matches to a removed reference. A plausible answer may still
be inferred, rephrased or recalled from elsewhere. A response therefore does
not prove hallucination. Blank answers are coded as 1 for the binary paired
comparison and reported as abstentions. The retry policy still keeps any
non-empty RAG answer. Measure how many further responses would come from
replacing its empty answers with GAR output.

## Comparing settings

For exploratory comparisons across configurations, resample the same questions
together, holding each question's four outcomes together (RAG and GAR under
each of the two settings). The difference of the two within-question gains may
range from −2 to +2. Report the change in the average gain with a percentile
interval. No multiplicity adjustment is applied to exploratory intervals.
Run `.venv/bin/python -m scripts.contrasts` to reproduce the paired contrasts.

## Exploratory verification order

After reviewing aggregate verdicts and the Kestrel example, test whether
**the ordering of the response fields** affects the model's judgments. Keep
all 1,500 HotpotQA and 500 SQuAD primary questions. Reuse the saved question,
three hypotheses, final passages and passage order from GAR. Request the same
JSON fields with the same verifier instructions. Move the verdict array from
first to last in the required generation order. Check the returned key order.
Only the final chat call is repeated. Do not supply existing answers, verdicts
or labels. No thresholds or filtering depend on these extra results.

Compare paired final exact match, strict joint score and conflicts where a
rejected draft matches the answer. Count how many drafts assigned each label
match the original reference text and how many match the final answer. These
are descriptive counts across proposals, possibly three correlated counts
per question. Spelling, aliases and different supporting facts can explain
some disagreements. Reuse of the primary data makes this a diagnostic.
Keep the original GAR benchmark unchanged and expose the alternative with
`--answer-first`.

## Run checks

Each chat request passes `cache_prompt=false` and the server starts with
`--no-cache-prompt`. The server can still retain idle slot state in memory.
I compared the per-request token counts in the recorded traces with the
server's prompt evaluation and generation counts to check for skipped input,
and checked its truncation flags. All 41,185 scored chat calls matched,
with no prompt truncation. This includes the controls and the spacing check.
It counts a shared first-stage call once and excludes pilot runs, the
abandoned compact request, local examples and embeddings. The disk prompt
cache was not enabled.

I also rebuilt the dense vectors in a fresh folder. Both 272,715,904-byte
NumPy files had SHA-256 `de6b115acc8ee2cfa135f3f2c66c49d4d6faf83576abea12e6ec4a8b4c69a583`.
The 5,176 distinct searches reproduced both 750-question runs, including
the ranks for the candidate checks. To repeat the fresh build and audit,
run `.venv/bin/python -m scripts.check_hybrid --vectors .cache/new-vectors`
with the embedding service up. Different hardware or inference builds may
have small floating-point differences.

## Isolating the effect of generated search terms

After scoring the compact HotpotQA trial, test the search component with a
plain RAG reader. Freeze the same 750 questions, both model runs' recorded
passage sets and each passage order. Both chat models now read three sets
of five passages for every question. The sets come from the question alone,
Qwen4 GAR search and Qwen3.5-4B GAR search. Randomize presentation order
within each question. In all six cells use the unchanged ordinary RAG prompt.
No guesses, verdicts, search queries, earlier answers or labels go to the
reader. Re-run even the overlapping cells to check agreement with the
original one-pass answers and with the compact blind-reader scores.

Report normalized exact match, exact answer plus exact citations and paired
differences within each reader. This isolates the passages that the two
generators selected. It does not estimate the end-to-end latency of keeping
two models loaded. The sources are reused on disk and the two reader runs
are sequential. This comparison is exploratory and uses no new questions.

## Whitespace sensitivity

In a manual replay of the Summerlin example, changing two spaces altered
the model's drafts and removed the useful article. As a final diagnostic,
clean the spacing of every question in the original 1,500 HotpotQA pairs.
Trim the ends, collapse whitespace runs to a single space, and remove spaces
before a question mark, exclamation point, comma or period. Keep all letters,
digits and punctuation unchanged. Verify that the terms for BM25 and its
original ranked results are identical. This affects 193 questions, including
the example that prompted the probe.

Re-run Qwen4 RAG, GAR and the blind reader on these 193 inputs. Preserve
the prompts, decoding settings, five passages and original answer keys.
Count changes to answers, drafts and passage lists. Reuse the original
predictions for the 1,307 unchanged questions when calculating the effect on
the full sample. This is a sensitivity check on reused data. It does not
change the main scores or estimate sensitivity to other paraphrases.
