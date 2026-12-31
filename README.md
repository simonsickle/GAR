# GAR

**Generate, then retrieve.** A local question-answering experiment with a small Python library, a CLI, and a paired benchmark against conventional retrieval-augmented generation (RAG).

GAR asks a local model for three possible answers **before any search**. Each guess includes a specific subject to look up and a way to check it. GAR searches for both corroboration and contrary evidence. The model can reject all three guesses, write a different answer or abstain. Every non-empty answer must cite a passage the model actually received.

[Try iterative GAR](#iterative-gar) · [Read the iterative study](results/iterations/REPORT.md) · [Download the offline explorer](https://raw.githubusercontent.com/simonsickle/GAR/main/results/iterations/index.html) · [Run the benchmark](#run-the-iterative-benchmark) · [Original study](results/REPORT.md)

## Does another search help?

On **1,500 fresh HotpotQA questions**, iterative GAR gave **970 exact answers (64.7%)**. One-pass GAR got **751 (50.1%)** and one-pass RAG got **609 (40.6%)**. The loop improved on GAR by **14.6 percentage points** with a paired 95% interval of **12.5 to 16.8 points**. It found both reference passages on 308 questions where GAR missed one or both.

![Six local methods compared on the same HotpotQA questions](results/iterations/comparison.svg)

**Inspect any decision.** Open `results/iterations/index.html` in a recent browser. If you are on GitHub, save the [raw HTML](https://raw.githubusercontent.com/simonsickle/GAR/main/results/iterations/index.html) first. Choose a comparison, filter to gains or losses, and expand the sources to see the sentences the model cited. It works offline without a model or a server.

**The practical surprise was how well the loop worked without the initial guesses.** Starting from a question search and using the same follow-up logic got **968** right in **2.67 seconds** per question. Iterative GAR took **4.78 seconds**. Letting the drafter read evidence first got **978** right. The small differences between the three loops are inconclusive. Try `--method refine-rag` for an inexpensive way to follow a missing link, or `--method igar` to inspect and test competing hypotheses from the start.

All six methods used the same local model and corpus. They differed in how often they searched and how many times they called the model. See [the results and counterexamples](results/iterations/REPORT.md) and the [fixed study design](docs/iterations.md).

**When is it worth guessing?** With the same reader and only one round of retrieval, drafting first helped by 10.9 points. When the reader could request more evidence, the gap fell to 2.0 points. Planning a follow-up before answering narrowed it to 0.1. For a faster option, `--method refine-rag --early-stop` scored 59.9% in 1.51 seconds. See [the paired reader comparison](results/iterations/REPORT.md#what-did-the-first-three-guesses-add).

**Can it follow a longer chain?** On 600 MuSiQue questions, iteration raised GAR from **84 to 201 exact answers**. The four-step questions exposed a weakness. Of 200, iterative GAR got 41 answers right but only four with the exact set of supporting paragraphs. See [where the evidence went](results/iterations/REPORT.md#where-the-evidence-went) and the [next experiment](docs/chains.md).

## Iterative GAR

Use `--method igar` to let evidence change the next search. A first pass might identify the author of a book. GAR keeps the book record, searches for the newly identified author, then reads both passages to answer a question about the author's birthplace. The reader can ask for another missing fact. It sees the question and the current sources only. The final citations include exact excerpts selected by sentence number.

```sh
.venv/bin/python -m scripts.ask --method igar --docs examples/lighthouse.jsonl \
    "Which city is home to the restorers of the original Northglass lighthouse blueprints?"
```

Qwen4 guessed Cleveland, Chicago and Milwaukee. On pass three it answered **Rydal** and cited the whole chain. The catalogue identified accession code Amber Sail, the intake record assigned Amber Sail to Firn and Bell, and the directory placed that team in Rydal. On this [fictional example](examples/lighthouse.jsonl), RAG and one-pass GAR abstained. The original iterative RAG picked Glade, home to a training workshop. The matched retrieval-first loop also found Rydal but omitted the catalogue. This example was used for development.

After [setup](#new-installation), add `--small` for the 3 GB model. Use `--rounds 1` to disable follow-up, or choose a limit up to five. The default limit is four. The first pass plans a new search and the second tries to answer. Use `--early-stop` to allow an answer from the first set of passages. Each pass can use up to `-k` documents, five by default. Repeated probes, no new passages or an unresolved question at the limit can end in an abstention.

Use `--method compare-iterative` to run all six main systems or add `--json` to inspect the hypotheses, individual searches, retained sources, further requests, citations, costs and stopping decisions. See the [iterative study plan](docs/iterations.md) for the comparison with retrieval-first systems.

## Original experiment

With Qwen4, GAR raised exact match from **39.7% to 50.0%** on 1,500 two-document questions. On 750 fresh questions the gain was 8.9 percentage points with keyword search and 5.9 points with hybrid search. On 500 single-passage questions RAG scored 72.0% and GAR 68.8%.

Use the generated guesses to find missing evidence. The blind reader kept the retrieval gains and saved about a second per question. If the objective is the most exact answers on the primary two-document sample, `--method iterative` led at 59.7%. Ordinary RAG was fastest. The [report](results/REPORT.md) covers the paired intervals, costs, selective retries and failure cases.

**Already using RAG?** Try [changing just the search](#use-gar-in-python). On the 750 fresh questions, giving the ordinary Qwen4 reader five passages selected by GAR lifted exact answers from 41.9% to 52.5%. The small Qwen3.5-4B reader went from 40.7% to 48.8% on the same passages, or 46.3% using its own GAR searches. Neither reader saw the guesses.

## Try it on this Mac

From the project directory, run the following command. It uses the cached model, starts a loopback server if needed and releases the model after the question if it started the server.

```sh
.venv/bin/python -m scripts.ask --method compare --docs examples/fieldnotes.jsonl \
    "Who is the current ground lead for Kestrel observatory?"
```

Expect **Nia Vale** from Qwen4 GAR. The register links Kestrel to Pale Comet and the handover supersedes the old roster. On this Mac one-pass RAG abstained. Add `--small` to try the cached 3 GB Qwen3.5-4B model. Both smaller-model readers chose the obsolete lead, Cal Tan, on this example. Use `--json` to see which passage is missing from each result. Passing `--small -k 6` gave GAR all six records and it recovered Nia Vale, but its citation still omitted the register.

You can also try a real two-hop question from the saved benchmark.

```sh
.venv/bin/python -m scripts.ask --method compare --docs data/hotpot/docs.jsonl \
    "The creek of which Paradise Creek is a tributary is a tributary of what river?"
```

Pass a folder of Markdown or text files, or a JSON Lines file with one passage per line. The JSONL keys are `text`, optional `title`, and an optional unique string `id`. Give the model documents only. The evaluation questions and answer keys live separately.

```sh
.venv/bin/python -m scripts.ask --docs ./examples --json \
    "What is the call sign of the coastal observatory?"
```

The JSON trace includes candidate subjects, actual affirmative and answer-stripped search terms, ranked hits, reference IDs, the actual passages given to the model, verifier judgments and per-stage usage. Only the final passages are shown to the reader. If the final answer matches a rejected guess, the CLI flags that inconsistency and `--json` lists its one-based draft numbers in `rejected_final_draft_numbers`. The model can still cite a real passage that does not support its statement. Inspect the text before relying on the answer. In the Kestrel example, Qwen4 returned the correct lead but also called a guess about the lack of a public record supported. A model judgment can be wrong even when the final answer is right.

The optional `--answer-first` flag keeps the initial three guesses and both kinds of searches. It tells llama.cpp to emit the final answer fields before the verification labels. The default matches the original benchmark.

## New installation

The core reader needs Python 3.10 or newer with SQLite FTS5 and no external Python packages. Use Python 3.12 or newer for the pinned study dependencies. The study used Python 3.15.3. On this Mac the Homebrew interpreter is `/opt/homebrew/bin/python3`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-study.txt
scripts/qwen4.sh setup
.venv/bin/python -m scripts.prepare
```

For a smaller installation, substitute `scripts/small.sh setup` for the Qwen4 setup command and use `--small` with `scripts.ask`. This installs the [3.03 GB Qwen3.5-4B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) model. Skip `scripts.prepare` if you only need to query your own documents.

The setup script is for Apple Silicon. It checks SHA-256 digests for the llama.cpp b13810 archive and the three [Qwen4-35B-A3B Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) weight shards, about **33 GB** in total. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) activates about 3B parameters per token, but its full weights are substantial. The model, raw datasets and vector cache stay outside Git. Downloads require the internet. After setup, document search, model calls and scoring stay local.

For several questions, keep `scripts/qwen4.sh serve` running and use `.venv/bin/python -m gar` in another terminal with the same arguments. For other platforms use a local llama.cpp server with structured JSON support. Pass `--url http://127.0.0.1:8080/v1` and optionally `--model NAME`. The client accepts loopback endpoints only. The default port for the bundled launcher is 8080, configurable with `GAR_PORT`. The direct CLI reads `GAR_URL` and `GAR_MODEL`.

## Use GAR in Python

Install the core library with `python -m pip install .` or import directly from this project. Start `scripts/qwen4.sh serve` or `scripts/small.sh serve` once. The same index can answer many questions without reloading the corpus.

```python
from pathlib import Path
from gar import Index, LocalModel, load_documents, run

model = LocalModel()
index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
try:
    question = "Who is the current ground lead for Kestrel observatory?"
    for method in ("rag", "gar", "igar"):
        result = run(index, model, question, method=method)
        print(method, result.answer or "Insufficient evidence", result.citations)
finally:
    index.db.close()
```

To keep your existing RAG reader, use GAR only for search. `retrieve` returns full documents in ranked order after one drafting call. The reader can use the texts without seeing any guesses. The tested reader uses the first 2,400 characters per document.

```python
from pathlib import Path
from gar import Index, LocalModel, load_documents, retrieve

index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
try:
    question = "Who is the current ground lead for Kestrel observatory?"
    documents = retrieve(index, LocalModel(), question, k=5)
    passages = [(doc.title, doc.text[:2400]) for doc in documents]
finally:
    index.db.close()
```

The same search is available from the CLI with `--method retrieve --json`. This returns a ranked JSON array with document IDs, titles and full text.

For the loop, use `run(index, model, question, method="igar", max_rounds=4, early_stop=False)`. In addition to the ordinary result fields, `result.rounds` lists each pass, chosen evidence, next hypotheses, searches and transition. `result.stop` gives the final decision. Calling `result.trace()` returns a JSON-serializable dictionary.

The core package also installs the `gar` command. The Mac launchers, benchmark scripts, examples and report belong to the project directory.

## What the methods do

| CLI method | Before the final reader | Chat calls |
|---|---|---:|
| `rag` | Search the question once and take the top k | 1 |
| `wide` | Do the same with twice as many passages | 1 |
| `gar` | Draft without evidence, search the question and the three pairs of probes, then verify | 2 |
| `blind` | Same search as GAR, hide the guesses from the ordinary reader | 2 |
| `iterative` | Search first, let the drafter read the first k passages, then run the same verification as GAR | 2 |
| `igar` | Generate before search, select useful sources, revise the hypotheses and look for more evidence | Up to 1 + rounds |
| `matched-rag` | Let the drafter see a question search first, then use the same loop as iterative GAR | Up to 1 + rounds |
| `refine-rag` | Skip drafting and start the loop with the top k question matches | Up to rounds |

`--method compare` runs ordinary RAG and GAR side by side. `--method retry` keeps a one-pass RAG answer if present and calls GAR on the original question only if RAG abstains. This is a practical cost-saving option. Its JSON includes every attempt, the selected method and total time.

The default `-k 5` reserves two question-only matches in GAR's opening search. At `-k 10`, all five of the original top five are protected there. Independent checks remove the proposed answer’s keywords to reduce confirmation bias. Later passes prioritize passages selected for retention and reserve at least one slot for fresh evidence.

Use `--links` to expand BM25 with literal article titles found in the first three matches. This works best on a corpus with meaningful titles. Alternatively use `--embed-url http://127.0.0.1:8081/v1 --vectors .cache/vectors` for local hybrid search. That mode combines cosine and BM25 ranks and requires NumPy plus an embedding server.

## Compare methods on your own questions

Start the local model with `scripts/qwen4.sh serve` or `scripts/small.sh serve` in another terminal. This small example uses the included field notes and two questions with known answers. It runs each method on the same questions and prints a scorecard. Replace the two input files and adjust `--limit` to run a larger test.

```sh
mkdir -p .cache
trial=$(mktemp -d .cache/trial.XXXXXX)
mkdir "$trial/inputs"
cp examples/fieldnotes.jsonl "$trial/inputs/docs.jsonl"
cat > "$trial/inputs/questions.jsonl" <<'QUESTIONS'
{"id":"lead","question":"Who is the current ground lead for Kestrel observatory?","answers":["Nia Vale"],"gold":["register","current"],"group":"bridge"}
{"id":"call","question":"What is the call sign of the coastal observatory?","answers":["Pale Comet"],"gold":["register"],"group":"lookup"}
QUESTIONS
.venv/bin/python -m scripts.benchmark --data "$trial/inputs" --out "$trial/responses" \
    --limit 2 --methods rag gar blind iterative
.venv/bin/python -m scripts.analyze "$trial/responses" --data "$trial/inputs" \
    --out "$trial/report" --full
```

Each question needs a unique `id`, its `question`, a list of acceptable `answers`, the document IDs that support the answer in `gold`, and a `group` for separate scores. Only `docs.jsonl` is indexed. The model receives one question at a time without its labels. Inspect `scores.csv`, `summary.json` and `predictions.jsonl.gz` in the trial’s report directory. Two questions illustrate the format. Use a larger held-out set to draw conclusions.

## Run the iterative benchmark

**Explore the two-source results without a model.** After installing the study dependencies, run the following commands. They rebuild the comparison of initial guesses and stopping policies using archived calls. Open `.cache/reader-report/index.html` locally. Add `--full` to repeat every BM25 search as well.

```sh
.venv/bin/python -m scripts.prepare
.venv/bin/python -m scripts.iteration_results --raw results/iterations \
    --out .cache/reader-report --trials hotpot early
```

With both models installed on Apple Silicon and port 8080 available, the following commands prepare all inputs and run the [fixed trials](docs/iterations.md). The runner starts and releases each model it loads. Complete trials take many hours. A repeated command resumes at the next unfinished question. Add `--trials hotpot` to run only the main comparison.

```sh
.venv/bin/python -m scripts.prepare
.venv/bin/python -m scripts.musique
.venv/bin/python -m scripts.withheld
.venv/bin/python -m scripts.iteration_study
.venv/bin/python -m scripts.analyze .cache/loop-runs/hotpot --data data/hotpot \
    --out .cache/loop-analysis --full
```

For a quick local trial on unseen documents of your own, use the example above with `--methods rag gar igar`. With a compatible local server on any platform you can also run `scripts.benchmark` directly. The core library imports and runs without the study dependencies.

Build the complete scorecards, paired comparisons, Markdown chart and interactive HTML after collecting all trials. The command below expects the original `results/withheld` control traces and the prepared datasets. It repeats every BM25 query. Omit `--full` to verify rankings and evidence against saved search hits instead. No model is needed for this step.

```sh
.venv/bin/python -m scripts.iteration_results --raw .cache/loop-runs \
    --out .cache/iterative-report --full
```

For an independent token audit, run the two models separately on different unused loopback ports. The launcher creates one local log per port. With a fresh output directory and no other requests to those servers, the following commands produce a timing file that can be verified alongside the predictions. The raw logs stay outside the report.

```sh
GAR_PORT=18193 .venv/bin/python -m scripts.iteration_study --out .cache/measured \
    --trials hotpot early musique squad withheld
GAR_PORT=18194 .venv/bin/python -m scripts.iteration_study --out .cache/measured --trials small
.venv/bin/python -m scripts.runtime_check --root .cache/measured \
    --qwen4-log .cache/ask-18193.log --small-log .cache/ask-18194.log
```

Use `--raw .cache/measured` when building that report. The optional log importer checks one uninterrupted run per server. The ordinary benchmark and report also work with resumed checkpoints.

The separate [follow-up on the opening guesses](docs/draft-control.md) runs the same loop without drafting on the other cohorts. Pass `--controls` to `scripts.iteration_study` to add these calls. Their results go under `controls/` and the report includes them automatically.

## Reproduce the original study

**Read the saved results without inference.** Open `results/index.html` in a recent browser. Each main run directory has a manifest, machine-readable scores, a CSV and compressed JSONL traces. This command checks the pairings and recalculates scores and intervals directly from the archived traces.

```sh
.venv/bin/python -m scripts.analyze results/hotpot --out .cache/rescore
```

Add `--data data/hotpot` to check source hashes and replay the recorded rank fusion. Add `--full` to issue every lexical search again. For hybrid runs, use `.venv/bin/python -m scripts.check_hybrid` with the local embedding server running. It repeats each distinct hybrid query and compares its ranked hits to the archived traces. The saved reports do not need the model servers.

**Rebuild the whole report without models.** After creating the virtual environment and installing the study dependencies, run the following. The first command downloads the two source datasets if they are missing. The remaining steps work offline. The rebuild needs the original passages to embed them in the HTML file.

```sh
.venv/bin/python -m scripts.prepare
.venv/bin/python -m scripts.withheld
.venv/bin/python -m scripts.spacing
.venv/bin/python -m scripts.publish_local --raw results --out .cache/recomputed
```

**Run the model from scratch.** Start with `scripts/qwen4.sh serve` in a separate terminal. The scripts below run sequentially and can take several hours. The default output is `.cache/runs`. A repeated command resumes at the first incomplete question and validates the existing manifest. The local study was completed in this directory. To start fresh, use a new checkout or separate output paths.

```sh
# Five methods on 1,500 HotpotQA and 500 SQuAD questions
scripts/compare.sh

# Controlled date changes, plus the fresh lexical and title-link comparisons
scripts/controls.sh

# Remove the unique reference paragraphs and measure abstentions
scripts/missing.sh

# Download the optional 639 MB Qwen3 embedding model
scripts/embedding.sh setup
# In a separate terminal, run scripts/embedding.sh serve and leave it up
scripts/transfer.sh

# Check the hybrid results while the local embedding server is still up
.venv/bin/python -m scripts.check_hybrid --root .cache/runs

# With Qwen4 still running, repeat the reader with answer fields first
.venv/bin/python -m scripts.reader_order

# Stop the two servers. Install the compact model.
scripts/small.sh setup
# In a separate terminal, run scripts/small.sh serve and leave it up
scripts/compact.sh

# Read all three sets of passages with the smaller model
.venv/bin/python -m scripts.crossread
# Stop the small server, start scripts/qwen4.sh serve, then repeat with Qwen4
.venv/bin/python -m scripts.crossread

# Re-run the 193 multi-document questions with extra whitespace cleaned up
scripts/spacing.sh

# Recalculate the tables, validate the study, and build a single offline report
.venv/bin/python -m scripts.publish_local --out .cache/rebuilt
```

For a smaller smoke test, leave the chat server running and use the pilot split.

```sh
.venv/bin/python -m scripts.benchmark --data data/hotpot --pilot --limit 5 \
    --out .cache/smoke --methods rag gar iterative
.venv/bin/python -m scripts.analyze .cache/smoke --data data/hotpot --out .cache/smoke-report
```

Run tests with `.venv/bin/python -m unittest discover` and lint with `.venv/bin/ruff check .`. The test doubles exercise control flow and invalid responses. The benchmark uses live local inference.

The optional viewer test uses Node.js, Chrome and Playwright. It opens the saved HTML with the test browser offline, checks all ten experiments, follows the case links in the report and exercises the mobile layout.

```sh
npm install --prefix .cache/browser playwright-core@1.66.1
NODE_PATH=.cache/browser/node_modules node tests/report.cjs
```

## Research context

There is prior work on generation before retrieval. [Mao et al. (2021)](https://aclanthology.org/2021.acl-long.316/) also used the acronym GAR for Generation-Augmented Retrieval. [HyDE](https://aclanthology.org/2023.acl-long.99/) retrieves via a generated hypothetical document, and [RARR](https://aclanthology.org/2023.acl-long.910/) researches and revises existing generations. This project tests a particular combination of competing answers, answer-stripped checks, protected question matches and explicit verification. See [dataset credits and modifications](data/README.md).
