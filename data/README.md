# Evaluation inputs

Run `.venv/bin/python -m scripts.prepare` to materialize the data here. The model never receives a questions file. The benchmark runner passes one question string at a time into the answering pipeline, then joins the saved trace to reference answers and document identifiers for scoring.

| Directory | Input | Retrieval unit |
|---|---|---|
| hotpot | [Yang et al., HotpotQA](https://hotpotqa.github.io/), distractor validation via [Hugging Face](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | One pooled paragraph per article title |
| squad | [Rajpurkar et al., SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) validation via [Hugging Face](https://huggingface.co/datasets/rajpurkar/squad) | One pooled paragraph per distinct context |

Each directory has `docs.jsonl` for retrieval, `pilot.jsonl` for development and `questions.jsonl` for evaluation. Store your own collection elsewhere or point `--docs` directly at its document file. Never point the retriever at a directory containing labels.

The preparation script pins source revisions and verifies the two Parquet files by SHA-256. It joins sentence fragments, deduplicates passages and partitions questions with a fixed seed. The article-level evaluation for HotpotQA treats the set of supporting titles as the reference. It does not score sentence indices.

Dataset material, including passages of Wikipedia text, questions, references and adaptations, retains [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The intervention alters or masks dates only in memory for an explicitly labeled stress test. Its changed dates are fictional.

For the missing-source test, `.venv/bin/python -m scripts.withheld` builds
`data/withheld` from the original SQuAD data. It removes 218 paragraphs and
retains 229 questions with empty answer and source lists. This separate stress
test scores abstention. It does not replace the original SQuAD data.

For the spacing check, `.venv/bin/python -m scripts.spacing` copies the
HotpotQA corpus into `data/spacing`. It keeps only the 193 primary questions
whose whitespace changes after cleanup. The script preserves all non-space
characters and checks the original and edited BM25 search terms for equality.

## Longer evidence chains

`.venv/bin/python -m scripts.musique` prepares the [MuSiQue-Ans](https://github.com/StonyBrookNLP/musique)
v1.0 development set by [Trivedi et al. (2022)](https://aclanthology.org/2022.tacl-1.31/)
from a [pinned copy](https://huggingface.co/datasets/dgslibisey/MuSiQue/blob/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl).
MuSiQue is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Underlying passages retain their source attribution. Here the script pools the
passages across all 2,417 questions, deduplicates identical title and body pairs,
assigns stable IDs and selects equal numbers of 2-, 3- and 4-hop questions.
There are 15 pilot and 200 evaluation questions per group. Only the question
text and the 21,100 unlabeled passages can reach inference. The decompositions,
support flags and per-question shortlists stay outside the index. This is a
custom retrieval test with the same normalization as the other GAR runs.

## Claim-chain follow-up

Run `.venv/bin/python -m scripts.prepare` and `.venv/bin/python -m scripts.musique` first. Then `.venv/bin/python -m scripts.chain_data` prepares three new question sets, with separate pilot files, under `data/chain-*`. See [selection and overlap](../docs/chains.md#questions-selected-before-inference).

The additional source is [2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop) by [Ho et al. (2020)](https://aclanthology.org/2020.coling-main.580/). We use the [pinned development Parquet file](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/blob/612bc5039a457880d9e7d84c3b0a4cf154b70e4f/dev.parquet) from the authors' mirror. It lists [Apache License 2.0](../docs/licenses/2wikimultihopqa.txt). Underlying Wikipedia excerpts retain their source attribution and [CC BY-SA terms](https://creativecommons.org/licenses/by-sa/4.0/).

The preparation joins each paragraph's sentences with spaces, deduplicates title and text pairs, and gives each pair a stable ID. Two paragraphs with the same title and different text remain distinct. The annotated sentences identify the exact target paragraphs. We pool all 12,576 development contexts into a 56,687-passage index before selecting the bridge comparisons. Only a question string and the unlabeled index enter the pipeline. Archived results include questions, reference labels, model decisions and selected excerpts, with the modifications described above.
