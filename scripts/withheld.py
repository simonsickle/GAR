"""Build a shared corpus without uniquely occurring SQuAD answer spans."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from gar.metrics import answer_scores, normalize
from scripts.prepare import write


def select(cases, docs):
    texts = {d["id"]: " " + normalize(d["title"] + " " + d["text"]) + " " for d in docs}
    for case in cases:
        question = " " + normalize(case["question"]) + " "
        source = case["gold"][0]

        def unique(answer, question=question, source=source):
            span = " " + normalize(answer) + " "
            return (
                len(span.strip()) >= 3
                and span not in question
                and span in texts[source]
                and all(span not in body for key, body in texts.items() if key != source)
            )

        if case["answers"] and all(unique(answer) for answer in case["answers"]):
            yield case


def read_data(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build(source: Path, target: Path):
    if source.resolve() == target.resolve():
        raise ValueError("Do not modify the original collection")
    docs = read_data(source / "docs.jsonl")
    primary = read_data(source / "questions.jsonl")[:500]
    chosen = list(select(primary, docs))
    removed = {q["gold"][0] for q in chosen}
    if (len(chosen), len(removed), len(docs)) != (229, 218, 2067):
        raise ValueError("Expected the pinned SQuAD sample")
    target.mkdir(exist_ok=True, parents=True)
    write(target / "docs.jsonl", (d for d in docs if d["id"] not in removed))
    write(
        target / "questions.jsonl",
        (dict(q, gold=[], answers=[], group="source removed") for q in chosen),
    )
    print(
        f"Prepared {len(chosen)} questions, {len(docs) - len(removed)} documents, {len(removed)} removed"
    )


def compare(original_run, removed_run):
    from scripts.analyze import load

    _, primary = load(original_run)
    meta, rows = load(removed_run)
    original = {r["case"]["id"]: r for r in primary}
    if any(
        r["case"]["answers"]
        or r["case"]["gold"]
        or r["case"]["question"] != original[r["case"]["id"]]["case"]["question"]
        for r in rows
    ):
        raise ValueError("Source-removal question mismatch")
    before = [original[r["case"]["id"]] for r in rows]
    locations = {r["case"]["gold"][0] for r in before}
    if any(
        locations.intersection(search["hits"])
        for row in rows
        for trace in row["runs"].values()
        for search in trace["searches"]
    ):
        raise ValueError("Removed document appeared in a search")
    stats = {}
    for method in [*meta["configuration"]["methods"], "retry"]:

        def prediction(row, method=method):
            runs = row["runs"]
            if method == "retry":
                return runs["rag"]["answer"] or runs["gar"]["answer"]
            return runs[method]["answer"]

        prior = [prediction(r) for r in before]
        after = [prediction(r) for r in rows]
        old = [r["case"]["answers"] for r in before]
        stats[method] = {
            "answered_before": sum(bool(a) for a in prior),
            "answered_after": sum(bool(a) for a in after),
            "abstained_after": sum(not a for a in after),
            "abstention_rate": statistics.fmean(not a for a in after),
            "original_exact_before": sum(
                answer_scores(a, gold)[0] for a, gold in zip(prior, old, strict=True)
            ),
            "original_exact_after": sum(
                answer_scores(a, gold)[0] for a, gold in zip(after, old, strict=True)
            ),
            "started_answering": sum(not p and bool(a) for p, a in zip(prior, after, strict=True)),
            "stopped_answering": sum(bool(p) and not a for p, a in zip(prior, after, strict=True)),
        }
    return {"n": len(rows), "removed": len(locations), "methods": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Compare saved runs instead of preparing data")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(args.compare / "squad", args.compare / "withheld"), indent=2))
    else:
        build(Path("data/squad"), Path("data/withheld"))
