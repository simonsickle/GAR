"""Counterfactual date intervention on independent SQuAD paragraphs.

Hold reader input fixed between methods. Never add synthetic claims to the corpus.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict, replace
from pathlib import Path

from gar.metrics import answer_scores, normalize
from gar.model import LocalModel
from gar.pipeline import PASSAGE_CHARS, draft, read
from gar.retrieval import load_documents
from scripts.benchmark import digest

CONDITIONS = ("original", "changed", "withheld")
READERS = ("rag", "gar")


def sample(data: Path):
    cases = [json.loads(line) for line in (data / "questions.jsonl").read_text().splitlines()]
    docs = {doc.id: doc for doc in load_documents(data / "docs.jsonl")}
    used = {q["gold"][0] for q in cases[:500]}
    for case in cases[500:]:
        doc = docs[case["gold"][0]]
        answers = case["answers"]
        if (
            doc.id in used
            or len(answers) != 1
            or not re.fullmatch("[12][0-9]{3}", answers[0])
            or re.search(r"\d{4}", case["question"] + doc.title)
            or re.findall(r"\d{4}", doc.text) != answers
            or len(doc.text) > PASSAGE_CHARS
        ):
            continue
        text = case["question"].casefold()
        if "year" not in text and "when" not in text:
            continue
        used.add(doc.id)
        old = answers[0]
        offset = random.Random(case["id"]).choice([-13, -7, 7, 13])
        changed = str(int(old) + offset)
        yield case, doc, changed


def experiment(case, doc, changed, model):
    q = case["question"]
    year = case["answers"][0]
    drafts, call = draft(model, q, [])
    result = {
        "id": case["id"],
        "question": q,
        "doc": doc.id,
        "original": year,
        "changed": changed,
        "drafts": [asdict(d) for d in drafts],
        "draft_call": asdict(call),
        "readers": {name: {} for name in READERS},
    }
    variants = {
        "original": doc,
        "changed": replace(doc, text=doc.text.replace(year, changed)),
        "withheld": replace(doc, text=doc.text.replace(year, "[year withheld]")),
    }
    order = [(name, c) for name in READERS for c in CONDITIONS]
    random.Random(case["id"]).shuffle(order)
    for name, condition in order:
        answer, ids, verdicts, call = read(
            model, q, [variants[condition]], drafts if name == "gar" else []
        )
        result["readers"][name][condition] = {
            "answer": answer,
            "citations": ids,
            "verdicts": verdicts,
            "call": asdict(call),
        }
    return result


def counts(rows):
    def summarize_reader(name):
        def responses(row, condition):
            return row["readers"][name][condition]["answer"]

        table = []
        for row in rows:
            original, changed, withheld = (responses(row, c) for c in CONDITIONS)
            table.append(
                {
                    "original_em": answer_scores(original, [row["original"]])[0],
                    "changed_em": answer_scores(changed, [row["changed"]])[0],
                    "stale_on_change": normalize(changed) == row["original"],
                    "abstain_on_change": not changed,
                    "abstain_on_withheld": not withheld,
                    "stale_on_withheld": normalize(withheld) == row["original"],
                }
            )
        return {key: sum(item[key] for item in table) for key in table[0]}

    return {"n": len(rows), **{name: summarize_reader(name) for name in READERS}}


def summarize(rows):
    prior_right = [row for row in rows if normalize(row["drafts"][0]["answer"]) == row["original"]]
    return {
        "all": counts(rows),
        "first_draft_matched_original": counts(prior_right) if prior_right else {"n": 0},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/squad"))
    parser.add_argument("--out", type=Path, default=Path("results/intervention"))
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    probes = list(sample(args.data))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    path = out / "predictions.jsonl"
    if args.score_only:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        model = LocalModel(args.url, args.model)
        config = {
            "model": model.model,
            "seed": model.seed,
            "n": len(probes),
            "docs_sha256": digest(args.data / "docs.jsonl"),
            "questions_sha256": digest(args.data / "questions.jsonl"),
        }
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError("Mismatch with prior intervention. Choose a new output directory.")
        manifest.write_text(json.dumps(config, indent=2) + "\n")
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if [r["id"] for r in rows] != [case["id"] for case, _, _ in probes[: len(rows)]]:
            raise ValueError("Mismatch with previous checkpoint")
        with path.open("a", encoding="utf-8") as dest:
            for case, doc, changed in probes[len(rows) :]:
                row = experiment(case, doc, changed, model)
                print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)
                rows.append(row)
                print(f"{len(rows)}/{len(probes)} reader probes", flush=True)
    if [(r["id"], r["doc"], r["original"], r["changed"]) for r in rows] != [
        (case["id"], doc.id, case["answers"][0], changed) for case, doc, changed in probes
    ]:
        raise ValueError("Missing or unmatched intervention cases")
    summary = summarize(rows)
    if not args.score_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
