"""Change only question spacing on the affected rows of the primary HotpotQA trial."""

from __future__ import annotations

import json
import re
import shutil
from itertools import islice
from pathlib import Path

from gar.metrics import normalize, paired, score
from gar.retrieval import terms
from scripts.analyze import export as export_run
from scripts.analyze import load
from scripts.prepare import write

DATA = Path("data/spacing")
ORIGINAL = Path("data/hotpot")
METHODS = ["rag", "gar", "blind"]


def clean(text):
    return re.sub(r" +([?!.,])", r"\1", " ".join(text.split()))


def changed(cases):
    for case in cases:
        question = case["question"]
        new = clean(question)
        if new == question:
            continue
        if terms(question) != terms(new) or re.sub(r"\s", "", question) != re.sub(r"\s", "", new):
            raise ValueError("Spacing must preserve text and BM25 terms")
        yield {**case, "question": new}


def prepare():
    with (ORIGINAL / "questions.jsonl").open(encoding="utf-8") as f:
        rows = list(changed(islice(map(json.loads, f), 1500)))
    if len(rows) != 193:
        raise ValueError("Unexpected spacing subset")
    DATA.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(ORIGINAL / "docs.jsonl", DATA / "docs.jsonl")
    write(DATA / "questions.jsonl", rows)
    print(f"Changed spacing on {len(rows)} primary questions")


def compare(primary, repeats, *, draws=5000):
    """Replace only edited questions with fresh predictions. Keep the original trial intact."""
    before = {r["case"]["id"]: r for r in primary}
    after = {r["case"]["id"]: r for r in repeats}
    expected = list(changed(r["case"] for r in primary))
    if (
        len(before) != len(primary)
        or len(after) != len(repeats)
        or expected != [r["case"] for r in repeats]
    ):
        raise ValueError("Spacing experiment must repeat exactly the changed questions")
    pairs = [(before[key], after[key]) for key in after]
    for a, b in pairs:
        if a["runs"]["rag"]["searches"][0]["hits"] != b["runs"]["rag"]["searches"][0]["hits"]:
            raise ValueError("Question-only search ranks changed")

    def scores(rows, method):
        return [score(r["runs"][method], r["case"])["em"] for r in rows]

    methods = {}
    combined = [after.get(key, row) for key, row in before.items()]
    full = {method: scores(combined, method) for method in METHODS}
    for method in METHODS:
        old = scores([a for a, _ in pairs], method)
        new = scores(repeats, method)
        runs = [(a["runs"][method], b["runs"][method]) for a, b in pairs]
        methods[method] = {
            "original_exact": sum(old),
            "cleaned_exact": sum(new),
            "cleaned_minus_original": paired(new, old, draws),
            "changed_answer": sum(
                normalize(a["answer"]) != normalize(b["answer"])
                or bool(a["answer"]) != bool(b["answer"])
                for a, b in runs
            ),
            "changed_rankings": sum(a["retrieved"] != b["retrieved"] for a, b in runs),
            "changed_sets": sum(set(a["retrieved"]) != set(b["retrieved"]) for a, b in runs),
            "full_sample_exact": sum(full[method]),
        }
    return {
        "edited": len(repeats),
        "full_sample": len(primary),
        "changed_drafts": sum(
            a["runs"]["gar"]["drafts"] != b["runs"]["gar"]["drafts"] for a, b in pairs
        ),
        "methods": methods,
        "bootstrap_draws": draws,
        "full_sample_gar_minus_rag": paired(full["gar"], full["rag"], draws),
    }


def export(raw, out, *, full=False):
    first, rows = load(out / "hotpot")
    second, repeats = load(raw / "spacing")
    config = dict(
        first["configuration"],
        dataset="spacing",
        methods=METHODS,
        n=193,
        questions_sha256=second["configuration"]["questions_sha256"],
    )
    if config != second["configuration"]:
        raise ValueError("Spacing test changed the original model or corpus settings")
    comparison = compare(rows, repeats)
    export_run(raw / "spacing", out / "spacing", data=DATA, full=full)
    path = out / "spacing" / "comparison.json"
    path.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    return comparison


if __name__ == "__main__":
    prepare()
