"""Build pooled, question-independent passage collections and separate evaluation labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "hotpot": (
        (
            "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
            "1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet"
        ),
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
    "squad": (
        (
            "https://huggingface.co/datasets/rajpurkar/squad/resolve/"
            "7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/validation-00000-of-00001.parquet"
        ),
        "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7",
    ),
}


def fetch(name: str) -> Path:
    path = ROOT / ".cache" / (name + ".parquet")
    path.parent.mkdir(exist_ok=True)
    url, digest = SOURCES[name]
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), url], check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Download failed integrity check for {name}")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}. Remove it and try again.")
    return path


def hotpot(rows):
    docs, cases = {}, []
    for qid, question, answer, kind, facts, context in rows:
        for title, sentences in zip(context["title"], context["sentences"], strict=True):
            text = " ".join(s.strip() for s in sentences).strip()
            prior = docs.get(title, {}).get("text", "")
            if (len(text), text) > (len(prior), prior):
                docs[title] = {"id": title, "title": title, "text": text}
        cases.append(
            {
                "id": qid,
                "question": question,
                "answers": [answer],
                "group": kind,
                "gold": sorted(set(facts["title"])),
            }
        )
    return docs, cases


def squad(rows):
    docs, cases = {}, []
    for qid, title, text, question, answers in rows:
        did = hashlib.sha256(text.encode()).hexdigest()[:16]
        docs[did] = {"id": did, "title": title.replace("_", " "), "text": text}
        cases.append(
            {
                "id": qid,
                "question": question,
                "answers": sorted(set(answers["text"])),
                "group": "single passage",
                "gold": [did],
            }
        )
    return docs, cases


def write(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=file)


def prepare(name: str):
    import duckdb

    source = fetch(name)
    cols = (
        "id, question, answer, type, supporting_facts, context"
        if name == "hotpot"
        else "id, title, context, question, answers"
    )
    with duckdb.connect() as conn:
        rows = conn.execute(f"select {cols} from read_parquet(?)", [str(source)]).fetchall()
    docs, cases = (hotpot if name == "hotpot" else squad)(rows)
    assert len({q["id"] for q in cases}) == len(cases)
    assert all(set(q["gold"]) <= docs.keys() and q["answers"] for q in cases)
    cases.sort(key=lambda q: q["id"])
    random.Random(20261230).shuffle(cases)
    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    write(out / "docs.jsonl", (docs[k] for k in sorted(docs)))
    write(out / "pilot.jsonl", cases[:40])
    write(out / "questions.jsonl", cases[40:])
    print(f"{name}  {len(docs):,} documents, 40 pilot and {len(cases) - 40:,} evaluation questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*SOURCES, "all"), default="all")
    args = parser.parse_args()
    for name in SOURCES if args.dataset == "all" else [args.dataset]:
        prepare(name)
