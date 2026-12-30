"""Build a pooled index and a balanced 2/3/4-hop evaluation set from MuSiQue-Ans."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections import Counter

from scripts.benchmark import digest
from scripts.prepare import ROOT, write

REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
CHECKSUM = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
URL = (
    f"https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/{REVISION}/"
    "musique_ans_v1.0_dev.jsonl"
)


def fetch():
    source = ROOT / ".cache/musique.jsonl"
    source.parent.mkdir(exist_ok=True, parents=True)
    if not source.exists():
        temp = source.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(temp), URL], check=True)
        if digest(temp) != CHECKSUM:
            raise ValueError("Unexpected MuSiQue download")
        temp.replace(source)
    if digest(source) != CHECKSUM:
        raise ValueError("Unexpected MuSiQue input")
    return source


def pool(rows):
    docs, cases = {}, []
    for row in rows:
        gold = set()
        for paragraph in row["paragraphs"]:
            title, text = paragraph["title"], paragraph["paragraph_text"]
            key = hashlib.sha256(json.dumps([title, text]).encode()).hexdigest()[:16]
            doc = {"id": key, "title": title, "text": text}
            if docs.setdefault(key, doc) != doc:
                raise ValueError("Document ID collision")
            if paragraph["is_supporting"]:
                gold.add(key)
        hops = len(row["question_decomposition"])
        if not row["answerable"] or not row["answer"] or hops != len(gold) or hops not in (2, 3, 4):
            raise ValueError("Unexpected MuSiQue-Ans labels")
        cases.append(
            {
                "id": row["id"],
                "question": row["question"],
                "group": f"{hops} hops",
                "answers": list(dict.fromkeys([row["answer"], *row["answer_aliases"]])),
                "gold": sorted(gold),
            }
        )
    return docs, cases


def balanced(cases, *, pilots=15, per_group=200):
    """Partition by question text, shuffling independently of all system outputs."""
    rng = random.Random(20261231)
    shuffled = sorted(cases, key=lambda row: row["id"])
    rng.shuffle(shuffled)
    seen, sample, pilot = set(), [], []
    counts = Counter()
    for case in shuffled:
        question = " ".join(case["question"].casefold().split())
        if question in seen:
            continue
        seen.add(question)
        group = case["group"]
        n = counts[group]
        if n < pilots:
            pilot.append(case)
        elif n < pilots + per_group:
            sample.append(case)
        counts[group] += 1
    if len(sample) != 3 * per_group or len(pilot) != 3 * pilots:
        raise ValueError("Not enough unique questions in each hop group")
    rng.shuffle(sample)
    rng.shuffle(pilot)
    return pilot, sample


def prepare():
    with fetch().open(encoding="utf-8") as f:
        docs, cases = pool(map(json.loads, f))
    if len(docs) != 21100 or len({c["id"] for c in cases}) != len(cases) or len(cases) != 2417:
        raise ValueError("Unexpected MuSiQue corpus or question count")
    pilot, sample = balanced(cases)
    out = ROOT / "data/musique"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "docs.jsonl", (docs[k] for k in sorted(docs)))
    write(out / "pilot.jsonl", pilot)
    write(out / "questions.jsonl", sample)
    print(f"MuSiQue · {len(docs):,} passages · {len(pilot)} pilot · {len(sample)} evaluation")


if __name__ == "__main__":
    prepare()
