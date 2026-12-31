"""Prepare fresh question sets for the claim-chain comparison, without using model outputs."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from scripts.benchmark import digest
from scripts.musique import fetch, pool
from scripts.prepare import ROOT, write

REVISION = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
CHECKSUM = "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"
URL = f"https://huggingface.co/datasets/xanhho/2WikiMultihopQA/resolve/{REVISION}/dev.parquet"
DATA = ROOT / "data"
SIZES = {"musique": 450, "twowiki": 400, "hotpot": 300}
SEED = 20270101


def fetch_twowiki():
    target = ROOT / ".cache/twowiki.parquet"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), URL], check=True)
        if digest(tmp) != CHECKSUM:
            raise ValueError("Unexpected 2WikiMultihopQA download")
        tmp.replace(target)
    if digest(target) != CHECKSUM:
        raise ValueError("Unexpected 2WikiMultihopQA file")
    return target


def read(path: Path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def normalized(text):
    return " ".join(text.replace("_", " ").casefold().split())


def twowiki(rows):
    """Pool all development contexts first. Resolve references to exact paragraphs."""
    docs, cases = {}, []
    for qid, question, answer, kind, context, support in rows:
        mapping = {}
        for title, lines in json.loads(context):
            text = " ".join(line.strip() for line in lines).strip()
            if not title or not text:
                raise ValueError("Empty 2Wiki record")
            key = hashlib.sha256(json.dumps([title, text]).encode()).hexdigest()[:16]
            doc = {"id": key, "title": title, "text": text}
            if docs.setdefault(key, doc) != doc:
                raise ValueError("Passage ID collision")
            mapping.setdefault(title, []).append((key, len(lines)))
        if kind != "bridge_comparison":
            continue
        gold = set()
        for title, number in json.loads(support):
            if len(mapping.get(title, [])) != 1 or not 0 <= number < mapping[title][0][1]:
                raise ValueError("Unresolvable support annotation")
            gold.add(mapping[title][0][0])
        if len(gold) != 4 or not answer.strip():
            raise ValueError("Unexpected bridge comparison")
        cases.append(
            {
                "id": qid,
                "question": question,
                "group": kind,
                "answers": [answer],
                "gold": sorted(gold),
            }
        )
    return docs, cases


def new_cases(cases, requirements, prior=(), *, titles=None, exclude=()):
    """No question or entire reference set can recur. Optionally exclude any shared title."""
    rng = random.Random(SEED)
    candidates = sorted(cases, key=lambda q: q["id"])
    rng.shuffle(candidates)
    used_ids = {q["id"] for q in prior}
    used_text = {normalized(q["question"]) for q in prior}
    used_sets = {tuple(sorted(q["gold"])) for q in prior}
    forbidden = {normalized(t) for t in exclude}
    if titles is not None:
        forbidden.update(normalized(titles[k]) for q in prior for k in q["gold"] if k in titles)
    result = []
    left = Counter(requirements)
    for case in candidates:
        group = case["group"] if "*" not in requirements else "*"
        identity = case["id"]
        question = normalized(case["question"])
        sources = tuple(sorted(case["gold"]))
        if not left[group] or identity in used_ids or question in used_text or sources in used_sets:
            continue
        if titles is not None:
            names = {normalized(titles[k]) for k in sources}
            if names & forbidden or len(names) != len(sources):
                continue
            forbidden.update(names)
        result.append(case)
        used_ids.add(identity)
        used_text.add(question)
        used_sets.add(sources)
        left[group] -= 1
        if not any(left.values()):
            break
    if any(left.values()):
        raise ValueError(f"Insufficient eligible questions: {left}")
    return result


def source_reuse(prior, held):
    previous = {k for row in prior for k in row["gold"]}
    stats = {}
    for group in sorted({q["group"] for q in held}):
        counts = Counter(len(previous.intersection(q["gold"])) for q in held if q["group"] == group)
        stats[group] = {str(k): counts[k] for k in sorted(counts)}
    return stats


def save(name, cases, pilot, docs=None):
    out = DATA / ("chain-" + name)
    out.mkdir(exist_ok=True)
    if docs is not None:
        write(out / "docs.jsonl", (docs[key] for key in sorted(docs)))
    else:
        shutil.copyfile(DATA / name / "docs.jsonl", out / "docs.jsonl")
    if len(cases) != SIZES[name]:
        raise ValueError("Unexpected chain cohort size")
    write(out / "pilot.jsonl", pilot)
    write(out / "questions.jsonl", cases)
    print(name, len(cases), "cases", len(pilot), "pilot", digest(out / "questions.jsonl"))


def prepare():
    import duckdb

    music = DATA / "musique"
    pilot = list(read(music / "pilot.jsonl"))
    prior = pilot + list(read(music / "questions.jsonl"))
    music_docs, all_cases = pool(read(fetch()))
    sample = new_cases(all_cases, {f"{n} hops": 150 for n in (2, 3, 4)}, prior)
    print("MuSiQue prior passage overlap", source_reuse(prior, sample))
    save("musique", sample, pilot)

    hotpot = DATA / "hotpot"
    hot_docs = {d["id"]: d["title"] for d in read(hotpot / "docs.jsonl")}
    hot_questions = list(read(hotpot / "questions.jsonl"))
    old = list(read(hotpot / "pilot.jsonl"))
    holdout = new_cases(
        hot_questions[3750:], {"*": SIZES["hotpot"]}, old + hot_questions[:3750], titles=hot_docs
    )
    save("hotpot", holdout, old)

    exclude = set(hot_docs.values())
    exclude.update(d["title"] for d in music_docs.values())
    exclude.update(d["title"] for d in read(DATA / "squad/docs.jsonl"))
    with duckdb.connect() as db:
        rows = db.execute(
            "select _id, question, answer, type, context, supporting_facts from read_parquet(?)",
            [str(fetch_twowiki())],
        ).fetchall()
    wiki_docs, wiki_cases = twowiki(rows)
    if (len(rows), len(wiki_docs), len(wiki_cases)) != (12576, 56687, 2751):
        raise ValueError("Unexpected 2Wiki development set")
    chosen = new_cases(
        wiki_cases,
        {"*": SIZES["twowiki"] + 20},
        titles={k: d["title"] for k, d in wiki_docs.items()},
        exclude=exclude,
    )
    save("twowiki", chosen[20:], chosen[:20], wiki_docs)


if __name__ == "__main__":
    prepare()
