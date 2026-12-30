"""Secondary uncertainty check. Keep questions sharing any source title together."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from gar.metrics import score
from gar.retrieval import load_documents
from scripts.analyze import load
from scripts.benchmark import digest


def clusters(questions, titles):
    """Connected components of the question-to-annotated-title graph."""
    parents = list(range(len(questions)))

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    previous = {}
    for i, case in enumerate(questions):
        for doc in case["gold"]:
            title = titles[doc]
            if title in previous:
                parents[root(i)] = root(previous[title])
            previous[title] = i
    groups = defaultdict(list)
    for i in range(len(questions)):
        groups[root(i)].append(i)
    return list(groups.values())


def clustered_interval(values, groups, draws=5000):
    # Resample whole components, retaining each drawn component's multiplicity.
    sums = [(sum(values[i] for i in group), len(group)) for group in groups]
    rng = random.Random(20261230)
    distribution = []
    for _ in range(draws):
        totals, weights = zip(*rng.choices(sums, k=len(sums)))
        distribution.append(sum(totals) / sum(weights))
    distribution.sort()
    return {
        "n": len(values),
        "clusters": len(groups),
        "largest": max(map(len, groups)),
        "draws": draws,
        "difference": sum(values) / len(values),
        "ci95": [distribution[int(0.025 * draws)], distribution[int(0.975 * draws) - 1]],
    }


def analyze(run: Path, data: Path):
    meta, rows = load(run)
    docs = data / "docs.jsonl"
    if digest(docs) != meta["configuration"]["docs_sha256"]:
        raise ValueError("Wrong source corpus")
    titles = {d.id: d.title for d in load_documents(docs)}
    groups = clusters([r["case"] for r in rows], titles)
    pairs = [{key: score(r["runs"][key], r["case"])["em"] for key in ("gar", "rag")} for r in rows]
    return clustered_interval([p["gar"] - p["rag"] for p in pairs], groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.data), indent=2))
