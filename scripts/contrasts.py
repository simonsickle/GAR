"""Compare retrievers on the same rows, keeping both readers paired within a question."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gar.metrics import paired, score
from scripts.analyze import load

METRICS = ("em", "all_retrieved", "grounded_em")
CONTRASTS = (
    ("links", "repeat"),
    ("hybrid5", "repeat"),
    ("hybrid10", "hybrid5"),
    ("small", "repeat"),
    ("small_squad", "squad"),
)


def outcome(rows):
    results = []
    for row in rows:
        scores = {name: score(row["runs"][name], row["case"]) for name in ("gar", "rag")}
        scores["gar_minus_rag"] = {k: scores["gar"][k] - scores["rag"][k] for k in METRICS}
        results.append(scores)
    return results


def contrast(test, control, *, draws=5000):
    if [q["case"] for q in test] != [q["case"] for q in control]:
        raise ValueError("Comparisons require identical questions, labels and order")
    compared = {
        "n": len(test),
        "identical_drafts": sum(
            t["runs"]["gar"]["drafts"] == c["runs"]["gar"]["drafts"]
            for t, c in zip(test, control, strict=True)
        ),
    }
    first, second = outcome(test), outcome(control)
    for reader in ("rag", "gar", "gar_minus_rag"):
        compared[reader] = {}
        for key in METRICS:
            # In the third contrast a question can contribute any number from -2 to +2.
            x = [r[reader][key] for r in first]
            y = [r[reader][key] for r in second]
            stats = paired(x, y, draws)
            if reader == "gar_minus_rag":
                stats.pop("p_exact", None)
            compared[reader][key] = stats
    return compared


def all_contrasts(root):
    return {
        f"{test}_vs_{control}": contrast(load(root / test)[1], load(root / control)[1])
        for test, control in CONTRASTS
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(all_contrasts(args.root), indent=2))
