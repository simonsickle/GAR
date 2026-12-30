"""Verify paired traces and reproduce scorecards without contacting a model."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from gar.links import LinkedIndex
from gar.loop import LOOP_METHODS
from gar.metrics import aggregate, paired, score
from gar.retrieval import Draft, Index, Search, load_documents
from scripts.benchmark import digest
from scripts.loop_audit import loop_counts, verify_loop

COMPARISONS = ("em", "f1", "all_retrieved", "grounded_em")
LABELS = {
    "rag": "RAG",
    "wide": "RAG · 10",
    "gar": "GAR",
    "blind": "Blind reader",
    "iterative": "Iterative RAG",
    "igar": "Iterative GAR",
    "matched-rag": "Matched RAG",
    "refine-rag": "RAG with follow-up",
}


def read_rows(directory: Path):
    path = directory / "predictions.jsonl"
    if not path.exists():
        path = path.with_suffix(".jsonl.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def load(directory: Path, *, partial: bool = False):
    metadata = json.loads((directory / "manifest.json").read_text())
    config = metadata["configuration"]
    rows = list(read_rows(directory))
    ids = {r["case"]["id"] for r in rows}
    if (
        not rows
        or len(ids) != len(rows)
        or any(set(r["runs"]) != set(config["methods"]) for r in rows)
    ):
        raise ValueError("Missing, incomplete, or duplicated pairs")
    if not partial and len(rows) != config["n"]:
        raise ValueError(f"Run incomplete: {len(rows)}/{config['n']}")
    for method in set(config["methods"]).intersection(LOOP_METHODS):
        budget = config.get("loop", {}).get("max_rounds")
        early = config.get("loop", {}).get("early_stop")
        if (
            not budget
            or type(early) is not bool
            or any(
                row["runs"][method].get("max_rounds") != budget
                or row["runs"][method].get("early_stop") is not early
                for row in rows
            )
        ):
            raise ValueError("Loop settings differ from the manifest")
    return metadata, rows


def verify(row, k: int, index: Index | None = None, *, repeat_search=False):
    case = row["case"]
    runs = row["runs"]
    if "gar" in runs and "blind" in runs:
        for key in ["retrieved", "drafts", "searches"]:
            if runs["gar"][key] != runs["blind"][key]:
                raise ValueError(f"Blind control has different {key}")
    for name, trace in runs.items():
        hits = trace["retrieved"]
        if (
            trace["method"] != name
            or len(hits) != len(set(hits))
            or len(hits) > (2 * k if name == "wide" else k)
            or (index and not set(hits) <= index.docs.keys())
        ):
            raise ValueError("Invalid final context")
        if not set(trace["citations"]) <= set(hits) or bool(trace["answer"]) != bool(
            trace["citations"]
        ):
            raise ValueError("Citation mismatch")
        if any(not set(v["sources"]) <= set(hits) for v in trace["verdicts"]):
            raise ValueError("Invalid verdict citations")
        if name in LOOP_METHODS:
            verify_loop(case, trace, k, index, repeat_search=repeat_search)
            if "rag" in runs and trace["searches"][0]["hits"][:k] != runs["rag"]["retrieved"]:
                raise ValueError("Different question results in loop")
            continue
        should_draft = name in {"gar", "iterative", "blind"}
        should_verify = name in {"gar", "iterative"}
        expected_stages = ["draft"] if should_draft else []
        if hits:
            expected_stages.append("verify" if should_verify else "answer")
        if (
            [c["stage"] for c in trace["calls"]] != expected_stages
            or len(trace["verdicts"]) != (3 if should_verify and hits else 0)
            or len(trace["drafts"]) != (3 if should_draft else 0)
        ):
            raise ValueError("Missing generation stages")
        searches = [Search(**s) for s in trace["searches"]]
        if len(searches) != (7 if should_draft else 1) or searches[0].query != case["question"]:
            raise ValueError("Unexpected query order")
        if "rag" in runs and searches[0].hits[:k] != runs["rag"]["retrieved"]:
            raise ValueError("Methods did not start from the same question results")
        if should_draft:
            protected = searches[0].hits[: k // 2]
            if hits[: len(protected)] != protected:
                raise ValueError("Lost a protected question match")
        if name == "iterative" and trace["initial"] != searches[0].hits[:k]:
            raise ValueError("Iterative reader did not see the initial search")
        if name != "iterative" and trace["initial"]:
            raise ValueError("Unexpected pre-draft evidence")
        if index and name != "blind":
            proposals = [Draft(**d) for d in trace["drafts"]]
            budget = k * 2 if name == "wide" else k
            if repeat_search:
                docs, fresh = index.retrieve(case["question"], proposals, budget)
                if fresh != searches or [doc.id for doc in docs] != hits:
                    raise ValueError(f"Retrieval failed to reproduce on {case['id']}/{name}")
            elif proposals:
                if [d.id for d in index.fuse(searches, proposals, budget)] != hits:
                    raise ValueError("Fusion did not reproduce")
            elif hits != searches[0].hits[:budget]:
                raise ValueError("Unexpected single-query results")


def retry_replay(observations, draws):
    """Select using only RAG's abstention. Charge the full cost of both calls on retry."""
    retry = [o for o in observations if o["rag"]["abstain"]]
    final = [o["gar"] if o["rag"]["abstain"] else o["rag"] for o in observations]
    seconds = [
        o["rag"]["seconds"] + (o["gar"]["seconds"] if o["rag"]["abstain"] else 0)
        for o in observations
    ]
    return {
        "n": len(observations),
        "retries": len(retry),
        "recovered": sum(o["gar"]["em"] for o in retry),
        "new_misses": sum(1 - o["gar"]["em"] for o in retry if not o["gar"]["abstain"]),
        "still_blank": sum(o["gar"]["abstain"] for o in retry),
        "em": statistics.fmean(v["em"] for v in final),
        "seconds": statistics.fmean(seconds),
        "p95": sorted(seconds)[(95 * len(seconds) - 1) // 100],
        "retry_minus_gar": paired(
            [v["em"] for v in final], [o["gar"]["em"] for o in observations], draws
        ),
    }


def summarize(rows, methods, draws=5000):
    observations = []
    per_group = defaultdict(list)
    movement = defaultdict(list)
    for row in rows:
        q = row["case"]
        values = {name: score(trace, q) for name, trace in row["runs"].items()}
        observations.append(values)
        per_group[q["group"]].append(values)
        if "gar" in values and "rag" in values and q["gold"]:
            labels = ("partial", "complete")
            change = [labels[values[m]["all_retrieved"]] for m in ("rag", "gar")]
            movement["_to_".join(change)].append(values)

    def totals(items):
        return {name: aggregate([pair[name] for pair in items]) for name in methods}

    removed = all(not row["case"]["answers"] for row in rows)

    def compare(treatment):
        comparisons = {}
        for control in methods:
            if control == treatment:
                continue
            comparison = {}
            for metric in ("abstain",) if removed else COMPARISONS:
                present = [o for o in observations if metric in o[control]]
                if present:
                    comparison[metric] = paired(
                        [o[treatment][metric] for o in present],
                        [o[control][metric] for o in present],
                        draws,
                    )
            comparisons[control] = comparison
        return comparisons

    extra = {}
    if set(LOOP_METHODS).intersection(methods):
        extra["loops"] = loop_counts(rows, methods)
    if "igar" in methods:
        extra["igar_minus"] = compare("igar")
    return {
        **extra,
        "outcome": "abstention" if removed else "exact answer",
        "scores": totals(observations),
        "groups": {key: totals(items) for key, items in sorted(per_group.items())},
        "retrieval_changes": {key: totals(items) for key, items in sorted(movement.items())},
        "gar_minus": compare("gar") if "gar" in methods else {},
        "controls_minus_rag": {
            m: paired(
                [x[m]["em"] for x in observations], [x["rag"]["em"] for x in observations], draws
            )
            for m in ("blind", "iterative", "wide")
            if m in methods and "rag" in methods and not removed
        },
        "bootstrap_draws": draws,
        "retry": retry_replay(observations, draws)
        if {"rag", "gar"} <= set(methods) and all(row["case"]["answers"] for row in rows)
        else None,
    }


def probe_replay(rows, index: Index, k: int):
    """Only checks retrieval. Final answers for these counterfactual searches are unknown."""
    modes = {"one": (1, True), "support_only": (3, False), "all": (3, True)}
    scores = defaultdict(list)
    for row in rows:
        gold = set(row["case"]["gold"])
        if not gold:
            continue
        trace = row["runs"]["gar"]
        searches = [Search(**s) for s in trace["searches"]]
        drafts = [Draft(**d) for d in trace["drafts"]]
        for label, (count, checks) in modes.items():
            hits = {d.id for d in index.fuse(searches, drafts[:count], k, use_checks=checks)}
            scores[label].append(int(gold <= hits))
        original = searches[0]
        scores["question"].append(int(gold <= set(original.hits[:k])))
        title_only = index.fuse([original] * 3, [Draft("", original.query, "")], k)
        scores["titles"].append(int(gold <= {d.id for d in title_only}))
    return {label: statistics.fmean(items) for label, items in scores.items()}


def write_archive(out: Path, rows):
    path = out / "predictions.jsonl.gz"
    with gzip.GzipFile(str(path), "wb", compresslevel=6, mtime=0) as stream:
        for r in rows:
            stream.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(directory: Path, out: Path, *, data: Path | None = None, full=False, draws=5000):
    metadata, rows = load(directory)
    config = metadata["configuration"]
    if directory.resolve() == out.resolve():
        raise ValueError("Keep raw traces and analyzed exports in separate directories")
    if full and "hybrid" in config:
        raise ValueError(
            "Full BM25 replay is only available for lexical runs. Omit --full for hybrid."
        )
    if full and not data:
        raise ValueError("Supply --data to repeat retrieval")
    index = None
    if data:
        if digest(data / "docs.jsonl") != config["docs_sha256"]:
            raise ValueError("Mismatched corpus")
        questions = next(
            (
                p
                for p in [data / "questions.jsonl", data / "pilot.jsonl"]
                if p.is_file() and digest(p) == config["questions_sha256"]
            ),
            None,
        )
        if not questions:
            raise ValueError("Mismatched questions")
        cases = [json.loads(line) for line in questions.read_text().splitlines()]
        start = config["start"]
        if [row["case"] for row in rows] != cases[start : start + len(rows)]:
            raise ValueError("Unexpected question order or changed labels")
        cls = LinkedIndex if "links" in config else Index
        index = cls(load_documents(data / "docs.jsonl"))
    try:
        for row in rows:
            verify(row, config["k"], index, repeat_search=full)
        report = summarize(rows, config["methods"], draws)
        if index and "gar" in config["methods"] and report["outcome"] == "exact answer":
            report["retrieval_ablation"] = probe_replay(rows, index, config["k"])
    finally:
        if index:
            index.db.close()
    out.mkdir(parents=True, exist_ok=True)
    report["trace_sha256"] = write_archive(out, rows)
    for filename, obj in (("summary", report), ("manifest", metadata)):
        (out / f"{filename}.json").write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
    with (out / "scores.csv").open("w", newline="") as dest:
        columns = [
            "method",
            "n",
            "em",
            "f1",
            "all_retrieved",
            "grounded_em",
            "abstain",
            "input_tokens",
            "output_tokens",
            "seconds",
            "p50",
            "p95",
        ]
        if report["outcome"] == "abstention":
            columns = [c for c in columns if c not in COMPARISONS]
        writer = csv.DictWriter(dest, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for name, values in report["scores"].items():
            writer.writerow({"method": name, **values})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with manifest and JSONL or JSONL.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Verify corpus and replay search fusion")
    parser.add_argument("--full", action="store_true", help="Also re-run every BM25 search")
    args = parser.parse_args()
    report = export(args.run, args.out, data=args.data, full=args.full)
    for name, values in report["scores"].items():
        if report["outcome"] == "abstention":
            print(f"{name:10} n={values['n']} abstained {values['abstain']:.1%}")
            continue
        print(
            f"{name:10} n={values['n']} EM {values['em']:.1%} F1 {values['f1']:.1%} "
            f"mean {values['seconds']:.2f}s"
        )
