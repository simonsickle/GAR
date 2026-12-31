"""Build a self-contained evidence explorer for the completed iterative trials."""

from __future__ import annotations

import base64
import gzip
import json
from collections import defaultdict
from pathlib import Path

from gar.metrics import aggregate, score
from gar.pipeline import PASSAGE_CHARS
from gar.retrieval import load_documents
from scripts.analyze import load, verify
from scripts.benchmark import digest
from scripts.iteration_results import DATA, PREVIOUS, previous_withheld, read_json
from scripts.iteration_stats import metrics
from scripts.iteration_study import ROOT, TRIALS
from scripts.loop_audit import prefix

TEMPLATES = ROOT / "report/iterations"
DISPLAY = ("hotpot", "musique", "squad", "small", "withheld")
ORDER = ("rag", "gar", "iterative", "refine-rag", "matched-rag", "igar")
EARLY = {
    # Browser label, statistical comparison, recorded method, optional prefix cap.
    "once": ("draft_once", "igar", 1),
    "early": ("draft_early", "igar", None),
    "question-once": ("question_once", "refine-rag", 1),
    "question-early": ("question_early", "refine-rag", None),
}


def proposals(drafts, searches, verdicts=()):
    result = []
    for i, draft in enumerate(drafts):
        entry = dict(draft)
        if searches:
            support, check = searches[2 * i : 2 * i + 2]
            entry.update(queries=[support["query"], check["query"]])
        if verdicts:
            entry.update(verdicts[i])
        result.append(entry)
    return result


def brief(trace, case, needed):
    """Keep every passage shown and the actual query text. Full rank lists stay in JSONL."""
    scores = score(trace, case)
    data = {key: trace[key] for key in ("answer", "citations", "retrieved", "initial")}
    data.update(
        {
            key: scores.get(key)
            for key in ("em", "f1", "all_retrieved", "grounded_em", "abstain", "outside")
        }
    )
    data["seconds"] = round(scores["seconds"], 4)
    data["tokens"] = scores["input_tokens"] + scores["output_tokens"]
    data["drafts"] = proposals(trace["drafts"], trace["searches"][1:], trace["verdicts"])
    needed.update(trace["retrieved"])
    needed.update(trace["initial"])
    if "rounds" in trace:
        data["stop"] = trace["stop"]
        steps = []
        for step in trace["rounds"]:
            needed.update(step["retrieved"])
            item = {
                key: step[key]
                for key in (
                    "stage",
                    "retrieved",
                    "retained",
                    "facts",
                    "transition",
                    "bridges",
                )
            }
            item["elapsed"] = round(step["elapsed"], 4)
            item["lookups"] = proposals(step["lookups"], step["searches"])
            steps.append(item)
        data["rounds"] = steps
    return data


def verified(root, name):
    directory = root / name
    summary = read_json(directory / "summary.json")
    if digest(directory / "predictions.jsonl.gz") != summary["trace_sha256"]:
        raise ValueError(f"Modified archive in {name}")
    meta, rows = load(directory)
    config = meta["configuration"]
    if digest(DATA / config["dataset"] / "docs.jsonl") != config["docs_sha256"]:
        raise ValueError(f"Modified passage file in {name}")
    for row in rows:
        verify(row, config["k"])
    return config, rows, summary


def coverage(cases, control):
    """Descriptive switches only. Both the final context and the reader can change."""
    groups = {
        key: {"n": 0, "wins": 0, "losses": 0, "igar_exact": 0, "control_exact": 0}
        for key in ("gained", "lost", "both", "neither")
    }
    states = {(1, 0): "gained", (0, 1): "lost", (1, 1): "both", (0, 0): "neither"}
    for case in cases:
        after, before = case["runs"]["igar"], case["runs"][control]
        group = groups[states[after["all_retrieved"], before["all_retrieved"]]]
        group["n"] += 1
        group["wins"] += after["em"] > before["em"]
        group["losses"] += after["em"] < before["em"]
        group["igar_exact"] += after["em"]
        group["control_exact"] += before["em"]
    return groups


def make_experiment(root, name, analysis, needed):
    config, rows, summary = verified(root, name)
    diagnostic = read_json(root / name / "diagnostics.json")
    removed = name == "withheld"
    alt = None
    original = {}
    scores = summary["scores"]
    comparisons = summary["igar_minus"]
    if name == "hotpot":
        _, alt, _ = verified(root, "early")
        study = analysis["attribution"]
        for key, (condition, method, cap) in EARLY.items():
            scores[key] = study["scores"][condition]
            comparisons[key] = study["contrasts"]["draft_loop_minus_" + condition]
            for group, values in summary["groups"].items():
                subset = [row for row in alt if row["case"]["group"] == group]
                values[key] = aggregate(metrics(subset, method, cap))
    if removed:
        alt = previous_withheld(config)
        previous = load(PREVIOUS / "squad")[1]
        original = {r["case"]["id"]: r["case"] for r in previous}
        scores = analysis["missing_source"]["scores"]
        comparisons = {
            k: {"abstain": v} for k, v in analysis["missing_source"]["igar_minus"].items()
        }
    supplemental = analysis.get("controls", {}).get("igar_minus_refine", {})
    extra_rows = None
    if name in supplemental:
        other_config, extra_rows, extra = verified(root / "controls", name)
        if other_config != dict(config, methods=["refine-rag"]) or len(rows) != len(extra_rows):
            raise ValueError("Wrong settings for RAG with follow-up")
        extra_score = extra["scores"]["refine-rag"]
        if removed:
            extra_score["blank"] = sum(not r["runs"]["refine-rag"]["answer"] for r in extra_rows)
        scores["refine-rag"] = extra_score
        comparisons["refine-rag"] = supplemental[name]
        for group, values in summary["groups"].items():
            values["refine-rag"] = extra["groups"][group]["refine-rag"]
    cases = []
    dataset = config["dataset"]
    for i, row in enumerate(rows):
        question = row["case"]
        needed[dataset].update(question["gold"])
        runs = dict(row["runs"])
        case = dict(question)
        if extra_rows:
            if extra_rows[i]["case"] != question:
                raise ValueError("Unpaired follow-up control")
            runs.update(extra_rows[i]["runs"])
        if alt is not None:
            other = alt[i]
            if other["case"] != question:
                raise ValueError("Unpaired controls")
            if removed:
                for key in ("rag", "gar", "iterative"):
                    runs[key] = other["runs"][key]
                before = original[question["id"]]
                case["removed"] = {"answers": before["answers"], "id": before["gold"][0]}
                needed["squad"].update(before["gold"])
            else:
                for key, (_, method, cap) in EARLY.items():
                    saved = other["runs"][method]
                    runs[key] = prefix(saved, cap) if cap else saved
        case["runs"] = {key: brief(trace, question, needed[dataset]) for key, trace in runs.items()}
        cases.append(case)
    return {
        "dataset": dataset,
        "model": config["model"],
        "docs": config["docs"],
        "n": len(cases),
        "supplemental": name in supplemental,
        "keys": [k for k in (*ORDER, *EARLY) if k in scores],
        "scores": scores,
        "comparisons": comparisons,
        "groups": summary["groups"] if not removed else {},
        "depth": diagnostic["depth"]["igar"],
        "usage": diagnostic["usage"],
        "coverage": {} if removed else {k: coverage(cases, k) for k in scores if k != "igar"},
        "cases": cases,
    }


def payload(root, display=DISPLAY):
    analysis = read_json(root / "analysis.json")
    needed = defaultdict(set)
    experiments = {name: make_experiment(root, name, analysis, needed) for name in display}
    documents = {}
    for dataset, keys in needed.items():
        documents[dataset] = {
            d.id: [d.title, d.text[:PASSAGE_CHARS]]
            for d in load_documents(DATA / dataset / "docs.jsonl")
            if d.id in keys
        }
        if set(documents[dataset]) != keys:
            raise ValueError(f"Missing source text for {dataset}")
    return {"experiments": experiments, "sources": documents, "analysis": analysis}


def render(content):
    raw = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")
    return (
        (TEMPLATES / "index.html")
        .read_text()
        .replace("/*STYLE*/", (TEMPLATES / "study.css").read_text())
        .replace("/*CODE*/", (TEMPLATES / "study.js").read_text())
        .replace("__COMPRESSED__", packed)
    )


def build(root: Path, *, display=DISPLAY):
    data = payload(root, display)
    for key in display:
        if data["experiments"][key]["n"] != TRIALS[key].n:
            raise ValueError(f"Incomplete study in {key}")
    breakdown = {k: v["coverage"] for k, v in data["experiments"].items() if v["coverage"]}
    (root / "coverage.json").write_text(
        json.dumps(breakdown, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (root / "index.html").write_text(render(data), encoding="utf-8")
    from scripts.iteration_chart import chart

    (root / "comparison.svg").write_text(chart(data["experiments"]["hotpot"]), encoding="utf-8")
