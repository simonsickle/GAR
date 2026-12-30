"""Verify and package local traces. Does not upload anything or call a model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from scripts.analyze import export, load
from scripts.ask import DEFAULT, SMALL
from scripts.contrasts import all_contrasts
from scripts.crossread import MODELS
from scripts.crossread import export as cross_export
from scripts.intervention import sample
from scripts.intervention import summarize as intervention_summary
from scripts.reader_order import export as order_export
from scripts.report import RUNS, render, report_data
from scripts.sensitivity import analyze
from scripts.spacing import export as spacing_export
from scripts.withheld import compare


def dataset_for(name):
    if name == "withheld":
        return "withheld"
    return "squad" if name in {"squad", "small_squad"} else "hotpot"


def validate_cohort(root):
    groups, configurations, initial = {}, {}, {}
    for name in RUNS:
        meta, rows = load(root / name)
        config = meta["configuration"]
        configurations[name] = config
        groups[name] = [row["case"]["id"] for row in rows]
        initial[name] = [row["runs"]["rag"]["retrieved"][:5] for row in rows]
        if name == "hybrid10" and any(
            row["runs"]["gar"]["retrieved"][:5] != original
            for row, original in zip(rows, initial["hybrid5"], strict=True)
        ):
            raise ValueError("GAR at ten passages did not preserve all five hybrid matches")
        if (
            config["model"] != (SMALL if name.startswith("small") else DEFAULT)
            or config["dataset"] != dataset_for(name)
            or config["inference_source_sha256"]
            != configurations["hotpot"]["inference_source_sha256"]
            or config["seed"] != 42
            or set(config["methods"])
            != (
                {"rag", "gar", "wide", "blind", "iterative"}
                if name in {"hotpot", "squad", "small", "small_squad", "withheld"}
                else {"rag", "gar"}
            )
        ):
            raise ValueError(f"Unexpected model or methods in {name}")
        if config["k"] != (10 if name == "hybrid10" else 5):
            raise ValueError(f"Unexpected retrieval budget for {name}")
        if name.startswith("hybrid") != ("hybrid" in config) or (name == "links") != (
            "links" in config
        ):
            raise ValueError(f"Retriever mismatch in {name}")
    if (
        len(groups["hotpot"]) != 1500
        or len(groups["squad"]) != 500
        or len(groups["withheld"]) != 229
        or not set(groups["withheld"]) <= set(groups["squad"])
        or configurations["withheld"]["docs"] != 1849
        or len(groups["repeat"]) != 750
        or set(groups["hotpot"]) & set(groups["repeat"])
        or any(groups[t] != groups["repeat"] for t in ("links", "hybrid5", "hybrid10", "small"))
        or groups["small_squad"] != groups["squad"]
        or initial["small"] != initial["repeat"]
        or initial["small_squad"] != initial["squad"]
        or initial["hybrid5"] != initial["hybrid10"]
        or configurations["hybrid5"]["hybrid"] != configurations["hybrid10"]["hybrid"]
        or configurations["hybrid5"]["hybrid"]["model"] != "Qwen3-Embedding-0.6B-Q8_0"
    ):
        raise ValueError("Check study population and follow-up overlap")
    path = root / "intervention"
    cases = [json.loads(line) for line in (path / "predictions.jsonl").read_text().splitlines()]
    probes = list(sample(Path("data/squad")))
    intervention = json.loads((path / "manifest.json").read_text())
    if (
        len(cases) != 80
        or any(
            intervention[key] != configurations["squad"][key]
            for key in ("seed", "model", "docs_sha256", "questions_sha256")
        )
        or [(r["id"], r["question"], r["doc"], r["original"], r["changed"]) for r in cases]
        != [
            (case["id"], case["question"], doc.id, case["answers"][0], changed)
            for case, doc, changed in probes
        ]
        or len({r["id"] for r in cases}) != 80
        or set(groups["squad"]) & {r["id"] for r in cases}
        or json.loads((path / "summary.json").read_text()) != intervention_summary(cases)
    ):
        raise ValueError("Intervention counts did not reconcile")


def package(raw, final, full):
    validate_cohort(raw)
    if raw.resolve() == final.resolve():
        raise ValueError("Pick a different directory to package results")
    for name in RUNS:
        print(f"Checking {name}", flush=True)
        dataset = dataset_for(name)
        export(
            raw / name,
            final / name,
            data=Path("data") / dataset,
            full=full and not name.startswith("hybrid"),
        )
    path = final / "intervention"
    path.mkdir(exist_ok=True, parents=True)
    for file in ("manifest.json", "predictions.jsonl", "summary.json"):
        shutil.copyfile(raw / "intervention" / file, path / file)
    for name in ("hotpot", "squad"):
        order_export(final / name, raw / "order" / name, final / "order" / name)
        result = analyze(final / name, Path("data") / name)
        (final / name / "sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    for reader in MODELS:
        cross_export(final, raw / "cross", final / "cross", reader)
    spacing_export(raw, final, full=full)
    missing = compare(final / "squad", final / "withheld")
    (final / "withheld" / "comparison.json").write_text(json.dumps(missing, indent=2) + "\n")
    validate_cohort(final)
    (final / "contrasts.json").write_text(json.dumps(all_contrasts(final), indent=2) + "\n")
    (final / "index.html").write_text(render(report_data(final)))
    print("Wrote", final / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(".cache/runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--full", action="store_true", help="Repeat all lexical searches as well")
    args = parser.parse_args()
    package(args.raw, args.out, args.full)
