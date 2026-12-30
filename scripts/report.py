"""Package results as one offline HTML file. No model server is required to view it."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

from gar.metrics import score
from gar.pipeline import PASSAGE_CHARS
from gar.retrieval import load_documents
from scripts.analyze import load, read_rows, summarize, verify
from scripts.benchmark import digest
from scripts.reader_order import revised
from scripts.spacing import compare as spacing_compare

ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    "hotpot",
    "squad",
    "repeat",
    "links",
    "hybrid5",
    "hybrid10",
    "small",
    "small_squad",
    "withheld",
)


def compact_trace(trace, case):
    metrics = score(trace, case)
    item = {key: trace[key] for key in ("answer", "retrieved", "citations")}
    item["exact"] = metrics["em"]
    item["joint"] = metrics.get("grounded_em")
    item["found"] = metrics.get("all_retrieved")
    item["seconds"] = round(metrics["seconds"], 3)
    item["tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
    if trace["method"] == "gar":
        # Display ranks after inference. The benchmark labels never participate in ranking.
        lists = [search["hits"] for search in trace["searches"]] + [trace["retrieved"]]
        item["ranks"] = [
            [hits.index(key) + 1 if key in hits else None for key in case["gold"]] for hits in lists
        ]
    if trace["verdicts"]:
        item["guesses"] = [
            {
                **d,
                **verdict,
                "support_query": trace["searches"][i * 2 + 1]["query"],
                "independent_query": trace["searches"][i * 2 + 2]["query"],
            }
            for i, (d, verdict) in enumerate(zip(trace["drafts"], trace["verdicts"], strict=True))
        ]
        item["outside"] = metrics.get("outside", 0)
        item["conflict"] = metrics["verdict_conflict"]
    return item


def add_spacing(reports, source, rows, needed):
    """Attach the corresponding replay to each affected primary question."""
    if not (source / "comparison.json").is_file():
        return
    report = reports["hotpot"]
    examples = {e["id"]: e for e in report["examples"]}
    summary = json.loads((source / "summary.json").read_text())
    if digest(source / "predictions.jsonl.gz") != summary["trace_sha256"]:
        raise ValueError("Modified spacing archive")
    _, repeats = load(source)
    comparison = json.loads((source / "comparison.json").read_text())
    if comparison != spacing_compare(rows, repeats):
        raise ValueError("Spacing summary does not reproduce")
    report["spacing"] = comparison
    for row in repeats:
        verify(row, report["meta"]["k"])
        q = row["case"]
        methods = {}
        for key, trace in row["runs"].items():
            methods[key] = compact_trace(trace, q)
            needed.update(trace["retrieved"])
        examples[q["id"]]["spacing"] = {"question": q["question"], "runs": methods}


def report_data(results: Path, preview=False):
    reports, documents, probes = {}, {}, None
    needed = {"hotpot": set(), "squad": set(), "withheld": set()}
    for name in RUNS:
        source = results / name
        if preview and not (source / "manifest.json").exists():
            continue
        meta, rows = load(source, partial=preview)
        config = meta["configuration"]
        if preview and not (source / "summary.json").exists():
            summary = summarize(rows, config["methods"], draws=500)
        else:
            summary = json.loads((source / "summary.json").read_text())
            if digest(source / "predictions.jsonl.gz") != summary["trace_sha256"]:
                raise ValueError(f"Trace checksum mismatch in {source}")
        dataset = config["dataset"]
        if digest(ROOT / "data" / dataset / "docs.jsonl") != config["docs_sha256"]:
            raise ValueError("Wrong version of document collection")
        examples = []
        for row in rows:
            verify(row, config["k"])
            q = row["case"]
            needed[dataset].update(q["gold"])
            methods = {}
            for key, trace in row["runs"].items():
                methods[key] = compact_trace(trace, q)
                needed[dataset].update(trace["retrieved"])
                needed[dataset].update(trace["initial"])
                if trace["initial"]:
                    methods[key]["initial"] = trace["initial"]
            examples.append({**q, "runs": methods})
        reports[name] = {"summary": summary, "meta": config, "examples": examples}
        if name == "hotpot":
            add_spacing(reports, results / "spacing", rows, needed[dataset])
        check = results / "order" / name
        if (check / "summary.json").is_file():
            order = json.loads((check / "summary.json").read_text())
            if digest(check / "predictions.jsonl.gz") != order["trace_sha256"]:
                raise ValueError("Modified verification-order archive")
            reports[name]["order"] = order
            for change, row, example in zip(read_rows(check), rows, examples, strict=True):
                alternative = revised(row, change)
                metrics = score(alternative, row["case"])
                example["alternate"] = {
                    **{k: change[k] for k in ("answer", "citations", "verdicts")},
                    "exact": metrics["em"],
                    "conflict": metrics["verdict_conflict"],
                }
        if name == "withheld":
            original = {r["id"]: r for r in reports["squad"]["examples"]}
            for row in examples:
                before = original[row["id"]]
                row["original_answers"] = before["answers"]
                row["original_doc"] = before["gold"][0]
            if (source / "comparison.json").exists():
                reports[name]["comparison"] = json.loads((source / "comparison.json").read_text())
    if not reports:
        raise ValueError("No completed rows")
    if (results / "intervention" / "summary.json").exists():
        source = results / "intervention"
        rows = [
            json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()
        ]
        needed["squad"].update(q["doc"] for q in rows)
        probes = {"summary": json.loads((source / "summary.json").read_text()), "examples": rows}
    elif not preview:
        raise ValueError("Missing intervention run")
    for dataset, ids in needed.items():
        if ids:
            docs = load_documents(ROOT / "data" / dataset / "docs.jsonl")
            documents[dataset] = {
                doc.id: [doc.title, doc.text[:PASSAGE_CHARS]] for doc in docs if doc.id in ids
            }
            if set(documents[dataset]) != ids:
                raise ValueError("Incomplete document map")
    readers = {}
    for name in ("qwen4", "small"):
        path = results / "cross" / name
        if (path / "summary.json").is_file():
            info = json.loads((path / "summary.json").read_text())
            if digest(path / "predictions.jsonl.gz") != info["trace_sha256"]:
                raise ValueError("Modified crossover archive")
            readers[name] = info
    return {
        "reports": reports,
        "documents": documents,
        "intervention": probes,
        "readers": readers,
        "preview": preview,
    }


def render(payload) -> str:
    template = ROOT / "report"
    html = (template / "index.html").read_text()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    packed = base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0)).decode()
    return (
        html.replace("/*STYLE*/", (template / "report.css").read_text())
        .replace("/*CODE*/", (template / "report.js").read_text())
        .replace("__COMPRESSED__", packed)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/index.html"))
    parser.add_argument(
        "--preview", action="store_true", help="Allow a clearly marked partial draft"
    )
    args = parser.parse_args()
    if args.preview and args.out.resolve() == ROOT / "results/index.html":
        parser.error("Use --out for preview files to protect the final report")
    html = render(report_data(args.results, args.preview))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(html)
    print(f"{args.out} ({len(html) / 1e6:.1f} MB)")
