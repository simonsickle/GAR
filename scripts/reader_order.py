"""Hold GAR retrieval fixed and move the verdict array behind the final answer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from gar import model, pipeline, retrieval, verification
from gar.metrics import answer_scores, normalize, paired, score
from gar.pipeline import LABELS, read
from gar.retrieval import Draft, load_documents
from gar.verification import AnswerFirstModel
from scripts.analyze import load, read_rows, verify, write_archive
from scripts.benchmark import digest


def task_fingerprint(rows):
    key = hashlib.sha256()
    for row in rows:
        old = row["runs"]["gar"]
        inputs = [row["case"]["id"], row["case"]["question"], old["drafts"], old["retrieved"]]
        key.update(json.dumps(inputs, sort_keys=True).encode())
    return key.hexdigest()


def run_reader(client, question, retrieved, proposals):
    """Only the same question, documents and hypotheses enter inference."""
    drafts = [Draft(**d) for d in proposals]
    answer, ids, judgments, call = read(client, question, retrieved, drafts)
    return {
        "answer": answer,
        "citations": ids,
        "verdicts": judgments,
        "call": asdict(call),
    }


def collect(source, target, dataset, client):
    folder = Path("data") / dataset
    meta, rows = load(source / dataset)
    cfg = meta["configuration"]
    if (
        cfg["model"] != client.model
        or cfg["seed"] != client.seed
        or cfg["docs_sha256"] != digest(folder / "docs.jsonl")
        or cfg["inference_source_sha256"]
        != {m.__name__: digest(Path(m.__file__)) for m in (model, pipeline, retrieval)}
    ):
        raise ValueError("Model, code or document mismatch with the original experiment")
    docs = {doc.id: doc for doc in load_documents(folder / "docs.jsonl")}
    config = {
        "dataset": dataset,
        "model": client.model,
        "seed": client.seed,
        "docs_sha256": cfg["docs_sha256"],
        "inputs_sha256": task_fingerprint(rows),
        "verifier_sha256": digest(Path(verification.__file__)),
        "n": len(rows),
        "order": ["status", "answer", "citations", "verdicts"],
    }
    target.mkdir(exist_ok=True, parents=True)
    manifest, path = target / "manifest.json", target / "predictions.jsonl"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Configuration changed. Choose a new output directory.")
    elif path.exists():
        raise ValueError("Missing verifier manifest")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")

    done = 0
    start = time.monotonic()
    with path.open("ab+") as handle:
        handle.seek(0)
        while line := handle.readline():
            if not line.endswith(b"\n"):
                handle.seek(-len(line), os.SEEK_CUR)
                handle.truncate()
                break
            if json.loads(line)["id"] != rows[done]["case"]["id"]:
                raise ValueError("Question order changed on resume")
            done += 1
        for i, row in enumerate(rows[done:], done + 1):
            old = row["runs"]["gar"]
            reading = run_reader(
                client, row["case"]["question"], [docs[k] for k in old["retrieved"]], old["drafts"]
            )
            item = {"id": row["case"]["id"], **reading}
            if reading["call"]["input_tokens"] != old["calls"][-1]["input_tokens"]:
                raise ValueError("Reader prompt size changed")
            handle.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
            speed = (time.monotonic() - start) / (i - done)
            if i == done + 1 or i % 10 == 0 or i == len(rows):
                remaining = (len(rows) - i) * speed / 3600
                print(
                    f"{dataset} {i}/{len(rows)} {speed:.2f}s/row ETA {remaining:.2f}h", flush=True
                )


def revised(row, change):
    old = row["runs"]["gar"]
    if (
        row["case"]["id"] != change["id"]
        or change["call"]["input_tokens"] != old["calls"][-1]["input_tokens"]
        or any(v["label"] not in LABELS for v in change["verdicts"])
    ):
        raise ValueError("Reader order experiment does not match the original pair")
    result = {**old, **{k: change[k] for k in ("answer", "citations", "verdicts")}}
    result["calls"] = [old["calls"][0], change["call"]]
    # Do not report the original end-to-end timing as a measurement of the new reader.
    result["seconds"] = change["call"]["seconds"]
    verify({"runs": {"gar": result}, "case": row["case"]}, 5)
    return result


def verdicts(rows, traces):
    totals = {name: {"n": 0, "matches_reference": 0, "matches_answer": 0} for name in LABELS}
    for row, trace in zip(rows, traces, strict=True):
        for guess, verdict in zip(trace["drafts"], trace["verdicts"], strict=True):
            item = totals[verdict["label"]]
            item["n"] += 1
            item["matches_reference"] += answer_scores(guess["answer"], row["case"]["answers"])[0]
            item["matches_answer"] += bool(trace["answer"]) and normalize(
                guess["answer"]
            ) == normalize(trace["answer"])
    return totals


def summarize(rows, changes, draws=5000):
    initial = [row["runs"]["gar"] for row in rows]
    updated = [revised(r, v) for r, v in zip(rows, changes, strict=True)]
    fields = ("em", "grounded_em", "verdict_conflict", "abstain")
    scores, out = {}, {"n": len(rows), "bootstrap_draws": draws}
    for name, traces in [("verdicts_first", initial), ("answer_first", updated)]:
        measured = [score(t, row["case"]) for row, t in zip(rows, traces, strict=True)]
        scores[name] = {key: [m[key] for m in measured] for key in fields}
        out[name] = {
            **{k: statistics.fmean(values) for k, values in scores[name].items()},
            "verdicts": verdicts(rows, traces),
            "reader_seconds": statistics.fmean(t["calls"][-1]["seconds"] for t in traces),
            "reader_output_tokens": statistics.fmean(
                t["calls"][-1]["output_tokens"] for t in traces
            ),
        }
    out["answer_first_minus_original"] = {
        k: paired(scores["answer_first"][k], scores["verdicts_first"][k], draws) for k in fields
    }
    return out


def export(source, change, out):
    meta, rows = load(source)
    config = json.loads((change / "manifest.json").read_text())
    changes = list(read_rows(change))
    cfg = meta["configuration"]
    if (
        config["inputs_sha256"] != task_fingerprint(rows)
        or config["order"] != ["status", "answer", "citations", "verdicts"]
        or any(config[k] != cfg[k] for k in ("model", "seed", "dataset", "docs_sha256", "n"))
    ):
        raise ValueError("Mismatched verifier inputs")
    summary = summarize(rows, changes)
    if out.resolve() == change.resolve():
        raise ValueError("Use a separate export directory")
    out.mkdir(parents=True, exist_ok=True)
    summary["trace_sha256"] = write_archive(out, changes)
    (out / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--source", type=Path, default=Path(".cache/runs"))
    parser.add_argument("--out", type=Path, default=Path(".cache/runs/order"))
    parser.add_argument(
        "--export", type=Path, help="Rescore saved outputs instead of calling the model"
    )
    args = parser.parse_args()
    if args.export:
        for name in ("hotpot", "squad"):
            result = export(args.source / name, args.out / name, args.export / name)
            print(name, result["answer_first_minus_original"]["em"])
    else:
        client = AnswerFirstModel(args.url)
        for name in ("hotpot", "squad"):
            collect(args.source, args.out / name, name, client)
