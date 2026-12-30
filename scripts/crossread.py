"""Feed the same ordinary reader three saved rankings, without any proposed answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

from gar import LocalModel, load_documents
from gar.metrics import aggregate, paired, score
from gar.pipeline import read
from scripts.analyze import load, write_archive
from scripts.ask import DEFAULT, SMALL
from scripts.benchmark import check_resume, digest

MODELS = {"qwen4": DEFAULT, "small": SMALL}
RANKINGS = ("question", "qwen4", "small")


def pair_inputs(root):
    large_meta, large = load(root / "repeat")
    small_meta, small = load(root / "small")
    first, second = large_meta["configuration"], small_meta["configuration"]
    if (
        first["docs_sha256"] != second["docs_sha256"]
        or first["model"] != DEFAULT
        or second["model"] != SMALL
        or first["n"] != 750
        or first["inference_source_sha256"] != second["inference_source_sha256"]
    ):
        raise ValueError("Unexpected source run for the search-only comparison")
    inputs = []
    for a, b in zip(large, small, strict=True):
        q = a["case"]
        rankings = {
            "question": a["runs"]["rag"]["retrieved"],
            "qwen4": a["runs"]["gar"]["retrieved"],
            "small": b["runs"]["gar"]["retrieved"],
        }
        if (
            q != b["case"]
            or rankings["question"] != b["runs"]["rag"]["retrieved"]
            or any(len(set(ids)) != 5 or len(ids) != 5 for ids in rankings.values())
        ):
            raise ValueError("Search-only comparison is not aligned")
        inputs.append((q, rankings))
    return first, inputs, {"qwen4": large, "small": small}


def config_for(base, inputs, reader):
    identity = hashlib.sha256()
    for case, rankings in inputs:
        identity.update(json.dumps([case["question"], rankings], sort_keys=True).encode())
    return {
        "model": MODELS[reader],
        "seed": base["seed"],
        "dataset": "hotpot",
        "k": 5,
        "n": len(inputs),
        "methods": list(RANKINGS),
        "docs_sha256": base["docs_sha256"],
        "inputs_sha256": identity.hexdigest(),
    }


def answers(model, question, rankings, docs, order):
    results = {}
    for name in order:
        ids = rankings[name]
        answer, citations, _, call = read(model, question, [docs[i] for i in ids], [])
        results[name] = {
            "answer": answer,
            "citations": citations,
            "retrieved": ids,
            "drafts": [],
            "calls": [asdict(call)],
            "seconds": call.seconds,
        }
    return results


def collect(root, out, model):
    reader = next((name for name, alias in MODELS.items() if alias == model.model), None)
    if reader is None:
        raise ValueError("Start the pinned Qwen4 or Qwen3.5-4B server")
    base, inputs, _ = pair_inputs(root)
    docs_file = Path("data/hotpot/docs.jsonl")
    if base["docs_sha256"] != digest(docs_file) or model.seed != base["seed"]:
        raise ValueError("Corpus or seed has changed")
    docs = {d.id: d for d in load_documents(docs_file)}
    path, done = check_resume(
        out / reader, config_for(base, inputs, reader), [q for q, _ in inputs]
    )
    start = time.monotonic()
    with path.open("a", encoding="utf-8") as dest:
        for i, (case, rankings) in enumerate(inputs[done:], done + 1):
            order = list(RANKINGS)
            random.Random("cross-" + case["id"]).shuffle(order)
            runs = answers(model, case["question"], rankings, docs, order)
            print(
                json.dumps({"case": case, "runs": runs}, ensure_ascii=False), file=dest, flush=True
            )
            os.fsync(dest.fileno())
            if i == done + 1 or i % 25 == 0:
                seconds = (time.monotonic() - start) / (i - done)
                eta = (len(inputs) - i) * seconds / 60
                print(f"{reader} {i}/{len(inputs)} {seconds:.2f}s/row ETA {eta:.1f}min", flush=True)


def summarize(rows, inputs, prior, *, draws=5000):
    metrics = {key: [] for key in RANKINGS}
    checks = {"question": "rag"}
    if "blind" in prior[0]["runs"]:
        checks["small"] = "blind"
    agreement = dict.fromkeys(checks, 0)
    for row, (case, rankings), old in zip(rows, inputs, prior, strict=True):
        if row["case"] != case or old["case"] != case:
            raise ValueError("Question or label mismatch")
        for key in RANKINGS:
            v = row["runs"][key]
            if (
                v["retrieved"] != rankings[key]
                or v["drafts"]
                or [c["stage"] for c in v["calls"]] != ["answer"]
                or bool(v["answer"]) != bool(v["citations"])
            ):
                raise ValueError("Reader did not use the original five passages")
            metrics[key].append(score(v, case))
            if key in checks:
                original = old["runs"][checks[key]]
                if original["calls"][-1]["input_tokens"] != v["calls"][0]["input_tokens"]:
                    raise ValueError("Input size changed on identical reader replay")
                agreement[key] += all(
                    v[field] == original[field] for field in ("answer", "citations")
                )
    pairs = [("qwen4", "question"), ("small", "question"), ("qwen4", "small")]
    return {
        "n": len(rows),
        "bootstrap_draws": draws,
        "same_answer_and_citations_as_original": agreement,
        "scores": {k: aggregate(v) for k, v in metrics.items()},
        "paired": {
            f"{a}_minus_{b}": {
                k: paired([m[k] for m in metrics[a]], [m[k] for m in metrics[b]], draws)
                for k in ("em", "grounded_em")
            }
            for a, b in pairs
        },
    }


def export(root, source, dest, reader):
    base, inputs, original = pair_inputs(root)
    meta, rows = load(source / reader)
    if source.resolve() == dest.resolve() or meta["configuration"] != config_for(
        base, inputs, reader
    ):
        raise ValueError("Choose a separate output directory and verify the input configuration")
    result = summarize(rows, inputs, original[reader])
    out = dest / reader
    out.mkdir(exist_ok=True, parents=True)
    result["trace_sha256"] = write_archive(out, rows)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/runs"))
    parser.add_argument("--out", type=Path, default=Path(".cache/runs/cross"))
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument(
        "--export", type=Path, help="Rescore both saved reader runs without a model"
    )
    args = parser.parse_args()
    if args.export:
        for name in MODELS:
            result = export(args.root, args.out, args.export, name)
            print(name, {k: round(s["em"], 4) for k, s in result["scores"].items()})
    else:
        collect(args.root, args.out, LocalModel(args.url))
