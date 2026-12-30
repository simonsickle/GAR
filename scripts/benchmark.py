"""Run paired evaluation, one complete question per durable checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from gar import model as client
from gar import pipeline, retrieval
from gar.cli import connect_options, make_index
from gar.loop import DEFAULT_ROUNDS, LOOP_METHODS
from gar.methods import METHODS, run
from gar.metrics import score
from gar.model import LocalModel


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(args, model, index, questions):
    config = {
        "model": model.model,
        "seed": model.seed,
        "dataset": args.data.name,
        "docs": len(index.docs),
        "docs_sha256": digest(args.data / "docs.jsonl"),
        "questions_sha256": digest(questions),
        "start": args.start,
        "n": args.limit,
        "k": args.k,
        "methods": args.methods,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "sqlite": sqlite3.sqlite_version,
        "inference_source_sha256": {
            m.__name__: digest(Path(m.__file__)) for m in (client, pipeline, retrieval)
        },
    }

    if set(args.methods).intersection(LOOP_METHODS):
        from gar import loop, methods

        config["loop"] = {
            "max_rounds": args.rounds or DEFAULT_ROUNDS,
            "early_stop": args.early_stop,
            "source_sha256": {m.__name__: digest(Path(m.__file__)) for m in (loop, methods)},
        }
    if args.embed_url:
        import numpy

        from gar import hybrid

        config["hybrid"] = {
            "model": index.encoder.model,
            "cache_key": index.key,
            "numpy": numpy.__version__,
            "source_sha256": digest(Path(hybrid.__file__)),
        }
    if args.links:
        from gar import links

        config["links"] = {"source_sha256": digest(Path(links.__file__))}
    return config


def check_resume(output, config, cases):
    """Disallow silently mixing pipelines or question orders, including on resume."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    path = output / "predictions.jsonl"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["configuration"] != config:
            raise ValueError(f"Configuration changed. Choose a new output directory: {output}")
    elif path.exists():
        raise ValueError(f"Existing results have no manifest: {output}")
    else:
        payload = {"started": datetime.now(timezone.utc).isoformat(), "configuration": config}
        manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    completed = 0
    if path.exists():
        with path.open("rb+") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    handle.seek(-len(line), os.SEEK_CUR)
                    handle.truncate()
                    break
                row = json.loads(line)
                if row["case"] != cases[completed] or set(row["runs"]) != set(config["methods"]):
                    raise ValueError(f"Unexpected record {completed + 1} in {path}")
                completed += 1
    return path, completed


def order_for(methods: list[str], qid: str):
    order = methods[:]
    random.Random("gar-" + qid).shuffle(order)
    # Only the blind ablation depends on a previous result. Randomize all other calls.
    if "gar" in order and "blind" in order and order.index("blind") < order.index("gar"):
        a, b = order.index("blind"), order.index("gar")
        order[a], order[b] = order[b], order[a]
    return order


def evaluate(index, model, case, methods, k, *, max_rounds=None, early_stop=False):
    results = {}
    for method in order_for(methods, case["id"]):
        replay = results.get("gar") if method == "blind" else None
        results[method] = run(
            index,
            model,
            case["question"],
            method,
            k,
            replay,
            max_rounds=max_rounds if method in LOOP_METHODS else None,
            early_stop=early_stop and method in LOOP_METHODS,
        )
    return {"case": case, "runs": {key: value.trace() for key, value in results.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["rag", "gar"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    connect_options(parser)
    args = parser.parse_args()
    if (args.rounds or args.early_stop) and not set(args.methods).intersection(LOOP_METHODS):
        parser.error("Loop controls require at least one evidence loop")
    if (
        args.start < 0
        or args.limit < 1
        or args.k < 1
        or len(args.methods) != len(set(args.methods))
    ):
        parser.error("Use distinct methods, positive k and limit, and nonnegative start")
    questions = args.data / ("pilot.jsonl" if args.pilot else "questions.jsonl")
    cases = [json.loads(row) for row in questions.read_text().splitlines()]
    cases = cases[args.start : args.start + args.limit]
    if len(cases) != args.limit or len({q["id"] for q in cases}) != args.limit:
        parser.error("Insufficient unique questions for that range")
    index = make_index(args.data / "docs.jsonl", args)
    try:
        collect(index, args, cases, questions)
    finally:
        index.db.close()


def collect(index, args, cases, questions):
    model = LocalModel(args.url, args.model)
    config = configuration(args, model, index, questions)
    path, done = check_resume(args.out, config, cases)
    print(
        f"{model.model} {args.data} {len(index.docs)} docs. Starting at {done}/{args.limit}",
        flush=True,
    )
    begin = time.monotonic()
    with path.open("a", encoding="utf-8") as out:
        for i, case in enumerate(cases[done:], done + 1):
            row = evaluate(
                index,
                model,
                case,
                args.methods,
                args.k,
                max_rounds=args.rounds,
                early_stop=args.early_stop,
            )
            scores = {key: score(value, case) for key, value in row["runs"].items()}
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out, flush=True)
            os.fsync(out.fileno())
            speed = (time.monotonic() - begin) / (i - done)
            print(
                f"{datetime.now(timezone.utc):%H:%M:%S} {i:>5}/{args.limit} "
                f"{speed:.1f}s/row ETA {(args.limit - i) * speed / 3600:.2f}h "
                + " ".join(f"{key}={scores[key]['em']}" for key in args.methods),
                flush=True,
            )
    print("Complete", path, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Re-run the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
