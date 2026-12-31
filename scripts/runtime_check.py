"""Match server timings to saved local calls. Only export numeric timing fields."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import tempfile
from pathlib import Path

from scripts.analyze import read_rows
from scripts.ask import DEFAULT, SMALL
from scripts.benchmark import digest
from scripts.iteration_study import TRIALS, control_trials

FILE = "timings.jsonl.gz"
EVAL = re.compile(r"task (\d+) \|\s+(prompt eval|eval) time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
RELEASE = re.compile(r"task (\d+) \| stop processing: .*?truncated = (\d+)")


def parse_log(lines):
    """The study uses one slot. Reject partial, concurrent or truncated generations."""
    current, generation = None, {}
    for line in lines:
        found = EVAL.search(line)
        if found:
            task, stage, ms, count = found.groups()
            if stage == "prompt eval" and current is None:
                current = task
                generation = {"input_tokens": int(count), "prompt_ms": float(ms)}
            elif stage == "eval" and task == current and "decode_ms" not in generation:
                generation.update(output_tokens=int(count), decode_ms=float(ms))
            else:
                raise ValueError(f"Unexpected evaluation order at server task {task}")
        elif finished := RELEASE.search(line):
            task, truncated = finished.groups()
            if task != current or truncated != "0" or "decode_ms" not in generation:
                raise ValueError(f"Incomplete or truncated server task {task}")
            yield generation
            current, generation = None, {}
    if current is not None:
        raise ValueError("Incomplete timing log")


def recorded(root, name):
    for row in read_rows(root / name):
        for method, trace in row["runs"].items():
            for call in trace["calls"]:
                yield row["case"]["id"], method, call


def validate(event, name, number, expected):
    qid, method, call = expected
    if (
        set(event) != {"trial", "call", "input_tokens", "output_tokens", "prompt_ms", "decode_ms"}
        or event["trial"] != name
        or event["call"] != number
        or any(event[k] != call[k] for k in ("input_tokens", "output_tokens"))
        or any(not math.isfinite(event[k]) or event[k] < 0 for k in ("prompt_ms", "decode_ms"))
    ):
        raise ValueError(f"Server usage differs at {name} call {number} ({qid}/{method})")


def collect(root: Path, logs, *, trials=None):
    """Expect a fresh, uninterrupted log per model in the order of the study runner."""
    trials = TRIALS if trials is None else trials
    if not trials or {t.model for t in trials.values()} != set(logs):
        raise ValueError("Supply exactly one log for every model in these trials")
    target = root / FILE
    if target.exists():
        raise FileExistsError("Existing timings in this folder. Verify them or use a new folder.")
    with tempfile.TemporaryDirectory(dir=root) as workspace:
        tmp = Path(workspace) / FILE
        with (
            tmp.open("wb") as handle,
            gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6) as out,
        ):
            for model in dict.fromkeys(t.model for t in trials.values()):
                with logs[model].open(encoding="utf-8") as raw:
                    server = parse_log(raw)
                    for name, trial in trials.items():
                        if trial.model != model:
                            continue
                        for i, expected in enumerate(recorded(root, name), 1):
                            event = next(server, None)
                            if event is None:
                                raise ValueError(f"Missing server timing for {name} call {i}")
                            event.update(trial=name, call=i)
                            validate(event, name, i, expected)
                            out.write((json.dumps(event, separators=(",", ":")) + "\n").encode())
                    if next(server, None) is not None:
                        raise ValueError(f"Unused server timings for {model}")
        tmp.replace(target)


def check(root, *, trials=None):
    """Verify the redacted timing file offline. It contains no text from the server."""
    trials = TRIALS if trials is None else trials
    if not trials:
        raise ValueError("No trials to verify")
    source = root / FILE
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        events = map(json.loads, stream)
        result = {}
        for name in trials:
            totals = {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "prompt_ms": 0.0,
                "decode_ms": 0.0,
            }
            for i, expected in enumerate(recorded(root, name), 1):
                event = next(events, None)
                if event is None:
                    raise ValueError(f"Missing timing for {name} call {i}")
                validate(event, name, i, expected)
                totals["calls"] += 1
                for field in ("input_tokens", "output_tokens", "prompt_ms", "decode_ms"):
                    totals[field] += event[field]
            if not totals["calls"]:
                raise ValueError(f"No calls for {name}")
            totals["prompt_ms"] = round(totals["prompt_ms"], 2)
            totals["decode_ms"] = round(totals["decode_ms"], 2)
            result[name] = totals
        if next(events, None) is not None:
            raise ValueError("Unmatched server timings")
    return {"sha256": digest(source), "verified": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qwen4-log", type=Path)
    parser.add_argument("--small-log", type=Path)
    parser.add_argument("--controls", action="store_true", help="Check ROOT/controls separately")
    args = parser.parse_args()
    root = args.root / "controls" if args.controls else args.root
    trials = control_trials(root) if args.controls else TRIALS
    logs = {k: v for k, v in ((DEFAULT, args.qwen4_log), (SMALL, args.small_log)) if v}
    if logs:
        collect(root, logs, trials=trials)
    print(json.dumps(check(root, trials=trials), indent=2))


if __name__ == "__main__":
    main()
