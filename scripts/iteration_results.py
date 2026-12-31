"""Audit the iterative study and rebuild its results without contacting a model."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from gar import loop, methods, model, pipeline, retrieval
from gar.loop import LOOP_METHODS
from gar.metrics import aggregate
from gar.retrieval import Index, load_documents
from scripts.analyze import export, load, verify
from scripts.benchmark import digest, order_for
from scripts.intervention import sample
from scripts.iteration_stats import (
    attribution,
    compare,
    compare_control,
    diagnostics,
    metrics,
    withheld,
)
from scripts.iteration_study import CONTROLS, ROOT, TRIALS, control_trials
from scripts.loop_audit import prefix
from scripts.runtime_check import FILE as TIMINGS
from scripts.runtime_check import check as check_timings

DATA = ROOT / "data"
PREVIOUS = ROOT / "results"
DRAWS = 5000


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def module_digests(*modules):
    return {m.__name__: digest(Path(m.__file__)) for m in modules}


def check_configuration(name, config, *, control=False):
    trial = (CONTROLS if control else TRIALS)[name]
    expected = {
        "dataset": trial.dataset,
        "model": trial.model,
        "seed": 42,
        "start": trial.start,
        "n": trial.n,
        "k": 5,
        "methods": list(trial.methods),
        "docs": {"hotpot": 66581, "squad": 2067, "withheld": 1849, "musique": 21100}[trial.dataset],
        "inference_source_sha256": module_digests(model, pipeline, retrieval),
        "loop": {
            "max_rounds": trial.rounds,
            "early_stop": trial.early_stop,
            "source_sha256": module_digests(loop, methods),
        },
    }
    wrong = {key for key, value in expected.items() if config.get(key) != value}
    wrong.update({"hybrid", "links"} & config.keys())
    if wrong:
        raise ValueError(f"{name} settings differ from the study plan at {sorted(wrong)}")


def question_key(case):
    return " ".join(case["question"].casefold().split())


def check_disjoint(name, cases, prior):
    text = {question_key(q) for q in cases}
    ids = {q["id"] for q in cases}
    if (
        len(ids) != len(cases)
        or len(text) != len(cases)
        or ids.intersection(q["id"] for q in prior)
        or text.intersection(question_key(q) for q in prior)
    ):
        raise ValueError(f"Duplicate or previously used question in {name}")


def check_population(name, rows):
    trial = TRIALS[name]
    cases = [row["case"] for row in rows]
    if len(cases) != trial.n or any(
        list(row["runs"]) != order_for(list(trial.methods), row["case"]["id"]) for row in rows
    ):
        raise ValueError(f"Wrong size or method order in {name}")
    if name == "withheld":
        if any(q["answers"] or q["gold"] for q in cases):
            raise ValueError("Expected questions with removed sources")
        return
    if any(not q["answers"] or not q["gold"] for q in cases):
        raise ValueError(f"Missing labels in {name}")
    dataset = DATA / trial.dataset
    prior = [json.loads(line) for line in (dataset / "pilot.jsonl").read_text().splitlines()]
    if trial.dataset == "hotpot":
        prior.extend(
            json.loads(line)
            for line in (dataset / "questions.jsonl").read_text().splitlines()[:2250]
        )
    elif trial.dataset == "squad":
        prior.extend(
            json.loads(line)
            for line in (dataset / "questions.jsonl").read_text().splitlines()[:500]
        )
        prior.extend(q for q, _, _ in sample(dataset))
    check_disjoint(name, cases, prior)
    groups = Counter(q["group"] for q in cases)
    if name in ("hotpot", "early") and groups != {"bridge": 1218, "comparison": 282}:
        raise ValueError("Unexpected primary composition")
    if name == "musique" and groups != {f"{n} hops": 200 for n in (2, 3, 4)}:
        raise ValueError("Unexpected chain lengths")


def audit_prefixes(row, index, k):
    for key in set(LOOP_METHODS).intersection(row["runs"]):
        trace = row["runs"][key]
        first = 1 if trace["early_stop"] else 2
        for n in range(first, trace["max_rounds"]):
            if n > len(trace["rounds"]):
                continue
            short = prefix(trace, n)
            verify({"case": row["case"], "runs": {key: short}}, k, index)


def trial_results(raw, out, name, *, full=False, control=False):
    source, destination = raw / name, out / name
    config = read_json(source / "manifest.json")["configuration"]
    check_configuration(name, config, control=control)
    data = DATA / config["dataset"]
    # Check the archived bytes as well as validating individual records.
    archived = source / "predictions.jsonl.gz"
    if (
        archived.is_file()
        and digest(archived) != read_json(source / "summary.json")["trace_sha256"]
    ):
        raise ValueError(f"Checksum mismatch in {name}")
    print(f"Replaying {name} · {config['n']:,} rows", flush=True)
    summary = export(source, destination, data=data, full=full, draws=DRAWS)
    _, rows = load(destination)
    if not control:
        check_population(name, rows)
    index = Index(load_documents(data / "docs.jsonl"))
    try:
        for row in rows:
            audit_prefixes(row, index, config["k"])
        titles = {k: d.title for k, d in index.docs.items()}
    finally:
        index.db.close()
    info = diagnostics(rows, titles, DRAWS)
    for key, usage in info["usage"].items():
        print(
            f"  {key:<12} {usage['calls']:>6,} calls · {summary['scores'][key]['seconds']:.2f}s per question",
            flush=True,
        )
    write_json(destination / "diagnostics.json", info)


def previous_withheld(config):
    old = PREVIOUS / "withheld"
    meta, rows = load(old)
    original = meta["configuration"]
    for field in (
        "model",
        "seed",
        "k",
        "docs_sha256",
        "questions_sha256",
        "inference_source_sha256",
    ):
        if config[field] != original[field]:
            raise ValueError(f"Historical controls differ at {field}")
    if digest(old / "predictions.jsonl.gz") != read_json(old / "summary.json")["trace_sha256"]:
        raise ValueError("Historical controls failed checksum validation")
    return rows


def transfer(primary, smaller, draws=DRAWS):
    subset = primary[: len(smaller)]
    if [r["case"] for r in subset] != [r["case"] for r in smaller]:
        raise ValueError("Unexpected subset for compact model")
    if any(
        a["runs"]["rag"]["retrieved"] != b["runs"]["rag"]["retrieved"]
        for a, b in zip(subset, smaller, strict=True)
    ):
        raise ValueError("Model comparison had different question search results")
    methods = TRIALS["small"].methods
    big = {key: metrics(subset, key) for key in methods}
    little = {key: metrics(smaller, key) for key in methods}
    return {
        "qwen4": {key: aggregate(v) for key, v in big.items()},
        "compact": {key: aggregate(v) for key, v in little.items()},
        "qwen4_igar_minus": {
            key: compare(big["igar"], big[key], draws) for key in methods if key != "igar"
        },
        "compact_minus_qwen4": {key: compare(little[key], big[key], draws) for key in methods},
    }


def study_totals(out, trials):
    totals = Counter()
    for name, trial in trials.items():
        totals["question_runs"] += trial.n
        totals["answers_attempted"] += len(trial.methods) * trial.n
        info = read_json(out / name / "diagnostics.json")
        for stat in info["usage"].values():
            for key in ("calls", "input_tokens", "output_tokens", "seconds"):
                totals[key] += stat[key]
    return dict(totals)


def combined(out):
    primary = load(out / "hotpot")[1]
    early = load(out / "early")[1]
    small = load(out / "small")[1]
    meta, removed = load(out / "withheld")
    previous = previous_withheld(meta["configuration"])
    return {
        "totals": study_totals(out, TRIALS),
        "attribution": attribution(primary, early, DRAWS),
        "model_transfer": transfer(primary, small, DRAWS),
        "missing_source": withheld(removed, previous, DRAWS),
    }


def export_timings(raw, out, trials):
    if (raw / TIMINGS).is_file():
        timing_data = check_timings(raw, trials=trials)
        shutil.copyfile(raw / TIMINGS, out / TIMINGS)
        if timing_data != check_timings(out, trials=trials):
            raise ValueError("Timing records did not match the exported predictions")
        write_json(out / "runtime.json", timing_data)


def add_controls(raw, out, *, full=False):
    """Keep exploratory calls separate from all primary summaries and manifests."""
    followup = raw / "controls"
    dest = out / "controls"
    trials = control_trials(followup)
    if control_trials(dest).keys() - trials.keys():
        raise ValueError("Stale supplementary control in output. Choose a new folder.")
    if not trials:
        return
    print("Checking separately timed follow-up controls", flush=True)
    comparisons = {}
    for name in trials:
        trial_results(followup, dest, name, full=full, control=True)
        config, original = load(out / name)
        other, baseline = load(dest / name)
        expected = dict(config["configuration"], methods=["refine-rag"])
        if other["configuration"] != expected:
            raise ValueError(f"Settings differ in {name} follow-up control")
        comparisons[name] = compare_control(original, baseline, DRAWS)
    export_timings(followup, dest, trials)
    return {"totals": study_totals(dest, trials), "igar_minus_refine": comparisons}


def package(raw, out, *, full=False, trials=None):
    if out.resolve() == raw.resolve():
        raise ValueError("Use a separate destination")
    names = list(TRIALS) if trials is None else trials
    for name in names:
        trial_results(raw, out, name, full=full)
    if set(names) == {"hotpot", "early"}:
        # The two matched runs suffice to examine drafting and stopping with
        # one local model. Do not pull in any old cohorts from the destination.
        from scripts.iteration_viewer import build

        primary = load(out / "hotpot")[1]
        early = load(out / "early")[1]
        write_json(
            out / "analysis.json",
            {
                "totals": study_totals(out, {name: TRIALS[name] for name in ("hotpot", "early")}),
                "attribution": attribution(primary, early, DRAWS),
            },
        )
        build(out, display=("hotpot",))
        return
    if set(names) != set(TRIALS):
        return
    print("Checking matched cohorts and reader comparisons", flush=True)
    analysis = combined(out)
    export_timings(raw, out, TRIALS)
    controls = add_controls(raw, out, full=full)
    if controls:
        analysis["controls"] = controls
    write_json(out / "analysis.json", analysis)
    from scripts.iteration_viewer import build

    build(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / ".cache/loop-runs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Also repeat every lexical search")
    parser.add_argument(
        "--trials",
        nargs="+",
        choices=TRIALS,
        help="Audit selected trials only. 'hotpot early' also builds the main comparison viewer.",
    )
    args = parser.parse_args()
    package(args.raw, args.out, full=args.full, trials=args.trials)
