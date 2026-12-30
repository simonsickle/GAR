"""Rebuild an evidence loop from its recorded decisions, without a model server."""

from __future__ import annotations

import math
from collections import Counter

from gar.loop import LOOP_METHODS, MAX_ROUNDS, merge_context, run_loop
from gar.model import Call, ModelError
from gar.retrieval import Index


class RecordedModel:
    """Translate stored choices back to the local model's structured responses."""

    def __init__(self, trace: dict):
        self.trace = trace
        self.calls = iter(trace["calls"])
        self.steps = iter(trace["rounds"])

    def generate(self, stage, system, user, schema, limit):
        call = Call(**next(self.calls))
        if call.stage != stage:
            raise ValueError("Unexpected generation order")
        if stage == "draft":
            return {"drafts": self.trace["drafts"]}, call
        step = next(self.steps)
        obj = {"lookups": step["lookups"]}
        if stage == "refine":
            obj["keep"] = [step["retrieved"].index(key) + 1 for key in step["retained"]]
        else:
            obj.update(answer=step["answer"], sources=[fact["number"] for fact in step["facts"]])
        return obj, call


class RecordedSearch:
    """Repeat query construction and fusion with the original ranked hit lists."""

    retrieve = Index.retrieve

    def __init__(self, index, trace):
        self.docs, self.fuse = index.docs, index.fuse
        self.hits = {}
        for stage in [trace, *trace["rounds"]]:
            for result in stage["searches"]:
                self.hits[result["query"]] = result["hits"]

    def search(self, query, depth):
        return self.hits[query]


def valid_context(keys, k):
    return len(set(keys)) == len(keys) <= k


def check_structure(trace, question, k):
    steps = trace["rounds"]
    budget = trace["max_rounds"]
    if type(budget) is not int or not 1 <= budget <= MAX_ROUNDS or len(steps) > budget:
        raise ValueError("Invalid loop budget")
    calls = trace["calls"]
    drafted = trace["method"] != "refine-rag"
    passes = ["review"] * len(steps)
    if type(trace["early_stop"]) is not bool:
        raise ValueError("Invalid early stopping option")
    if steps and budget > 1 and not trace["early_stop"]:
        passes[0] = "refine"
    stages = (["draft"] if drafted else []) + passes
    if [c["stage"] for c in calls] != stages or [s["stage"] for s in steps] != passes:
        raise ValueError("Unexpected loop stages")
    if (
        any(
            not math.isfinite(c["seconds"])
            or c["seconds"] < 0
            or any(
                type(c[key]) is not int or c[key] < 0 for key in ("input_tokens", "output_tokens")
            )
            for c in calls
        )
        or not math.isfinite(trace["seconds"])
        or sum(c["seconds"] for c in calls) > trace["seconds"] + 1e-6
    ):
        raise ValueError("Invalid call cost")
    opening = trace["searches"]
    if (
        len(opening) != (7 if drafted else 1)
        or len(trace["drafts"]) != (3 if drafted else 0)
        or trace["verdicts"]
    ):
        raise ValueError("Unexpected loop opening")
    anchor = opening[0]
    initial = anchor["hits"][:k] if trace["method"] == "matched-rag" else []
    if trace["initial"] != initial or anchor["query"] != question or anchor["kind"] != "question":
        raise ValueError("Unexpected pre-draft evidence or anchor")
    reserved = anchor["hits"][: k // 2]
    expected = steps[0]["retrieved"] if steps else []
    if not drafted and expected != anchor["hits"][:k]:
        raise ValueError("The no-draft control must start with the question results")
    if expected[: len(reserved)] != reserved or (not steps and any(s["hits"] for s in opening)):
        raise ValueError("Unexpected first context")
    seen = set()
    elapsed = calls[0]["seconds"] if drafted else 0
    for i, step in enumerate(steps):
        elapsed += calls[i + int(drafted)]["seconds"]
        if not elapsed - 1e-6 <= step["elapsed"] <= trace["seconds"]:
            raise ValueError("Invalid round times")
        elapsed = step["elapsed"]
        current = step["retrieved"]
        keep = step["retained"]
        facts = step["facts"]
        if (
            not current
            or not valid_context(current, k)
            or current != expected
            or not set(keep) <= set(current)
            or not valid_context(keep, k)
        ):
            raise ValueError("Invalid loop evidence")
        seen.update(current)
        if step["stage"] == "refine":
            if facts or step["answer"] or not step["lookups"] or len(keep) > 3:
                raise ValueError("Invalid planning step")
        elif keep != list(dict.fromkeys(f["document"] for f in facts)) or any(
            type(f["number"]) is not int or f["number"] < 1 or not f["quote"] for f in facts
        ):
            raise ValueError("Invalid sentence evidence")
        decision = step["transition"]
        probes, ranked, targets = step["searches"], step["ranked"], step["targeted"]
        bridges = step["bridges"]
        if len(bridges) > 1 or not set(bridges) <= seen - set(keep):
            raise ValueError("Invalid connecting passage")
        if len(step["lookups"]) > 2 or not valid_context(ranked, k):
            raise ValueError("Invalid follow-up bounds")
        if probes:
            available = set(anchor["hits"]).union(*(s["hits"] for s in probes))
            if len(probes) != 2 * len(step["lookups"]) or not set(ranked) <= available:
                raise ValueError("Invalid follow-up retrieval")
            leaders = {s["hits"][0] for s in probes if s["hits"]}
            if (
                not valid_context(targets, len(step["lookups"]))
                or not set(targets) <= leaders - seen
            ):
                raise ValueError("Invalid direct subject matches")
            keys = merge_context(keep + bridges, ranked, seen, k, targets)
            expected = keys or current
            transition = "advanced" if keys else "exhausted"
        elif ranked or targets or bridges:
            raise ValueError("Missing follow-up searches")
        elif step["lookups"]:
            transition = "limit" if i + 1 == budget else "repeated"
        else:
            transition = "answered" if step["answer"] and facts else "insufficient"
        last = i + 1 == len(steps)
        if decision != transition or last == (decision == "advanced" or step["stage"] == "refine"):
            raise ValueError("Unexpected loop transition")
    stop = steps[-1]["transition"] if steps else "empty"
    answered = stop == "answered"
    if (
        trace["stop"] != stop
        or trace["retrieved"] != expected
        or trace["answer"] != (steps[-1]["answer"] if answered else "")
        or trace["citations"] != (steps[-1]["retained"] if answered else [])
    ):
        raise ValueError("Loop result disagrees with the last round")


def verify_loop(case, trace, k, index=None, *, repeat_search=False):
    try:
        check_structure(trace, case["question"], k)
        if index is None:
            if repeat_search:
                raise ValueError("Supply the corpus for search replay")
            return
        replay = run_loop(
            index if repeat_search else RecordedSearch(index, trace),
            RecordedModel(trace),
            case["question"],
            trace["method"],
            k,
            max_rounds=trace["max_rounds"],
            early_stop=trace["early_stop"],
        )
        replay.seconds = trace["seconds"]
        for current, saved in zip(replay.rounds, trace["rounds"], strict=True):
            current.elapsed = saved["elapsed"]
        if replay.trace() != trace:
            raise ValueError("Search, selection or evidence did not reproduce")
    except (ModelError, TypeError, KeyError, IndexError, StopIteration, ValueError) as error:
        raise ValueError(f"Invalid loop for {case['id']}/{trace['method']}: {error}") from error


def loop_counts(rows, methods):
    info = {}
    for name in LOOP_METHODS:
        if name not in methods:
            continue
        traces = [r["runs"][name] for r in rows]
        info[name] = {
            "stops": dict(Counter(t["stop"] for t in traces)),
            "rounds": dict(Counter(str(len(t["rounds"])) for t in traces)),
            "advances": dict(
                Counter(
                    str(sum(s["transition"] == "advanced" for s in t["rounds"])) for t in traces
                )
            ),
            "transitions": dict(Counter(s["transition"] for t in traces for s in t["rounds"])),
        }
    return info


def prefix(trace: dict, budget: int) -> dict:
    """Stop an actual run after fewer passes, before issuing any additional probe.

    The prompts are independent of budget except for the first pass. A planning
    pass cannot stand in for a reader. Use the early-stop run for budget one.
    """
    if type(budget) is not int or not 1 <= budget <= trace["max_rounds"]:
        raise ValueError("Invalid prefix length")
    if budget == 1 and trace["max_rounds"] > 1 and not trace["early_stop"]:
        raise ValueError("The first pass only planned a follow-up")
    reduced = dict(trace, max_rounds=budget)
    if len(trace["rounds"]) < budget or trace["max_rounds"] == budget:
        return reduced
    final = trace["rounds"][budget - 1]
    if not final["lookups"]:
        return reduced
    step = dict(final, searches=[], ranked=[], targeted=[], bridges=[], transition="limit")
    return dict(
        reduced,
        rounds=trace["rounds"][: budget - 1] + [step],
        calls=trace["calls"][: budget + int(bool(trace["drafts"]))],
        retrieved=step["retrieved"],
        stop="limit",
        answer="",
        citations=[],
        seconds=step["elapsed"],
    )
