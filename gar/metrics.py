"""Label-only scoring. No model judge is used."""

from __future__ import annotations

import math
import random
import re
import statistics
import string
from collections import Counter

PUNCTUATION = str.maketrans("", "", string.punctuation)
SPECIAL = {"yes", "no", "noanswer"}


def normalize(value: str) -> str:
    words = re.sub(r"\b(a|an|the)\b", " ", value.lower().translate(PUNCTUATION))
    return " ".join(words.split())


def answer_scores(prediction: str, answers: list[str]) -> tuple[int, float]:
    """Maximum exact match and token F1 over valid aliases, HotpotQA normalization."""
    if not answers:  # Explicitly unanswerable examples use [].
        return int(not prediction), float(not prediction)
    if not prediction:
        return 0, 0.0
    pred = normalize(prediction)
    best = 0.0
    for answer in answers:
        gold = normalize(answer)
        if pred == gold:
            return 1, 1.0
        if gold in SPECIAL or pred in SPECIAL:
            continue
        overlap = (Counter(pred.split()) & Counter(gold.split())).total()
        if overlap:
            best = max(best, 2 * overlap / (len(pred.split()) + len(gold.split())))
    return 0, best


def rejected_final(trace: dict) -> list[int]:
    """Find rejected proposals matching the final answer without consulting a gold label."""
    final = normalize(trace["answer"])
    if not final:
        return []
    return [
        i
        for i, (draft, verdict) in enumerate(zip(trace["drafts"], trace.get("verdicts", [])), 1)
        if verdict["label"] == "contradicted" and normalize(draft["answer"]) == final
    ]


def score(trace: dict, case: dict) -> dict:
    em, f1 = answer_scores(trace["answer"], case["answers"])
    gold = set(case["gold"])
    cites = set(trace["citations"])
    hits = set(trace["retrieved"])
    if not cites <= hits:
        raise ValueError("Out-of-context citations in trace")
    metrics = {
        "em": em,
        "f1": f1,
        "abstain": int(not trace["answer"]),
        "seconds": trace["seconds"],
        "calls": len(trace["calls"]),
        "input_tokens": sum(c["input_tokens"] for c in trace["calls"]),
        "output_tokens": sum(c["output_tokens"] for c in trace["calls"]),
    }
    if gold:
        metrics.update(
            {
                "recall": len(gold & hits) / len(gold),
                "all_retrieved": int(gold <= hits),
                "all_cited": int(gold <= cites),
                "citation_recall": len(gold & cites) / len(gold),
                "citation_precision": len(gold & cites) / len(cites) if cites else 0.0,
                "grounded_em": int(em and gold == cites),
                "wrong_answer": int(bool(trace["answer"]) and not em),
            }
        )
    if trace.get("verdicts"):
        conflicts = rejected_final(trace)
        metrics["verdict_conflict"] = int(bool(conflicts))
        metrics["conflict_and_exact"] = int(bool(conflicts) and em)
    if trace["drafts"] and case["answers"]:
        matches = [answer_scores(d["answer"], case["answers"])[0] for d in trace["drafts"]]
        metrics.update(
            {
                "first_em": matches[0],
                "any_em": max(matches),
                "fixed": int(not matches[0] and em),
                "spoiled": int(matches[0] and not em),
                "outside": int(not any(matches) and em),
            }
        )
    return metrics


def aggregate(scores: list[dict]) -> dict:
    if not scores:
        raise ValueError("No scores to summarize")
    out = {"n": len(scores)}
    for key in sorted(set().union(*scores)):
        data = [m[key] for m in scores if key in m]
        out[key] = statistics.fmean(data)
        if key == "seconds":
            out["p50"] = statistics.median(data)
            out["p95"] = sorted(data)[math.ceil(0.95 * len(data)) - 1]
        if len(data) != len(scores):
            out[f"{key}_n"] = len(data)
    return out


def exact_p(wins: int, losses: int) -> float:
    """Two-sided exact McNemar test via the conditional binomial distribution."""
    n = wins + losses
    cumulative = term = 1
    for i in range(1, min(wins, losses) + 1):
        term = term * (n - i + 1) // i
        cumulative += term
    return min(1.0, (2 * cumulative) / (1 << n))


def paired(test: list[float], control: list[float], draws: int = 5000) -> dict:
    """Question-paired percentile bootstrap with a fixed seed."""
    if len(test) != len(control) or not test or draws < 1:
        raise ValueError("Expected equally sized non-empty paired samples")
    deltas = [a - b for a, b in zip(test, control)]
    wins = sum(x > 0 for x in deltas)
    losses = sum(x < 0 for x in deltas)
    randomizer = random.Random(20261230)
    n = len(deltas)
    samples = sorted(statistics.fmean(randomizer.choices(deltas, k=n)) for _ in range(draws))
    result = {
        "n": n,
        "difference": statistics.fmean(deltas),
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "ci95": [samples[int(draws * 0.025)], samples[math.ceil(draws * 0.975) - 1]],
    }
    if all(x in {0, 1} for x in test + control):
        result["p_exact"] = exact_p(wins, losses)
    return result
