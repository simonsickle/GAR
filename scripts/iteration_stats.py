"""Paired diagnostics for the iterative study. Use only recorded calls and labels."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from gar.loop import LOOP_METHODS
from gar.metrics import aggregate, normalize, paired, score
from scripts.loop_audit import prefix
from scripts.sensitivity import clustered_interval, clusters


def pair_rows(first, second):
    """All comparisons across experiments require the exact same ordered labels."""
    if [r["case"] for r in first] != [r["case"] for r in second]:
        raise ValueError("Cannot pair different questions or labels")
    return zip(first, second, strict=True)


def metrics(rows, method, cap=None):
    values = []
    for row in rows:
        trace = row["runs"][method]
        if cap is not None:
            trace = prefix(trace, cap)
        values.append(score(trace, row["case"]))
    return values


def compare(a, b, draws, keys=("em", "f1", "all_retrieved", "grounded_em")):
    return {key: paired([x[key] for x in a], [x[key] for x in b], draws) for key in keys}


def complete_change(rows, control):
    """Tabulate gains AND losses in complete context on the same questions."""
    counts = Counter()
    for r in rows:
        gold = set(r["case"]["gold"])
        t = r["runs"]["igar"]
        if control:
            prior = r["runs"][control]["retrieved"]
        else:
            prior = t["rounds"][0]["retrieved"] if t["rounds"] else []
        states = ["full" if gold <= set(keys) else "partial" for keys in (prior, t["retrieved"])]
        counts["_to_".join(states)] += 1
    return dict(sorted(counts.items()))


def exposure(trace):
    """Count the distinct documents visible anywhere, and logical probe slots."""
    stages = [trace, *trace.get("rounds", [])]
    seen = set(trace["initial"])
    for stage in stages:
        seen.update(stage["retrieved"])
    return len(seen), sum(len(s["searches"]) for s in stages)


def answer_changes(igar, control):
    """Separate changed abstentions from corrections to an attempted answer."""

    def category(s):
        if s["abstain"]:
            return "blank"
        if s["em"]:
            return "exact"
        return "partial" if s["f1"] else "no_overlap"

    return dict(
        sorted(
            Counter(
                f"{category(a)}_to_{category(b)}" for a, b in zip(control, igar, strict=True)
            ).items()
        )
    )


def draft_outcomes(rows, values, method):
    """Trace the fate of guesses without treating agreement as evidence."""
    counts = Counter()
    for row, s in zip(rows, values, strict=True):
        t = row["runs"][method]
        if not s["any_em"]:
            counts["all_guesses_missed"] += 1
            counts["recovered"] += s["em"]
            counts["recovered_with_exact_sources"] += s["grounded_em"]
            if not s["abstain"] and normalize(t["answer"]) in {
                normalize(d["answer"]) for d in t["drafts"]
            }:
                counts["returned_nonmatching_guess"] += 1
        elif s["first_em"]:
            counts["first_guess_exact"] += 1
            counts["first_exact_lost"] += 1 - s["em"]
    return dict(counts)


def openings(rows, method, control):
    def same(r, key):
        x = r["runs"][method]
        if key == "retrieved":
            got = x["rounds"][0]["retrieved"] if x["rounds"] else []
        else:
            got = x[key]
        return got == r["runs"][control][key]

    return {key: sum(same(r, key) for r in rows) for key in ("drafts", "retrieved", "searches")}


def stages(rows, method):
    """Count inclusion in any raw ranking, any displayed context and the final context."""
    counts = Counter()
    for row in rows:
        t = row["runs"][method]
        gold = set(row["case"]["gold"])
        steps = t.get("rounds", [])
        searches = [s for frame in (t, *steps) for s in frame["searches"]]
        shown = set(t["initial"] + t["retrieved"]).union(*(s["retrieved"] for s in steps))
        for top in (1, 5, 20):
            pool = set().union(*(s["hits"][:top] for s in searches))
            counts[f"any_ranking_top_{top}"] += gold <= pool
        counts["first_context"] += gold <= set((steps[0] if steps else t)["retrieved"])
        counts["ever_shown"] += gold <= shown
        counts["final_context"] += gold <= set(t["retrieved"])
        counts["exact_citation_set"] += gold == set(t["citations"])
        counts["joint"] += score(t, row["case"])["grounded_em"]
    return {"n": len(rows), **counts}


def diagnostics(rows, titles, draws=5000):
    methods = list(rows[0]["runs"])
    measured = {m: metrics(rows, m) for m in methods}
    loops = {}
    missing = all(not r["case"]["answers"] for r in rows)
    metric = "abstain" if missing else "em"
    for method in LOOP_METHODS:
        if method not in methods:
            continue
        example = rows[0]["runs"][method]
        first = 1 if example["early_stop"] or example["max_rounds"] == 1 else 2
        depth = {}
        full = measured[method]
        for n in range(first, example["max_rounds"] + 1):
            values = metrics(rows, method, n)
            depth[str(n)] = {
                "scores": aggregate(values),
                "reached": sum(len(r["runs"][method]["rounds"]) >= n for r in rows),
                "full_minus_cap": compare(full, values, draws, (metric,))[metric],
            }
        loops[method] = depth
    costs = {}
    for method in methods:
        exposures = [exposure(r["runs"][method]) for r in rows]
        costs[method] = {
            "distinct_documents": fmean(d for d, _ in exposures),
            "search_slots": fmean(q for _, q in exposures),
            "calls": sum(s["calls"] for s in measured[method]),
            "input_tokens": sum(s["input_tokens"] for s in measured[method]),
            "output_tokens": sum(s["output_tokens"] for s in measured[method]),
            "seconds": sum(s["seconds"] for s in measured[method]),
        }
    results = {"depth": loops, "usage": costs}
    if missing or "igar" not in methods:
        return results
    results["stages"] = {m: stages(rows, m) for m in methods}
    labels = sorted({row["case"]["group"] for row in rows})
    if len(labels) > 1:
        results["stages_by_group"] = {
            label: {m: stages([r for r in rows if r["case"]["group"] == label], m) for m in methods}
            for label in labels
        }
    groups = clusters([r["case"] for r in rows], titles)
    results["clustered_em"] = {
        method: clustered_interval(
            [i["em"] - j["em"] for i, j in zip(measured["igar"], measured[method], strict=True)],
            groups,
            draws,
        )
        for method in methods
        if method != "igar"
    }
    results["answer_changes"] = {
        m: answer_changes(measured["igar"], measured[m]) for m in methods if m != "igar"
    }
    results["draft_outcomes"] = {
        m: draft_outcomes(rows, measured[m], m) for m in methods if "any_em" in measured[m][0]
    }
    results["context_changes"] = {
        (method or "opening"): complete_change(rows, method)
        for method in (None, "rag", "gar", "iterative")
        if method is None or method in methods
    }
    results["identical_openings"] = {
        method: openings(rows, method, control)
        for method, control in (("igar", "gar"), ("matched-rag", "iterative"))
        if method in methods and control in methods
    }
    return results


def compare_control(original, control, draws=5000):
    """Measure the effect of drafting against a separately timed question-first run."""
    for left, right in pair_rows(original, control):
        if set(right["runs"]) != {"refine-rag"} or "refine-rag" in left["runs"]:
            raise ValueError("Unexpected follow-up methods")
        a, b = left["runs"]["igar"], right["runs"]["refine-rag"]
        if a["searches"][0] != b["searches"][0]:
            raise ValueError("Question search differs in follow-up control")
    igar = metrics(original, "igar")
    baseline = metrics(control, "refine-rag")
    if not original[0]["case"]["answers"]:
        return compare(igar, baseline, draws, ("abstain",))
    return compare(igar, baseline, draws)


def attribution(primary, early, draws=5000):
    """Compare the two-by-two design, early stopping and the earlier readers."""
    for row, other in pair_rows(primary, early):
        if row["runs"]["igar"]["searches"][0] != other["runs"]["igar"]["searches"][0]:
            raise ValueError("Question search differs across runs")
    values = {
        "question_once": metrics(early, "refine-rag", 1),
        "draft_once": metrics(early, "igar", 1),
        "question_early": metrics(early, "refine-rag"),
        "draft_early": metrics(early, "igar"),
        "question_loop": metrics(primary, "refine-rag"),
        "draft_loop": metrics(primary, "igar"),
        "original_gar": metrics(primary, "gar"),
        "original_rag": metrics(primary, "rag"),
    }
    pairs = [
        ("draft_loop", "draft_once"),
        ("question_loop", "question_once"),
        ("draft_once", "question_once"),
        ("draft_loop", "question_loop"),
        ("draft_once", "original_gar"),
        ("question_once", "original_rag"),
        ("draft_loop", "draft_early"),
        ("draft_loop", "question_once"),
        ("draft_loop", "question_early"),
        ("draft_early", "question_early"),
        ("question_loop", "question_early"),
        ("draft_early", "draft_once"),
        ("question_early", "question_once"),
    ]

    def draft_effect(suffix):
        return [
            a["em"] - b["em"]
            for a, b in zip(values["draft_" + suffix], values["question_" + suffix], strict=True)
        ]

    return {
        "scores": {key: aggregate(v) for key, v in values.items()},
        "contrasts": {f"{a}_minus_{b}": compare(values[a], values[b], draws) for a, b in pairs},
        "draft_effect_loop_minus_once": paired(draft_effect("loop"), draft_effect("once"), draws),
        "first_search_agreement": sum(
            r["runs"]["igar"]["searches"] == e["runs"]["igar"]["searches"]
            for r, e in pair_rows(primary, early)
        ),
        "first_answers_changed": {
            key: sum(
                a["em"] == old and b["em"] == new and not a["abstain"]
                for a, b in zip(values["draft_once"], values["draft_loop"], strict=True)
            )
            for key, old, new in [("fixed", 0, 1), ("lost", 1, 0)]
        },
    }


def withheld(current, original, draws=5000):
    for row, old in pair_rows(current, original):
        if row["case"]["gold"] or row["case"]["answers"]:
            raise ValueError("Expected source removal")
        if row["runs"]["igar"]["searches"][0] != old["runs"]["rag"]["searches"][0]:
            raise ValueError("Missing-source control has a different corpus or search")
    new = metrics(current, "igar")
    controls = {k: metrics(original, k) for k in ("rag", "gar", "iterative")}

    def totals(values):
        return {
            "n": len(values),
            "blank": sum(s["abstain"] for s in values),
            "abstain": fmean(s["abstain"] for s in values),
        }

    return {
        "scores": {k: totals(v) for k, v in {"igar": new, **controls}.items()},
        "igar_minus": {
            k: compare(new, v, draws, ("abstain",))["abstain"] for k, v in controls.items()
        },
    }
