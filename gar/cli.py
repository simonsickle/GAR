from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .loop import DEFAULT_ROUNDS, LOOP_METHODS, MAX_ROUNDS, LoopResult
from .methods import METHODS, run
from .metrics import rejected_final
from .model import LocalModel, ModelError
from .pipeline import PASSAGE_CHARS, Result
from .retrieval import Index, load_documents
from .search import retrieve
from .verification import AnswerFirstModel


def connect_options(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--url",
        default=os.getenv("GAR_URL", "http://127.0.0.1:8080/v1"),
        help="Loopback llama.cpp base URL, including /v1",
    )
    parser.add_argument("--model", default=os.getenv("GAR_MODEL"), help="Default: auto-detect")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--links", action="store_true", help="Follow literal article titles")
    search.add_argument("--embed-url", help="Optional local embedding API (BM25 + dense search)")
    parser.add_argument(
        "--vectors", type=Path, help="Optional directory for cached document vectors"
    )
    parser.add_argument("-k", type=int, default=5, help="Number of passages for the reader")
    parser.add_argument(
        "--rounds",
        type=int,
        choices=range(1, MAX_ROUNDS + 1),
        help=f"Maximum evidence passes for igar, matched-rag and refine-rag (default {DEFAULT_ROUNDS})",
    )
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Let the loop answer on its first pass and follow up only when evidence is missing",
    )


def make_index(path: Path, args) -> Index:
    docs = load_documents(path)
    if args.embed_url:
        from .hybrid import Embedder, HybridIndex

        try:
            return HybridIndex(docs, Embedder(args.embed_url), args.vectors)
        except ModuleNotFoundError as error:
            raise ValueError("Install numpy for local hybrid retrieval") from error
    if args.vectors:
        raise ValueError("--vectors requires --embed-url")
    if args.links:
        from .links import LinkedIndex

        return LinkedIndex(docs)
    return Index(docs)


def describe(result: Result, index: Index):
    print(f"\n{result.method.upper()}  {result.answer or '[insufficient evidence]'}")
    if rejected_final(result.trace()):
        print("  Check the sources. The model also marked this answer as contradicted.")
    if result.verdicts:
        print("  These verdicts are model judgments. Check the cited text.")
    for i, draft in enumerate(result.drafts, 1):
        verdict = result.verdicts[i - 1] if result.verdicts else None
        label = verdict["label"] if verdict else "search only"
        print(f"  {i}. {draft.answer}  ({label})")
        print(f"     Look up {draft.subject} · check {draft.check}")
        if verdict and verdict["sources"]:
            print(f"     Evidence: {', '.join(verdict['sources'])}")
    if isinstance(result, LoopResult):
        for i, step in enumerate(result.rounds, 1):
            print(f"  Round {i} · {step.stage} · {len(step.retrieved)} passages")
            if step.stage == "refine" and step.retained:
                print(f"    Selected to keep · {', '.join(step.retained)}")
            if step.bridges:
                print(f"    Earlier connection · {', '.join(step.bridges)}")
            for fact in step.facts:
                print(f"    [{fact.document}] {fact.quote}")
            for lookup in step.lookups:
                action = "Looked up" if step.searches else "Proposed"
                print(
                    f"    {action} {lookup.subject} · test {lookup.answer} · check {lookup.check}"
                )
            if step.transition in {"repeated", "exhausted"} and i < len(result.rounds):
                print("    No new passage. Reviewing the current evidence.")
        print(f"  Stopped · {result.stop}")
    for key in result.citations:
        doc = index.docs[key]
        title = doc.title + " · " if doc.title and doc.title != key else ""
        print(f"  [{key}] {title}{doc.text[:240]}{'…' if len(doc.text) > 240 else ''}")
    noun = "call" if len(result.calls) == 1 else "calls"
    print(
        f"  {result.seconds:.2f} s · {len(result.calls)} model {noun} · "
        f"{sum(c.input_tokens + c.output_tokens for c in result.calls)} tokens"
    )


def trace_for_user(result: Result, index: Index):
    trace = result.trace()
    trace["rejected_final_draft_numbers"] = rejected_final(trace)
    keys = result.retrieved + result.initial
    if isinstance(result, LoopResult):
        for step in result.rounds:
            keys.extend(step.retrieved)
    trace["passages"] = {
        key: {"title": index.docs[key].title, "text": index.docs[key].text[:PASSAGE_CHARS]}
        for key in dict.fromkeys(keys)
    }
    return trace


def argument_parser():
    parser = argparse.ArgumentParser(prog="gar", description="Ask questions over local passages.")
    parser.add_argument("question")
    parser.add_argument(
        "--docs", type=Path, required=True, help="JSONL, Markdown, text file or folder"
    )
    parser.add_argument(
        "--method",
        choices=(*METHODS, "compare", "compare-iterative", "retry", "retrieve"),
        default="gar",
        help="igar generates first. iterative is the original retrieval-first baseline.",
    )
    parser.add_argument("--json", action="store_true", help="Include all query and evidence traces")
    parser.add_argument(
        "--answer-first",
        action="store_true",
        help="Generate the evidence-based answer before labeling the three guesses",
    )
    connect_options(parser)
    return parser


def answer(index, model, question, method, k=5, max_rounds=None, early_stop=False):
    """Return each attempt in order. The last one is final for the retry policy."""
    if method == "compare-iterative":
        return [
            run(
                index,
                model,
                question,
                key,
                k,
                max_rounds=max_rounds if key in LOOP_METHODS else None,
                early_stop=early_stop and key in LOOP_METHODS,
            )
            for key in ("rag", "gar", "iterative", *LOOP_METHODS)
        ]
    if method in LOOP_METHODS:
        return [
            run(index, model, question, method, k, max_rounds=max_rounds, early_stop=early_stop)
        ]
    if max_rounds is not None or early_stop:
        raise ValueError("Loop controls require an evidence loop or compare-iterative")
    if method not in {"compare", "retry"}:
        return [run(index, model, question, method, k)]
    initial = run(index, model, question, "rag", k)
    if method == "retry" and initial.answer:
        return [initial]
    return [initial, run(index, model, question, "gar", k)]


def query(parser, args):
    index = None
    try:
        index = make_index(args.docs, args)
        if args.answer_first and args.method not in {"gar", "iterative", "retry", "compare"}:
            parser.error("--answer-first requires a reader that labels guesses")
        if (args.rounds is not None or args.early_stop) and args.method not in {
            *LOOP_METHODS,
            "compare-iterative",
        }:
            parser.error("Loop controls require an evidence loop or compare-iterative")
        model = (AnswerFirstModel if args.answer_first else LocalModel)(args.url, args.model)
        if args.method == "retrieve":
            docs = retrieve(index, model, args.question, args.k)
            if args.json:
                documents = [{"id": d.id, "title": d.title, "text": d.text} for d in docs]
                print(json.dumps(documents, ensure_ascii=False, indent=2))
            else:
                for i, d in enumerate(docs, 1):
                    print(f"{i}. {d.title} [{d.id}]\n{d.text}\n")
                if not docs:
                    print("No passages found.")
            return
        attempts = answer(
            index, model, args.question, args.method, args.k, args.rounds, args.early_stop
        )
        results = {}
        for result in attempts:
            if args.json:
                trace = trace_for_user(result, index)
                if result.verdicts:
                    trace["verification_order"] = (
                        "answer_first" if args.answer_first else "verdicts_first"
                    )
                results[result.method] = trace
            else:
                describe(result, index)
        if args.method == "retry":
            final = attempts[-1].method
            total = sum(r.seconds for r in attempts)
            if args.json:
                results = {"final_method": final, "seconds": total, "attempts": results}
            else:
                print(f"\nFinal answer from {final.upper()} · {total:.2f} s total")
        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
    except (OSError, ModelError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    finally:
        if index is not None:
            index.db.close()


def main():
    parser = argument_parser()
    query(parser, parser.parse_args())
