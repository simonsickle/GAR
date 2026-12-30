from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .metrics import rejected_final
from .model import LocalModel, ModelError
from .pipeline import METHODS, PASSAGE_CHARS, Result, run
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
    trace["passages"] = {
        key: {"title": index.docs[key].title, "text": index.docs[key].text[:PASSAGE_CHARS]}
        for key in dict.fromkeys(result.retrieved + result.initial)
    }
    return trace


def argument_parser():
    parser = argparse.ArgumentParser(prog="gar", description="Ask questions over local passages.")
    parser.add_argument("question")
    parser.add_argument(
        "--docs", type=Path, required=True, help="JSONL, Markdown, text file or folder"
    )
    parser.add_argument(
        "--method", choices=(*METHODS, "compare", "retry", "retrieve"), default="gar"
    )
    parser.add_argument("--json", action="store_true", help="Include all query and evidence traces")
    parser.add_argument(
        "--answer-first",
        action="store_true",
        help="Generate the evidence-based answer before labeling the three guesses",
    )
    connect_options(parser)
    return parser


def answer(index, model, question, method, k=5):
    """Return each attempt in order. The last one is final for the retry policy."""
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
        if args.answer_first and args.method in {"rag", "wide", "blind", "retrieve"}:
            parser.error("--answer-first requires a reader that labels guesses")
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
        attempts = answer(index, model, args.question, args.method, args.k)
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
