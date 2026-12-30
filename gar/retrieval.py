"""SQLite FTS5 BM25. All methods search the same corpus without access to labels."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

STOP = frozenset(
    """a an and are as at be been by did do does for from had has have he her him his
    how in into is it its of on or she that the their these they this to was were what when where
    which who whom whose why with would you your yes no unknown""".split()  # noqa: SIM905
)


def terms(text: str) -> list[str]:
    clean = unicodedata.normalize("NFKD", text.casefold())
    clean = "".join(c for c in clean if not unicodedata.combining(c))
    tokens = re.findall(r"[^\W_]+", clean)
    return list(dict.fromkeys(t for t in tokens if t not in STOP and (len(t) > 1 or t.isdigit())))


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Draft:
    answer: str
    subject: str
    check: str


@dataclass
class Search:
    kind: str
    query: str
    hits: list[str]


def load_documents(path: Path) -> Iterable[Document]:
    """Read JSON Lines or split plain text / Markdown into overlapping passages."""
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    for item in files:
        if not item.is_file() or item.suffix.lower() not in {".md", ".txt", ".jsonl"}:
            continue
        source = str(item.relative_to(path)) if path.is_dir() else item.name
        if item.suffix.lower() == ".jsonl":
            with item.open(encoding="utf-8") as rows:
                for i, line in enumerate(rows, 1):
                    if line.strip():
                        row = json.loads(line)
                        yield Document(
                            str(row.get("id", f"{source}:{i}")),
                            row.get("title", source),
                            row["text"],
                        )
        else:
            words = item.read_text(encoding="utf-8").split()
            for i in range(0, len(words), 220):
                yield Document(f"{source}#{1 + i // 220}", source, " ".join(words[i : i + 260]))
                if i + 260 >= len(words):
                    break


class Index:
    def __init__(self, docs: Iterable[Document]):
        self.db = sqlite3.connect(":memory:")
        self.docs: dict[str, Document] = {}
        self.db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5("
            "doc_id UNINDEXED, title, body, tokenize='porter unicode61 remove_diacritics 2')"
        )

        def insert():
            for doc in docs:
                if not doc.id or doc.id in self.docs:
                    raise ValueError(f"Missing or duplicate document ID: {doc.id!r}")
                if not isinstance(doc.text, str) or not isinstance(doc.title, str):
                    raise TypeError(f"Passage {doc.id} needs a text and title string")
                self.docs[doc.id] = doc
                yield doc.id, doc.title, doc.text

        with self.db:
            self.db.executemany("INSERT INTO passages VALUES (?,?,?)", insert())
            self.db.execute("INSERT INTO passages(passages) VALUES ('optimize')")
        if not self.docs:
            raise ValueError("Empty corpus. Provide JSONL, Markdown or text files.")

    def search(self, query: str, depth: int = 20) -> list[str]:
        words = terms(query)[:48]
        if not words:
            return []
        expression = " OR ".join(f'"{w}"' for w in words)
        cursor = self.db.execute(
            "SELECT doc_id FROM passages WHERE passages MATCH ? "
            "ORDER BY bm25(passages,0,2.5,1),doc_id LIMIT ?",
            (expression, depth),
        )
        return [row[0] for row in cursor]

    def retrieve(
        self, question: str, drafts: list[Draft], k: int, anchor: Search | None = None
    ) -> tuple[list[Document], list[Search]]:
        if k < 1:
            raise ValueError("k must be positive")
        depth = max(20, k)
        anchor = anchor or Search("question", question, self.search(question, depth))
        searches = [anchor]
        if not drafts:
            return [self.docs[key] for key in anchor.hits[:k]], searches

        seen = {tuple(terms(question)): anchor.hits}
        for idx, draft in enumerate(drafts, 1):
            # Ask for the deciding fact independently, without the candidate answer.
            answer = terms(draft.answer)
            subject = terms(draft.subject)
            support = subject + answer
            challenge = [w for w in subject + terms(draft.check) if w not in answer]
            for kind, query in (("support", support), ("check", challenge)):
                words = tuple(dict.fromkeys(query))
                if words not in seen:
                    seen[words] = self.search(" ".join(words), depth)
                searches.append(Search(f"{kind} {idx}", " ".join(words), seen[words]))
        return self.fuse(searches, drafts, k), searches

    def fuse(
        self, searches: list[Search], drafts: list[Draft], k: int, *, use_checks: bool = True
    ) -> list[Document]:
        """Re-rank recorded hits. Replay can isolate a probe without calling the model."""
        anchor = searches[0]
        # Preserve half the slots for a search independent of the hypotheses.
        reserved = anchor.hits[: k // 2]
        context = [phrase(self.docs[key].text) for key in anchor.hits[:3]]
        question = phrase(anchor.query)
        base = reciprocal_ranks(anchor.hits)
        expansion: dict[str, float] = {}
        for i, draft in enumerate(drafts):
            agrees = reciprocal_ranks(searches[2 * i + 1].hits)
            tests = reciprocal_ranks(searches[2 * i + 2].hits) if use_checks else agrees
            answer = set(terms(draft.answer))
            subject = set(terms(draft.subject))
            check = set(terms(draft.check)) if use_checks else set()
            weight = 1.0 if i == 0 else 0.8
            for key in agrees.keys() | tests.keys():
                score = 0.45 * agrees.get(key, 0) + 0.55 * tests.get(key, 0)
                # Short, exact entities can be swamped by several keyword matches.
                # Reward the title only among passages actually found by this probe.
                name = self.docs[key].title
                title = set(terms(name))
                if title and (title <= subject or title == answer):
                    score += 0.22
                elif len(title) > 1 and title <= check:
                    score += 0.14
                topic = phrase(name.split(" (")[0])
                if (
                    title
                    and len(topic.strip()) >= 4
                    and topic not in question
                    and any(topic in text for text in context)
                ):
                    score += 0.18
                # Duplicated hypotheses cannot accumulate arbitrary voting power.
                expansion[key] = max(expansion.get(key, 0), weight * score)
        candidates = (base.keys() | expansion.keys()) - set(reserved)
        ranked = sorted(
            candidates, key=lambda d: (-(0.60 * base.get(d, 0) + expansion.get(d, 0)), d)
        )
        return [self.docs[key] for key in (reserved + ranked)[:k]]


def reciprocal_ranks(hits: list[str]) -> dict[str, float]:
    return {key: 1 / (4 + n) for n, key in enumerate(hits, 1)}


def phrase(text: str) -> str:
    """Match contiguous words including stopwords, never substrings of other words."""
    return " " + " ".join(re.findall(r"[^\W_]+", text.casefold())) + " "
