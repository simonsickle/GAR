"""A model-free control for multi-hop retrieval on corpora with meaningful titles."""

from __future__ import annotations

from collections import defaultdict
from math import sqrt

from .retrieval import Index, phrase, terms


class LinkedIndex(Index):
    """Follow literal title mentions from the first three BM25 hits.

    These are inferred references, not Wikipedia hyperlinks or support labels.
    Apply the same policy to question and probe searches in both conditions.
    """

    def __init__(self, docs):
        super().__init__(docs)
        self.titles = defaultdict(list)
        for key, doc in self.docs.items():
            topic = phrase(doc.title.split(" (")[0]).strip()
            if (
                len(topic) >= 4
                and not topic.isdecimal()
                and terms(topic)
                and len(topic.split()) <= 9
            ):
                self.titles[topic].append(key)

    def references(self, source: str):
        words = phrase(self.docs[source].text).split()
        seen = set()
        for i in range(len(words)):
            for j in range(min(len(words), i + 9), i, -1):
                name = " ".join(words[i:j])
                matches = self.titles.get(name)
                if not matches or len(matches) > 8:
                    continue
                if name not in seen:
                    seen.add(name)
                    for key in matches:
                        if key != source:
                            yield key, i, j - i, len(matches)
                break

    def search(self, query: str, depth: int = 20) -> list[str]:
        raw = super().search(query, depth)
        if depth <= 2 or not raw:
            return raw
        q = set(terms(query))
        score = {k: 1 / (1 + i / 10) for i, k in enumerate(raw, 1)}
        for rank, key in enumerate(raw[:3], 1):
            anchor = self.docs[key]
            name = phrase(anchor.title.split(" (")[0])
            missing = q - set(terms(anchor.text + " " + anchor.title))
            for target, position, words, ambiguity in self.references(key):
                doc = self.docs[target]
                tokens = set(terms(doc.title + " " + doc.text))
                # Prefer multi-word names, reciprocal mentions and terms missing
                # from the anchor. Downweight ambiguous names and later mentions.
                relevance = (
                    1
                    + int(words > 1)
                    + int(name in phrase(doc.text))
                    + len(q & tokens)
                    + len(missing & tokens)
                )
                relevance /= rank * sqrt(ambiguity) * (1 + position / 100)
                score[target] = max(score.get(target, 0), relevance)
        others = sorted(score.keys() - set(raw[:2]), key=lambda k: (-score[k], k))
        return (raw[:2] + others)[:depth]
