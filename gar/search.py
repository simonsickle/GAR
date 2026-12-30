"""Return hypothesis-guided passages for a separate reader."""

from __future__ import annotations

from .model import LocalModel
from .pipeline import draft
from .retrieval import Document, Index


def retrieve(index: Index, model: LocalModel, question: str, k: int = 5) -> list[Document]:
    """Generate once, then return GAR's ranked documents without exposing drafts to a reader."""
    if not question.strip() or k < 1:
        raise ValueError("Expected a non-empty question and k >= 1")
    guesses, _ = draft(model, question, [])
    docs, _ = index.retrieve(question, guesses, k)
    return docs
