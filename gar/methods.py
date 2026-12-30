"""Public dispatch. Keep the original five baselines and their frozen prompts unchanged."""

from __future__ import annotations

from . import pipeline
from .loop import DEFAULT_ROUNDS, LOOP_METHODS, run_loop
from .model import LocalModel
from .pipeline import Result
from .retrieval import Index

METHODS = (*pipeline.METHODS, *LOOP_METHODS)


def run(
    index: Index,
    model: LocalModel,
    question: str,
    method: str = "gar",
    k: int = 5,
    replay: Result | None = None,
    *,
    max_rounds: int | None = None,
    early_stop: bool = False,
) -> Result:
    """Run a baseline or an evidence loop. A round is one pass over the current context."""
    if method in LOOP_METHODS:
        if replay is not None:
            raise ValueError("Only the original blind reader can replay a GAR search")
        rounds = DEFAULT_ROUNDS if max_rounds is None else max_rounds
        return run_loop(index, model, question, method, k, max_rounds=rounds, early_stop=early_stop)
    if max_rounds is not None or early_stop:
        raise ValueError("Loop controls require igar, matched-rag or refine-rag")
    return pipeline.run(index, model, question, method, k, replay)
