"""Optional GAR verifier that commits to an answer before grading the drafts."""

from __future__ import annotations

from .model import LocalModel, ModelError
from .pipeline import record


class AnswerFirstModel(LocalModel):
    def generate(self, stage, system, user, schema, limit):
        if stage != "verify":
            return super().generate(stage, system, user, schema, limit)
        # llama.cpp emits these required object properties in grammar order.
        # Do not change the prompt, allowed values, evidence or sampling settings.
        ordering = ("status", "answer", "citations", "verdicts")
        if set(schema["properties"]) != set(ordering):
            raise ModelError("Unexpected GAR verification schema")
        ordered = record(**{key: schema["properties"][key] for key in ordering})
        result, call = super().generate(stage, system, user, ordered, limit)
        if tuple(result) != ordering:
            raise ModelError("The local server did not honor the requested answer-first order")
        return result, call
