import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gar import retrieve
from gar.model import Call, LocalModel, ModelError
from gar.pipeline import cited, run
from gar.retrieval import Document, Draft, Index, load_documents, phrase, terms
from scripts.benchmark import evaluate


class Stub:
    """The three proposals are wrong. A verifier must be allowed to replace them."""

    def __init__(self, events):
        self.events = events
        self.prompts = []
        self.answer = {"answer": "Nia Vale", "citations": [1], "status": "found"}
        self.guesses = [
            {"answer": name, "subject": "Pale Comet", "check": f"{name} lead handover"}
            for name in ("Cal Tan", "Mai Finch", "Phil Carter")
        ]

    def generate(self, stage, system, user, schema, limit):
        self.events.append(stage)
        self.prompts.append(json.loads(user))
        data = self.answer.copy()
        if stage == "draft":
            data = {"drafts": self.guesses}
        if stage == "verify":
            data["verdicts"] = [{"label": "contradicted", "sources": [1]}] * 3
        return data, Call(stage, 0, 12, 6)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.model = Stub(self.events)
        self.index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
        self.addCleanup(self.index.db.close)
        self.q = "Who is the current ground lead for Kestrel observatory?"
        search = self.index.search

        def record(*args):
            self.events.append("search")
            return search(*args)

        self.index.search = record

    def test_gar_retrieves_after_drafting_and_replaces_all_guesses(self):
        result = run(self.index, self.model, self.q)
        self.assertEqual(self.events[0], "draft")
        self.assertIn("search", self.events[1:-1])
        self.assertEqual(self.events[-1], "verify")
        self.assertEqual(self.model.prompts[0], {"question": self.q})
        self.assertEqual(len(result.searches), 7)
        self.assertEqual(result.answer, "Nia Vale")
        self.assertNotIn(result.answer, [d.answer for d in result.drafts])
        self.assertEqual(len(result.verdicts), 3)
        for i, draft in enumerate(result.drafts):
            support, check = result.searches[2 * i + 1 : 2 * i + 3]
            self.assertTrue(set(terms(draft.answer)).issubset(terms(support.query)))
            self.assertFalse(set(terms(draft.answer)) & set(terms(check.query)))

    def test_drop_in_retriever_matches_gar_evidence_without_reader(self):
        docs = retrieve(self.index, self.model, self.q)
        self.assertTrue(all(isinstance(d, Document) for d in docs))
        self.assertEqual(self.events[0], "draft")
        self.assertEqual(set(self.events[1:]), {"search"})
        self.assertEqual(len(self.model.prompts), 1)
        self.assertEqual([d.id for d in docs], run(self.index, self.model, self.q).retrieved)
        with self.assertRaises(ValueError):
            retrieve(self.index, self.model, "  ")

    def test_rag_single_call(self):
        result = run(self.index, self.model, self.q, "rag", 3)
        self.assertEqual(self.events, ["search", "answer"])
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(len(result.retrieved), 3)
        self.assertNotIn("hypotheses", self.model.prompts[-1])

    def test_wide_budget(self):
        result = run(self.index, self.model, self.q, "wide", 3)
        self.assertEqual(len(result.retrieved), 6)
        self.assertEqual(len(result.calls), 1)

    def test_iterative_reads_before_drafting(self):
        result = run(self.index, self.model, self.q, "iterative", 3)
        self.assertEqual(self.events[:2], ["search", "draft"])
        self.assertEqual(len(self.model.prompts[0]["passages"]), 3)
        self.assertEqual(result.initial, result.searches[0].hits[:3])

    def test_blind_uses_identical_documents_without_hypotheses(self):
        gar = run(self.index, self.model, self.q)
        self.events.clear()
        blind = run(self.index, self.model, self.q, "blind", replay=gar)
        self.assertEqual(self.events, ["answer"])
        self.assertEqual(blind.retrieved, gar.retrieved)
        self.assertEqual(blind.calls[0], gar.calls[0])
        self.assertNotIn("hypotheses", self.model.prompts[-1])
        self.assertEqual(self.model.prompts[-1]["passages"], self.model.prompts[-2]["passages"])

    def test_reference_validation_and_dedup(self):
        doc = Document("id", "name", "text")
        self.assertEqual(cited([1, 1], [doc]), ["id"])
        for value in [[2], [0], [-1], ["1"], [True], [1.0], None]:
            with self.subTest(value=value), self.assertRaises(ModelError):
                cited(value, [doc])

    def test_unsubstantiated_answers_do_not_escape(self):
        self.model.answer["citations"] = []
        self.assertEqual(run(self.index, self.model, self.q).answer, "")
        self.model.answer.update(citations=[1], status="insufficient")
        result = run(self.index, self.model, self.q)
        self.assertEqual((result.answer, result.citations), ("", []))

    def test_no_hits_does_not_invoke_reader(self):
        result = run(self.index, self.model, "zxqvmnopq", "rag")
        self.assertEqual((result.answer, result.citations, result.calls), ("", [], []))

    def test_draft_schema_violations_fail_explicitly(self):
        self.model.guesses.pop()
        with self.assertRaises(ModelError):
            run(self.index, self.model, self.q)

    def test_eval_labels_never_enter_prompts(self):
        case = {
            "question": self.q,
            "id": "SECRET_ID",
            "answers": ["SECRET_ANSWER"],
            "gold": ["SECRET_GOLD"],
            "group": "SECRET_GROUP",
        }
        evaluate(self.index, self.model, case, ["rag", "gar", "wide", "iterative", "blind"], 3)
        self.assertNotIn("SECRET", json.dumps(self.model.prompts))

    def test_query_anchor_and_order(self):
        original = self.index.search(self.q)
        drafts = [Draft("unrelated", "Ember Grove", "Mai Finch leads")] * 3
        docs, searches = self.index.retrieve(self.q, drafts, 5)
        self.assertEqual([d.id for d in docs[:2]], original[:2])
        self.assertEqual(len(docs), len(set(docs)))
        self.assertEqual(docs, self.index.fuse(searches, drafts[:1], 5))

    def test_search_sanitization_and_unicode(self):
        self.assertEqual(terms('Nöel "OR" Noël where s_T'), ["noel"])
        self.assertNotIn(phrase("Mars"), phrase("Marshall"))
        self.assertEqual(self.index.search('* () " - NOT NEAR:'), [])
        self.assertIn("current", self.index.search('"Pale" AND Comet NOT *'))

    def test_load_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "memo.md").write_text(" ".join(f"w{i}" for i in range(450)))
            (directory / "blob.bin").write_bytes(b"not indexed")
            chunks = list(load_documents(directory))
            self.assertEqual(len(chunks), 2)
            self.assertIn("w220", chunks[0].text)
            self.assertTrue(chunks[-1].text.endswith("w449"))
            self.assertNotEqual(chunks[0].id, chunks[1].id)


class ModelTests(unittest.TestCase):
    def test_refuse_off_machine(self):
        for url in (
            "https://api.example.com/v1",
            "http://localhost@outside.example",
            "http://foo:bar@127.0.0.1",
            "http://127.0.0.1.example.org",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LocalModel(url, "local")

    def test_structured_response_and_greedy_decoding(self):
        model = LocalModel(model="fake")
        response = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"x":3}'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }
        with patch.object(model, "_request", return_value=response) as send:
            data, stats = model.generate("answer", "system", "user", {}, 50)
        self.assertEqual(data, {"x": 3})
        self.assertEqual(stats.output_tokens, 4)
        body = send.call_args.args[1]
        self.assertEqual(body["temperature"], 0)
        self.assertFalse(body["cache_prompt"])
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_truncated_content_is_not_silently_accepted(self):
        model = LocalModel(model="fake")
        with (
            patch.object(
                model, "_request", return_value={"choices": [{"finish_reason": "length"}]}
            ),
            self.assertRaises(ModelError),
        ):
            model.generate("draft", "", "", {}, 1)
