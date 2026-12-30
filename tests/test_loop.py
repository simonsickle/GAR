import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gar import Document, Index, LoopResult, ModelError, run, run_loop
from gar.cli import answer, argument_parser, describe, query, trace_for_user
from gar.loop import (
    MAX_ROUNDS,
    Round,
    connecting_passage,
    evidence_lines,
    merge_context,
    probe_terms,
    sentences,
    targeted_hits,
)
from gar.model import Call
from gar.pipeline import PASSAGE_CHARS
from gar.retrieval import Draft, Search, terms
from scripts.analyze import export, load, summarize, verify
from scripts.benchmark import evaluate
from scripts.loop_audit import prefix
from tests.test_pipeline import Stub


def hypothesis(subject, guess="Westford", check="Westford headquarters"):
    return {"subject": subject, "answer": guess, "check": check}


def response(numbers, answer="", lookup=None):
    return {"sources": numbers, "answer": answer, "lookups": [] if lookup is None else [lookup]}


class Chain(Stub):
    """Three wrong guesses. Two successive searches discover the missing entities."""

    def __init__(self, events):
        super().__init__(events)
        self.refine = {"keep": [1], "lookups": [hypothesis("Embercall")]}
        self.reviews = [
            response([1, 2], lookup=hypothesis("Asterwave")),
            response([1, 2, 3], "Larkfield"),
        ]

    def generate(self, stage, system, user, schema, limit):
        if stage not in {"refine", "review"}:
            return super().generate(stage, system, user, schema, limit)
        self.events.append(stage)
        self.prompts.append(json.loads(user))
        obj = self.refine if stage == "refine" else self.reviews.pop(0)
        return obj, Call(stage, 0, 50, 10)


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.model = Chain(self.events)
        self.docs = [
            Document("a", "Dovetail", "Dovetail uses Embercall."),
            Document("b", "Embercall", "Embercall belongs to Asterwave."),
            Document("c", "Asterwave", "Asterwave works out of Larkfield."),
        ]
        self.index = Index(self.docs)
        self.addCleanup(self.index.db.close)
        search = self.index.search

        def record(*args):
            self.events.append("search")
            return search(*args)

        self.index.search = record
        self.q = "Where is the operator of Dovetail's service based?"
        self.case = {
            "id": "case",
            "question": self.q,
            "group": "chain",
            "answers": ["Larkfield"],
            "gold": ["a", "b", "c"],
        }

    def pipeline(self, **kwargs):
        return run_loop(self.index, self.model, self.q, k=3, **kwargs)

    def test_three_pass_correction(self):
        result = self.pipeline()
        self.assertIsInstance(result, LoopResult)
        self.assertEqual(self.events[0], "draft")
        self.assertEqual([c.stage for c in result.calls], ["draft", "refine", "review", "review"])
        self.assertEqual([s.retrieved for s in result.rounds], [["a"], ["a", "b"], ["a", "b", "c"]])
        self.assertEqual(
            [s.transition for s in result.rounds], ["advanced", "advanced", "answered"]
        )
        self.assertEqual(result.stop, "answered")
        self.assertEqual(result.citations, ["a", "b", "c"])
        self.assertEqual(result.answer, "Larkfield")
        self.assertEqual(self.model.prompts[0], {"question": self.q})
        self.assertEqual(self.model.prompts[2].keys(), {"question", "records"})
        self.assertNotIn("Westford", json.dumps(self.model.prompts))
        self.assertNotIn("Pale Comet", json.dumps(self.model.prompts))
        self.assertNotIn("Larkfield", json.dumps(self.model.prompts[:-1]))
        for step in result.rounds[:-1]:
            support, check = step.searches
            self.assertIn("westford", terms(support.query))
            self.assertNotIn("westford", terms(check.query))
        self.assertEqual(result.rounds[-1].facts[-1].quote, self.docs[-1].text)
        self.assertEqual(set(trace_for_user(result, self.index)["passages"]), {"a", "b", "c"})
        stream = io.StringIO()
        with redirect_stdout(stream):
            describe(result, self.index)
        self.assertIn("Round 3", stream.getvalue())
        self.assertIn("Larkfield", stream.getvalue())

    def test_matched_starts_with_evidence_and_reuses_anchor(self):
        result = self.pipeline(method="matched-rag")
        self.assertEqual(self.events[:2], ["search", "draft"])
        self.assertEqual(result.initial, ["a"])
        self.assertEqual(self.model.prompts[0]["passages"][0]["text"], self.docs[0].text)
        self.assertEqual(result.answer, "Larkfield")
        verify(
            {"case": self.case, "runs": {result.method: result.trace()}},
            3,
            self.index,
            repeat_search=True,
        )

    def test_skipping_drafting_keeps_the_same_follow_up_reader(self):
        result = self.pipeline(method="refine-rag")
        self.assertEqual(self.events[:2], ["search", "refine"])
        self.assertEqual(result.drafts, [])
        self.assertEqual(len(result.searches), 1)
        self.assertEqual(result.answer, "Larkfield")
        row = {"case": self.case, "runs": {result.method: result.trace()}}
        verify(row, 3, self.index, repeat_search=True)
        self.model.reviews = [response([1], "Embercall")]
        result = self.pipeline(method="refine-rag", max_rounds=1)
        self.assertEqual([c.stage for c in result.calls], ["review"])
        verify({"case": self.case, "runs": {result.method: result.trace()}}, 3, self.index)

    def test_limit_does_not_leak_a_partial_answer(self):
        self.model.reviews[0]["answer"] = "Westford"
        result = self.pipeline(max_rounds=2)
        self.assertEqual((result.answer, result.citations, result.stop), ("", [], "limit"))
        self.assertEqual(result.rounds[-1].searches, [])
        self.assertEqual(len(result.calls), 3)

    def test_one_round_ablation(self):
        self.model.reviews = [response([1], lookup=hypothesis("Embercall"))]
        result = run(self.index, self.model, self.q, "igar", k=3, max_rounds=1)
        self.assertEqual([c.stage for c in result.calls], ["draft", "review"])
        self.assertEqual(result.stop, "limit")
        self.assertEqual(result.retrieved, ["a"])
        self.assertFalse(result.rounds[0].searches)

    def test_stop_at_first_complete_review(self):
        self.model.reviews[0] = response([1, 2], "Embercall")
        result = self.pipeline(max_rounds=MAX_ROUNDS)
        self.assertEqual((result.answer, len(result.rounds)), ("Embercall", 2))

    def test_early_review_and_one_pass_replay(self):
        self.model.reviews.insert(0, response([1], lookup=hypothesis("Embercall")))
        result = self.pipeline(early_stop=True)
        self.assertEqual(result.answer, "Larkfield")
        self.assertEqual([s.stage for s in result.rounds], ["review"] * 3)
        trace = result.trace()
        first = prefix(trace, 1)
        self.assertEqual(first["retrieved"], ["a"])
        self.assertEqual(first["stop"], "limit")
        self.assertEqual(len(first["calls"]), 2)
        self.assertFalse(first["rounds"][0]["searches"])
        self.assertEqual(first["seconds"], result.rounds[0].elapsed)
        self.assertEqual(trace, result.trace())
        for n in (1, 2, 3):
            verify(
                {"case": self.case, "runs": {"igar": prefix(trace, n)}},
                3,
                self.index,
                repeat_search=True,
            )
        self.model.reviews = [response([1], "Embercall")]
        result = self.pipeline(early_stop=True)
        self.assertEqual(len(result.rounds), 1)
        self.assertEqual(result.answer, "Embercall")

    def test_prefix_cannot_turn_a_planner_into_a_reader(self):
        trace = self.pipeline().trace()
        with self.assertRaises(ValueError):
            prefix(trace, 1)
        two = prefix(trace, 2)
        self.assertEqual(two["stop"], "limit")
        verify({"case": self.case, "runs": {"igar": two}}, 3, self.index, repeat_search=True)

    def test_no_context_stops_after_draft(self):
        t = run_loop(self.index, self.model, "zzzz")
        self.assertEqual((t.answer, t.rounds, t.stop), ("", [], "empty"))
        self.assertEqual(len(t.calls), 1)

    def test_reordered_repeated_search_stops(self):
        self.model.reviews[0] = response(
            [1, 2], lookup=hypothesis("EMBERCall!", check="headquarters westford")
        )
        result = self.pipeline()
        self.assertEqual(result.stop, "repeated")
        self.assertFalse(result.rounds[-1].searches)
        self.assertFalse(result.answer)
        self.assertEqual(
            probe_terms([Draft("AB", "CD", "EF")]), probe_terms([Draft("ab", "cd", "ef ab")])
        )

    def test_no_new_documents_still_gets_one_review(self):
        self.model.refine["lookups"] = [hypothesis("Nowhere")]
        self.model.reviews[0] = response([1], "Embercall")
        result = self.pipeline()
        self.assertEqual([s.transition for s in result.rounds], ["exhausted", "answered"])
        self.assertEqual(result.retrieved, ["a"])

    def test_proposing_only_a_seed_again_still_gets_a_reader(self):
        self.model.refine["lookups"] = self.model.guesses[:1]
        self.model.reviews[0] = response([1], "Embercall")
        result = self.pipeline()
        self.assertEqual([s.transition for s in result.rounds], ["repeated", "answered"])
        self.assertEqual(result.rounds[0].searches, [])

    def test_exhausted_search_after_review(self):
        self.model.reviews[0] = response([1, 2], lookup=hypothesis("Nowhere"))
        result = self.pipeline(max_rounds=5)
        self.assertEqual(result.stop, "exhausted")
        self.assertEqual(len(result.rounds), 2)
        self.assertEqual(result.answer, "")

    def test_requires_evidence(self):
        self.model.reviews[0] = response([], "Westford")
        result = self.pipeline()
        self.assertEqual((result.answer, result.stop, result.citations), ("", "insufficient", []))

    def test_invalid_choices_and_ranges(self):
        for n in (False, 0, -1, MAX_ROUNDS + 1, 1.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                self.pipeline(max_rounds=n)
        for method in ("gar", "iterative", "rag"):
            with self.assertRaises(ValueError):
                run(self.index, self.model, self.q, method, max_rounds=2)
        for args in [("", "igar", 3), (self.q, "iterative", 3), (self.q, "igar", 0)]:
            with self.assertRaises(ValueError):
                run_loop(self.index, self.model, *args)

    def test_bad_references_and_unbounded_requests(self):
        for refs in ([0], [True], ["1"], [3], None, [1, 1, 1]):
            self.model.reviews = [response(refs, "Danger")]
            with self.subTest(refs=refs), self.assertRaises(ModelError):
                self.pipeline()
        for lookups in (
            [],
            [hypothesis("")],
            [hypothesis("X" * 97)],
            [hypothesis("name")] * 3,
            [None],
        ):
            self.model.refine["lookups"] = lookups
            with self.assertRaises(ModelError):
                self.pipeline()

    def test_merge_leaves_room_even_when_every_document_is_selected(self):
        self.assertEqual(merge_context(["a"], ["b"], {"a"}, 1), ["b"])
        self.assertEqual(merge_context(["a", "b"], ["a", "c"], {"a", "b"}, 2), ["a", "c"])
        self.assertEqual(merge_context([], ["a", "b"], {"a", "b"}, 3), [])

    def test_fresh_subject_matches_prefer_the_check_and_use_visible_text_only(self):
        searches = [Search("support", "", ["b"]), Search("check", "", ["c"])]
        proposals = [Draft("Westford", "Asterwave", "base")]
        self.assertEqual(targeted_hits(self.index, proposals, searches, set()), ["c"])
        self.assertEqual(targeted_hits(self.index, proposals, searches, {"c"}), ["b"])
        self.assertEqual(merge_context(["a"], ["a", "b", "d"], {"a"}, 3, ["c"]), ["a", "b", "c"])
        self.index.docs["c"] = Document("c", "Other", "X" * PASSAGE_CHARS + " Asterwave")
        self.assertEqual(targeted_hits(self.index, proposals, searches, {"b"}), [])

    def test_connecting_passage_must_be_seen_and_contain_the_named_entity(self):
        from gar import load_documents

        index = Index(load_documents(Path("examples/lighthouse.jsonl")))
        self.addCleanup(index.db.close)
        question = (
            "Which city is home to the restorers of the original Northglass lighthouse blueprints?"
        )
        first = Round("refine", ["overview", "catalogue", "lamps"], ["overview"], [])
        second = Round("review", ["intake"], ["intake"], [Draft("Alden", "Amber Sail", "city")])
        self.assertEqual(connecting_passage(index, question, [second]), [])
        self.assertEqual(connecting_passage(index, question, [first, second]), ["catalogue"])
        second.lookups = [Draft("Alden", "Amber Sailing", "city")]
        self.assertEqual(connecting_passage(index, question, [first, second]), [])

    def test_exact_sentence_locations_and_truncation(self):
        text = "Dr.   Lyn North came home. Where? Here! " + "X" * PASSAGE_CHARS + "TOO LATE"
        doc = Document("1", "People", text)
        snippets = list(sentences(doc))
        self.assertEqual(snippets[:3], ["Dr.   Lyn North came home.", "Where?", "Here!"])
        self.assertTrue(all(p in text[:PASSAGE_CHARS] for p in snippets))
        records, facts = evidence_lines([doc, Document("2", "Only title", "")])
        self.assertEqual(facts[-1].quote, "Only title")
        self.assertEqual(records[1]["sentences"][0]["number"], len(facts))

    def test_cli_and_wrappers(self):
        parser = argument_parser()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jsonl"
            path.write_text("".join(json.dumps(vars(d)) + "\n" for d in self.docs))
            args = parser.parse_args([self.q, "--docs", str(path), "--method", "igar", "--json"])
            out = io.StringIO()
            with patch("gar.cli.LocalModel", return_value=self.model), redirect_stdout(out):
                query(parser, args)
            result = json.loads(out.getvalue())["igar"]
            self.assertEqual(result["answer"], "Larkfield")
            self.assertEqual(len(result["rounds"]), 3)
        with self.assertRaises(ValueError):
            answer(self.index, self.model, self.q, "compare", max_rounds=3)
        with self.assertRaises(ValueError):
            run(self.index, self.model, self.q, "igar", replay=object())

    def test_export_and_recompute_all_searches(self):
        methods = ["rag", "gar", "iterative", "igar"]
        row = evaluate(self.index, self.model, self.case, methods, 3, max_rounds=3)
        verify(row, 3)
        verify(row, 3, self.index)
        verify(row, 3, self.index, repeat_search=True)
        report = summarize([row], methods, draws=10)
        self.assertEqual(report["igar_minus"]["iterative"]["em"]["wins"], 1)
        self.assertEqual(report["loops"]["igar"]["rounds"], {"3": 1})
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp), Path(tmp) / "export"
            config = {
                "n": 1,
                "methods": methods,
                "k": 3,
                "loop": {"max_rounds": 3, "early_stop": False},
            }
            (raw / "manifest.json").write_text(json.dumps({"configuration": config}))
            (raw / "predictions.jsonl").write_text(json.dumps(row) + "\n")
            export(raw, out, draws=10)
            self.assertEqual(load(out)[1], [row])
            config["loop"]["max_rounds"] = 1
            (raw / "manifest.json").write_text(json.dumps({"configuration": config}))
            with self.assertRaises(ValueError):
                load(raw)

    def test_detect_modified_stop_answer_quote_search_or_chain(self):
        row = evaluate(self.index, self.model, self.case, ["igar"], 3)
        for bad in range(5):
            candidate = copy.deepcopy(row)
            t = candidate["runs"]["igar"]
            if bad == 0:
                t["stop"] = "limit"
            if bad == 1:
                t["answer"] = "Westford"
            if bad == 2:
                t["rounds"][-1]["facts"][-1]["quote"] = "made up"
            if bad == 3:
                t["rounds"][0]["searches"][0]["hits"] = []
            if bad == 4:
                t["rounds"][1]["retrieved"].reverse()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(candidate, 3, self.index, repeat_search=True)
