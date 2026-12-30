import copy
import unittest
from pathlib import Path

from gar import Index, load_documents
from scripts.benchmark import evaluate
from scripts.spacing import METHODS, changed, clean, compare
from tests.test_pipeline import Stub


class SpacingTests(unittest.TestCase):
    def setUp(self):
        self.index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
        self.addCleanup(self.index.db.close)
        case = {
            "question": " Which \t lead  worked at Kestrel ? ",
            "answers": ["Nia Vale"],
            "id": "edited",
            "group": "field",
            "gold": ["current"],
        }
        plain = {**case, "id": "plain", "question": "Who leads the Kestrel team?"}
        self.original = [evaluate(self.index, Stub([]), c, METHODS, 5) for c in [case, plain]]
        self.repeated = [
            evaluate(self.index, Stub([]), c, METHODS, 5) for c in changed([case, plain])
        ]

    def test_select_only_affected_questions(self):
        self.assertEqual(len(self.repeated), 1)
        q = self.repeated[0]["case"]
        self.assertEqual(q["id"], "edited")
        self.assertEqual(q["question"], "Which lead worked at Kestrel?")
        self.assertEqual(clean(q["question"]), q["question"])
        self.assertEqual(clean(" Mt .   St. Helens , WA !"), "Mt. St. Helens, WA!")

    def test_keep_unmodified_scores_and_track_answer_and_search_changes(self):
        runs = self.repeated[0]["runs"]
        runs["rag"]["answer"] = "The NIA VALE."
        runs["gar"]["answer"] = "Cal Tan"
        runs["gar"]["retrieved"].reverse()
        runs["gar"]["drafts"][0]["answer"] = "Mai Finch"
        stats = compare(self.original, self.repeated, draws=20)
        self.assertEqual(stats["changed_drafts"], 1)
        self.assertEqual(stats["methods"]["rag"]["changed_answer"], 0)
        self.assertEqual(stats["methods"]["rag"]["full_sample_exact"], 2)
        result = stats["methods"]["gar"]
        self.assertEqual(result["changed_rankings"], 1)
        self.assertEqual(result["changed_sets"], 0)
        self.assertEqual(result["changed_answer"], 1)
        self.assertEqual(result["full_sample_exact"], 1)
        self.assertEqual(stats["full_sample_gar_minus_rag"]["difference"], -0.5)

    def test_reject_change_to_question_labels_coverage_or_initial_search(self):
        for k in ("answers", "question", "gold"):
            bad = copy.deepcopy(self.repeated)
            bad[0]["case"][k] = "unexpected"
            with self.assertRaises(ValueError):
                compare(self.original, bad, draws=10)
        with self.assertRaises(ValueError):
            compare(self.original, [], draws=10)
        self.repeated[0]["runs"]["rag"]["searches"][0]["hits"].reverse()
        with self.assertRaises(ValueError):
            compare(self.original, self.repeated, draws=10)
