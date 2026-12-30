import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze import export, summarize
from scripts.report import compact_trace
from scripts.withheld import compare, select
from tests import test_analysis


class WithheldTests(unittest.TestCase):
    def setUp(self):
        # Reuse the paired example without inheriting its tests.
        fixture = test_analysis.AnalysisTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.row = fixture.row
        self.methods = fixture.methods

    def test_require_unique_aliases_and_check_titles(self):
        docs = [
            {"id": "a", "title": "Archive", "text": "Jade Foster, also known as Fern."},
            {"id": "b", "title": "Fern", "text": "Fosterston gardens."},
        ]
        case = {"question": "Who planted the trees?", "answers": ["Jade Foster"], "gold": ["a"]}
        for aliases in [["Fern"], ["Jade Foster", "Fern"], ["Jade Foster", "Jo"], ["absent"]]:
            self.assertEqual(list(select([dict(case, answers=aliases)], docs)), [])
        self.assertEqual(list(select([case], docs)), [case])
        self.assertEqual(list(select([dict(case, question="Was it Jade Foster?")], docs)), [])

    def test_removed_abstentions_have_no_labeled_retrieval_metrics(self):
        case = self.row["case"]
        case["answers"], case["gold"] = [], []
        trace = self.row["runs"]["gar"]
        item = compact_trace(trace, case)
        self.assertIsNone(item["found"])
        self.assertIsNone(item["joint"])
        results = summarize([self.row], self.methods, draws=20)
        self.assertEqual(results["outcome"], "abstention")
        self.assertIsNone(results["retry"])
        self.assertEqual(set(results["gar_minus"]["rag"]), {"abstain"})
        self.assertEqual(results["scores"]["gar"]["abstain"], 0)

    def test_removal_audit_catches_leaked_paragraph(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save(key, row):
                folder = root / key
                folder.mkdir(exist_ok=True)
                config = {"configuration": {"n": 1, "methods": self.methods, "k": 3}}
                (folder / "manifest.json").write_text(json.dumps(config))
                (folder / "predictions.jsonl").write_text(json.dumps(row) + "\n")

            original = copy.deepcopy(self.row)
            original["case"]["gold"] = ["withheld-id"]
            save("original", original)
            self.row["case"].update(answers=[], gold=[])
            save("removed", self.row)
            export(root / "removed", root / "copy", draws=20)
            result = compare(root / "original", root / "copy")
            self.assertEqual(result["methods"]["gar"]["original_exact_after"], 1)
            self.row["runs"]["rag"]["searches"][0]["hits"].append("withheld-id")
            save("removed", self.row)
            with self.assertRaises(ValueError):
                compare(root / "original", root / "removed")
