import json
import unittest

from scripts.chain_data import new_cases, normalized, source_reuse, twowiki


class DataTests(unittest.TestCase):
    def test_split_uses_only_new_questions_and_sets(self):
        old = [{"id": "1", "question": "Already asked", "gold": ["x", "y"], "group": "g"}]
        options = [
            dict(old[0], id="2", question=" already    ASKED ", gold=["n", "w"]),
            dict(old[0], id="3", question="New", gold=["y", "x"]),
            dict(old[0], id="4", question="Fresh", gold=["m", "n"]),
            dict(old[0], id="5", question="Also new", gold=["x", "z"]),
        ]
        self.assertEqual(new_cases(options, {"g": 2}, old), new_cases(options[::-1], {"g": 2}, old))
        result = new_cases(options, {"*": 2}, old)
        self.assertEqual({r["id"] for r in result}, {"4", "5"})
        self.assertEqual(source_reuse(old, result), {"g": {"0": 1, "1": 1}})
        titles = {k: k for k in "mnwxyz"}
        self.assertEqual(new_cases(options, {"g": 1}, old, titles=titles)[0]["id"], "4")
        with self.assertRaises(ValueError):
            new_cases(options, {"g": 1}, old, titles=titles, exclude={"M"})
        self.assertEqual(normalized("  New_York  "), "new york")

    def test_pool_and_exact_paragraph_resolution(self):
        ctx = [[f"title {i}", ["First.", "Second."]] for i in range(4)]
        gold = [[name, 1] for name, _ in ctx]
        row = ("id", "q", "a", "bridge_comparison", json.dumps(ctx), json.dumps(gold))
        distractor = ("id2", "q", "a", "inference", json.dumps([["title 0", ["Another."]]]), "[]")
        docs, qs = twowiki([row, distractor])
        self.assertEqual(len(docs), 5)
        self.assertEqual(len(qs), 1)
        self.assertEqual({docs[key]["text"] for key in qs[0]["gold"]}, {"First. Second."})
        with self.assertRaises(ValueError):
            twowiki([(*row[:-1], json.dumps([["title 1", 4]]))])
