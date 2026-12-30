import json
import tempfile
import unittest
from pathlib import Path

from gar.metrics import aggregate, answer_scores, exact_p, normalize, paired, score
from scripts.benchmark import check_resume, order_for


class ScoreTests(unittest.TestCase):
    def test_normalization_and_aliases(self):
        self.assertEqual(normalize(" The   Check-in, A test!"), "checkin test")
        self.assertEqual(answer_scores("A U.S.", ["USA", "US"]), (1, 1.0))
        self.assertEqual(answer_scores("no", ["no way"]), (0, 0.0))
        self.assertEqual(answer_scores("Los Angeles", ["Los Angeles Lakers"]), (0, 0.8))

    def test_abstention(self):
        self.assertEqual(answer_scores("", ["A"]), (0, 0.0))
        self.assertEqual(answer_scores("", [".", "elimination of French power"]), (0, 0.0))
        self.assertEqual(answer_scores("", []), (1, 1.0))
        self.assertEqual(answer_scores("unknown", []), (0, 0.0))

    def test_no_credit_for_correct_answers_with_wrong_sources(self):
        case = {"answers": ["Agatha Christie"], "gold": ["a", "b"]}
        trace = {
            "answer": "Agatha Christie",
            "retrieved": ["a", "b", "c"],
            "citations": ["a", "c"],
            "calls": [],
            "seconds": 0,
            "drafts": [{"answer": "Agatha"}],
        }
        stats = score(trace, case)
        self.assertEqual(stats["fixed"], 1)
        self.assertEqual(stats["outside"], 1)
        self.assertEqual(stats["em"], 1)
        self.assertEqual(stats["grounded_em"], 0)
        self.assertEqual(stats["citation_precision"], 0.5)
        self.assertEqual(stats["all_retrieved"], 1)
        trace["citations"] = ["b", "a"]
        self.assertEqual(score(trace, case)["grounded_em"], 1)
        trace["citations"] = ["b", "a", "c"]
        self.assertEqual(score(trace, case)["grounded_em"], 0)
        trace["citations"] = ["secret"]
        with self.assertRaises(ValueError):
            score(trace, case)

    def test_rejected_final_does_not_change_the_answer_or_score(self):
        from gar.metrics import rejected_final

        trace = {
            "answer": "The Moon",
            "citations": ["a"],
            "retrieved": ["a"],
            "calls": [],
            "seconds": 0,
            "drafts": [{"answer": "moon!"}, {"answer": "Moon"}],
            "verdicts": [{"label": "supported"}, {"label": "contradicted"}],
        }
        self.assertEqual(rejected_final(trace), [2])
        stats = score(trace, {"answers": ["Moon"], "gold": ["a"]})
        self.assertEqual(
            (stats["em"], stats["verdict_conflict"], stats["conflict_and_exact"]), (1, 1, 1)
        )
        trace["answer"] = ""
        self.assertEqual(rejected_final(trace), [])

    def test_mcnemar(self):
        self.assertEqual(exact_p(0, 0), 1)
        self.assertAlmostEqual(exact_p(10, 0), 2 / 1024)
        self.assertEqual(exact_p(4, 1), exact_p(1, 4))
        self.assertEqual(exact_p(4000, 4000), 1)

    def test_paired_interval(self):
        result = paired([1, 1, 1, 1], [0, 0, 0, 0], 100)
        self.assertEqual(result["ci95"], [1, 1])
        self.assertEqual(result["wins"], 4)
        self.assertEqual(result["ties"], 0)
        self.assertRaises(ValueError, paired, [1], [])
        self.assertEqual(paired([1, 0], [0, 1], 100), paired([1, 0], [0, 1], 100))

    def test_mixed_group_denominators(self):
        result = aggregate([{"em": 1, "recall": 0.4}, {"em": 0}])
        self.assertEqual(result["recall_n"], 1)
        self.assertEqual(result["recall"], 0.4)
        self.assertEqual(result["em"], 0.5)


class ResumeTests(unittest.TestCase):
    def test_order_is_stable_and_blind_follows_gar(self):
        methods = ["gar", "rag", "blind", "wide"]
        for i in range(20):
            order = order_for(methods, str(i))
            self.assertEqual(order, order_for(methods, str(i)))
            self.assertLess(order.index("gar"), order.index("blind"))

    def test_truncated_tail_and_changed_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            config = {"methods": ["gar"], "n": 2, "k": 3}
            cases = [{"id": 1}, {"id": 2}]
            path, n = check_resume(out, config, cases)
            self.assertEqual(n, 0)
            first = json.dumps({"case": cases[0], "runs": {"gar": {}}}) + "\n"
            path.write_text(first + '{"ca')
            self.assertEqual(check_resume(out, config, cases)[1], 1)
            self.assertEqual(path.read_text(), first)
            with self.assertRaises(ValueError):
                check_resume(out, {**config, "k": 4}, cases)
            with self.assertRaises(ValueError):
                check_resume(out, config, list(reversed(cases)))
