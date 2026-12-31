import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from scripts.iteration_study import CONTROLS, TRIALS, run_trial


class TrialTests(unittest.TestCase):
    def test_supplementary_trials_preserve_settings_and_do_not_repeat(self):
        self.assertEqual(set(CONTROLS), {"musique", "small", "squad", "withheld"})
        for name, control in CONTROLS.items():
            self.assertNotIn("refine-rag", TRIALS[name].methods)
            self.assertEqual(replace(TRIALS[name], methods=("refine-rag",)), control)

    def test_same_primary_cases_and_distinct_controls(self):
        primary = TRIALS["hotpot"]
        early = TRIALS["early"]
        self.assertEqual((primary.start, primary.n), (early.start, early.n))
        self.assertTrue(set(early.methods) <= set(primary.methods))
        self.assertFalse(primary.early_stop)
        self.assertTrue(early.early_stop)
        self.assertEqual(TRIALS["small"].start, primary.start)
        self.assertNotEqual(TRIALS["small"].model, primary.model)

    @patch("scripts.iteration_study.subprocess.run")
    @patch("builtins.print")
    def test_trial_parameters(self, mock_print, launch):
        for key, trial in TRIALS.items():
            run_trial(key, Path("/tmp"), "http://127.0.0.1:8888/v1")
            argv = launch.call_args.args[0]
            self.assertEqual(argv[argv.index("--url") + 1], "http://127.0.0.1:8888/v1")
            self.assertEqual(argv[argv.index("--start") + 1], str(trial.start))
            self.assertEqual(argv[argv.index("--limit") + 1], str(trial.n))
            self.assertEqual(
                argv[argv.index("--methods") + 1 : argv.index("--rounds")], list(trial.methods)
            )
            self.assertEqual("--early-stop" in argv, trial.early_stop)
            self.assertEqual(argv[argv.index("--rounds") + 1], str(trial.rounds))
            self.assertTrue(launch.call_args.kwargs["check"])


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        from gar import Document, Index

        self.idx = Index(
            [
                Document("a", "Dovetail", "Dovetail uses Embercall."),
                Document("b", "Embercall", "Embercall belongs to Asterwave."),
                Document("c", "Asterwave", "Asterwave works out of Larkfield."),
            ]
        )
        self.addCleanup(self.idx.db.close)
        self.case = {
            "id": "chain",
            "question": "Where is the operator of Dovetail's service based?",
            "answers": ["Larkfield"],
            "group": "chain",
            "gold": ["a", "b", "c"],
        }

    def rows(self, case, methods, early=False):
        from gar import run
        from tests.test_loop import Chain, hypothesis, response

        runs = {}
        for method in methods:
            client = Chain([])
            if early:
                client.reviews.insert(0, response([1], lookup=hypothesis("Embercall")))
            runs[method] = run(
                self.idx, client, case["question"], method, k=3, early_stop=early
            ).trace()
        return [{"case": case, "runs": runs}]

    def test_count_context_rescues_prefixes_and_calls(self):
        from scripts.iteration_stats import attribution, diagnostics

        rows = self.rows(self.case, TRIALS["hotpot"].methods)
        early = self.rows(self.case, TRIALS["early"].methods, True)
        titles = {k: d.title for k, d in self.idx.docs.items()}
        stats = diagnostics(rows, titles, 100)
        self.assertEqual(stats["context_changes"]["opening"], {"partial_to_full": 1})
        self.assertEqual(stats["usage"]["igar"]["distinct_documents"], 3)
        self.assertEqual(stats["usage"]["igar"]["calls"], 4)
        self.assertEqual(stats["answer_changes"]["rag"], {"no_overlap_to_exact": 1})
        self.assertEqual(stats["draft_outcomes"]["igar"]["recovered_with_exact_sources"], 1)
        self.assertEqual(stats["depth"]["igar"]["2"]["scores"]["em"], 0)
        self.assertEqual(stats["depth"]["igar"]["3"]["scores"]["em"], 1)
        self.assertEqual(stats["clustered_em"]["rag"]["difference"], 1)
        effects = attribution(rows, early, 50)
        self.assertEqual(effects["contrasts"]["draft_loop_minus_draft_once"]["em"]["difference"], 1)
        self.assertEqual(effects["draft_effect_loop_minus_once"]["difference"], 0)
        self.assertEqual(effects["first_search_agreement"], 1)
        early[0]["case"] = dict(self.case, id="other")
        with self.assertRaises(ValueError):
            attribution(rows, early, 50)

    def test_rankings_are_distinct_from_visible_and_cited_evidence(self):
        from scripts.iteration_stats import stages

        rows = self.rows(self.case, ("igar",))
        trace = rows[0]["runs"]["igar"]
        counts = stages(rows, "igar")
        self.assertEqual(counts["first_context"], 0)
        self.assertEqual(counts["joint"], 1)
        # Simulate a fourth reference lurking at rank six in a later search.
        rows[0]["case"] = dict(self.case, gold=[*self.case["gold"], "missing"])
        trace["rounds"][1]["searches"][0]["hits"] = list("cbxyz") + ["missing"]
        counts = stages(rows, "igar")
        self.assertEqual(counts["any_ranking_top_5"], 0)
        self.assertEqual(counts["any_ranking_top_20"], 1)
        self.assertEqual(counts["ever_shown"], 0)
        trace["rounds"][1]["retrieved"].append("missing")
        counts = stages(rows, "igar")
        self.assertEqual(counts["ever_shown"], 1)
        self.assertEqual(counts["final_context"], 0)
        self.assertEqual(counts["exact_citation_set"], 0)
        self.assertEqual(counts["joint"], 0)

    def test_withheld_reports_abstention(self):
        from scripts.iteration_stats import withheld

        case = dict(self.case, answers=[], gold=[])
        before = self.rows(case, ("rag", "gar", "iterative"))
        after = self.rows(case, ("igar",))
        study = withheld(after, before, 50)
        self.assertEqual(study["scores"]["igar"], {"n": 1, "blank": 0, "abstain": 0.0})
        self.assertEqual(study["igar_minus"]["gar"]["ties"], 1)
        after[0]["runs"]["igar"]["searches"][0]["hits"] = []
        with self.assertRaises(ValueError):
            withheld(after, before, 50)

    def test_controls_require_matching_inputs(self):
        from scripts.iteration_stats import compare_control

        for case, metric in [(self.case, "em"), (dict(self.case, gold=[], answers=[]), "abstain")]:
            base = self.rows(case, ("igar",))
            other = self.rows(case, ("refine-rag",))
            self.assertEqual(compare_control(base, other, 15)[metric]["ties"], 1)
            with self.assertRaisesRegex(ValueError, "methods"):
                compare_control(base, base, 15)
            other[0]["runs"]["refine-rag"]["searches"][0]["hits"] = []
            with self.assertRaisesRegex(ValueError, "Question search"):
                compare_control(base, other, 15)
