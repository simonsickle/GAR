import base64
import gzip
import json
import re
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

from gar import Document, Index, LocalModel
from gar.metrics import score
from gar.model import Call
from scripts.analyze import export, load
from scripts.benchmark import configuration, evaluate
from scripts.iteration_chart import chart
from scripts.iteration_results import (
    add_controls,
    audit_prefixes,
    check_configuration,
    check_disjoint,
    check_population,
    transfer,
    write_json,
)
from scripts.iteration_stats import attribution, diagnostics
from scripts.iteration_study import CONTROLS, TRIALS
from scripts.iteration_viewer import brief, coverage, make_experiment, render, verified
from tests.test_loop import Chain, hypothesis, response


class Reader(Chain):
    def generate(self, stage, system, user, schema, limit):
        if stage == "review":
            n = sum(len(r["sentences"]) for r in json.loads(user)["records"])
            if n == 1:
                return response([1], lookup=hypothesis("Embercall")), Call(stage, 0, 50, 10)
            if n == 2:
                return response([1, 2], lookup=hypothesis("Asterwave")), Call(stage, 0, 50, 10)
            return response([1, 2, 3], "Larkfield"), Call(stage, 0, 50, 10)
        return super().generate(stage, system, user, schema, limit)


class ResultTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.dataset = self.root / "data/hotpot"
        self.dataset.mkdir(parents=True)
        self.docs = [
            Document("a", "Dovetail", "Dovetail uses Embercall."),
            Document("b", "Embercall", "Embercall belongs to Asterwave."),
            Document("c", "Asterwave", "Asterwave works out of Larkfield."),
        ]
        self.idx = Index(self.docs)
        self.addCleanup(self.idx.db.close)
        self.case = {
            "id": "1",
            "question": "Where is the operator of Dovetail's service based?",
            "group": "chain",
            "answers": ["Larkfield"],
            "gold": ["a", "b", "c"],
        }
        (self.dataset / "docs.jsonl").write_text(
            "".join(json.dumps(vars(d)) + "\n" for d in self.docs)
        )
        (self.dataset / "questions.jsonl").write_text(json.dumps(self.case) + "\n")

    def generate(self, name, control=False):
        trial = (CONTROLS if control else TRIALS)[name]
        if control:
            name = f"controls/{name}"
        args = SimpleNamespace(
            data=self.dataset,
            start=0,
            limit=1,
            k=5,
            methods=list(trial.methods),
            rounds=4,
            early_stop=trial.early_stop,
            embed_url=None,
            links=False,
        )
        config = configuration(
            args, LocalModel(model=trial.model), self.idx, self.dataset / "questions.jsonl"
        )
        row = evaluate(
            self.idx,
            Reader([]),
            self.case,
            args.methods,
            5,
            early_stop=args.early_stop,
        )
        src, dest = self.root / "raw" / name, self.root / "export" / name
        src.mkdir(parents=True)
        write_json(src / "manifest.json", {"configuration": config})
        (src / "predictions.jsonl").write_text(json.dumps(row) + "\n")
        summary = export(src, dest, data=self.dataset, full=True, draws=15)
        titles = {d.id: d.title for d in self.docs}
        write_json(dest / "diagnostics.json", diagnostics([row], titles, 100))
        audit_prefixes(row, self.idx, 5)
        return config, [row], summary

    def test_study_settings_reject_drift(self):
        cfg, rows, _ = self.generate("hotpot")
        cfg.update(n=1500, start=2250, docs=66581)
        check_configuration("hotpot", cfg)
        for key, wrong in [
            ("seed", 7),
            ("start", 0),
            ("model", "changed"),
            ("loop", {}),
            ("links", {}),
            ("methods", []),
        ]:
            with self.assertRaises(ValueError):
                check_configuration("hotpot", {**cfg, key: wrong})
        with self.assertRaises(ValueError):
            check_population("hotpot", rows)

    def test_separate_control_export_and_viewer(self):
        self.generate("small")
        cfg, _, _ = self.generate("small", control=True)
        check_configuration("small", dict(cfg, n=750, start=2250, docs=66581), control=True)
        raw, out = self.root / "raw", self.root / "export"
        with (
            patch("scripts.iteration_results.check_configuration"),
            patch("scripts.iteration_results.DATA", self.root / "data"),
            patch("scripts.iteration_viewer.DATA", self.root / "data"),
            patch("scripts.iteration_results.DRAWS", 20),
            patch("builtins.print"),
        ):
            extra = add_controls(raw, out, full=True)
            self.assertEqual(extra["igar_minus_refine"]["small"]["em"]["ties"], 1)
            payload = make_experiment(out, "small", {"controls": extra}, defaultdict(set))
            self.assertTrue(payload["supplemental"])
            self.assertIn("refine-rag", payload["cases"][0]["runs"])
            self.assertIn("refine-rag", payload["groups"]["chain"])
            self.assertNotIn("refine-rag", load(out / "small")[1][0]["runs"])
            check = raw / "controls/small/manifest.json"
            write_json(check, {"configuration": dict(cfg, seed=123)})
            with self.assertRaisesRegex(ValueError, "Settings differ"):
                add_controls(raw, out)
            with self.assertRaisesRegex(ValueError, "Stale"):
                add_controls(self.root / "unexpected", out)

    def test_normalized_overlap_and_label_checks(self):
        check_disjoint("demo", [self.case], [])
        duplicate = {**self.case, "id": "other", "question": self.case["question"].upper() + "  "}
        with self.assertRaises(ValueError):
            check_disjoint("demo", [self.case], [duplicate])
        with self.assertRaises(ValueError):
            check_disjoint("demo", [duplicate, self.case], [])

    def test_full_archive_and_paired_early_reader(self):
        _, rows, _ = self.generate("hotpot")
        _, other, _ = self.generate("early")
        output = self.root / "export"
        with patch("scripts.iteration_viewer.DATA", self.root / "data"):
            needed = defaultdict(set)
            payload = make_experiment(
                output, "hotpot", {"attribution": attribution(rows, other, 30)}, needed
            )
            self.assertEqual(needed["hotpot"], {"a", "b", "c"})
            self.assertEqual(payload["scores"]["once"]["em"], 0)
            self.assertEqual(payload["scores"]["igar"]["em"], 1)
            self.assertEqual(payload["groups"]["chain"]["early"]["em"], 1)
            self.assertEqual(payload["comparisons"]["once"]["em"]["wins"], 1)
            self.assertEqual(payload["groups"]["chain"]["question-early"]["em"], 1)
            self.assertEqual(payload["comparisons"]["question-once"]["em"]["wins"], 1)
            self.assertFalse(payload["cases"][0]["runs"]["question-early"]["drafts"])
            self.assertEqual(len(payload["cases"][0]["runs"]["question-once"]["rounds"]), 1)
            self.assertEqual(
                payload["cases"][0]["runs"]["igar"]["rounds"][-1]["facts"][-1]["document"], "c"
            )
            ElementTree.fromstring(chart(payload))
            self.assertEqual(
                transfer(rows, rows, 30)["compact_minus_qwen4"]["igar"]["em"]["difference"], 0
            )
            copy = self.root / "copy"
            export(output / "hotpot", copy, data=self.dataset, full=True, draws=15)
            self.assertEqual(load(copy), load(output / "hotpot"))
            for filename in ("scores.csv", "summary.json", "predictions.jsonl.gz", "manifest.json"):
                self.assertEqual(
                    (output / "hotpot" / filename).read_bytes(), (copy / filename).read_bytes()
                )
            (output / "hotpot/predictions.jsonl.gz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Modified archive"):
                verified(output, "hotpot")

    def test_viewer_escapes_untrusted_strings_and_matches_scores(self):
        trace = evaluate(self.idx, Reader([]), self.case, ["igar"], 5)["runs"]["igar"]
        needed = set()
        item = brief(trace, self.case, needed)
        self.assertEqual(item["em"], score(trace, self.case)["em"])
        self.assertTrue(item["rounds"][0]["lookups"][0]["queries"])
        self.assertEqual(
            item["tokens"], sum(c["input_tokens"] + c["output_tokens"] for c in trace["calls"])
        )
        self.assertEqual(item["drafts"][0]["queries"][1], trace["searches"][2]["query"])
        self.assertTrue(set(item["citations"]) <= needed)
        payload = {"test": "</script><untrusted>", "example": item}
        html = render(payload)
        self.assertNotIn("</script><untrusted>", html)
        packed = re.search(r'<script id="data"[^>]*>([^<]+)</script>', html)[1]
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(packed))), payload)

    def test_coverage_counts_all_four_states_and_both_switches(self):
        def case(a, b, exact, other):
            return {
                "runs": {
                    "igar": {"all_retrieved": a, "em": exact},
                    "gar": {"all_retrieved": b, "em": other},
                }
            }

        rows = [case(1, 0, 1, 0), case(0, 1, 0, 1), case(1, 1, 0, 1), case(0, 0, 1, 1)]
        groups = coverage(rows, "gar")
        self.assertEqual(sum(v["n"] for v in groups.values()), len(rows))
        self.assertEqual(groups["gained"]["wins"], 1)
        self.assertEqual(groups["lost"]["losses"], 1)
        self.assertEqual(groups["both"]["losses"], 1)
        self.assertEqual(groups["neither"]["wins"], 0)
        self.assertEqual(groups["neither"]["igar_exact"], 1)
