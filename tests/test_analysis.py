import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gar.hybrid import Embedder, HybridIndex, build_vectors, combine
from gar.model import ModelError
from gar.retrieval import Document, Index, load_documents
from scripts.analyze import export, load, probe_replay, summarize, verify
from scripts.benchmark import evaluate
from scripts.contrasts import contrast
from scripts.intervention import experiment
from scripts.intervention import summarize as summarize_probe
from scripts.report import compact_trace, render
from scripts.sensitivity import clustered_interval, clusters
from tests.test_pipeline import Stub


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
        self.addCleanup(self.index.db.close)
        self.methods = ["rag", "gar", "blind", "iterative", "wide"]
        question = {
            "id": "1",
            "question": "Who is the ground lead for Kestrel?",
            "gold": ["register", "current"],
            "answers": ["Nia Vale"],
            "group": "field",
        }
        self.row = evaluate(self.index, Stub([]), question, self.methods, 3)
        self.rows = [self.row]

    def test_replay_and_pair_mismatch(self):
        verify(self.row, 3, self.index, repeat_search=True)
        bad = copy.deepcopy(self.row)
        bad["runs"]["blind"]["retrieved"].reverse()
        with self.assertRaises(ValueError):
            verify(bad, 3)
        bad = copy.deepcopy(self.row)
        bad["runs"]["iterative"]["searches"][0]["hits"].append("missing")
        with self.assertRaises(ValueError):
            verify(bad, 3, self.index, repeat_search=True)

    def test_report_matches_replay(self):
        outcomes = summarize(self.rows, self.methods, draws=50)
        self.assertEqual(outcomes["scores"]["gar"]["n"], 1)
        self.assertEqual(outcomes["gar_minus"]["rag"]["em"]["ties"], 1)
        probes = probe_replay(self.rows, self.index, 3)
        self.assertEqual(probes["all"], outcomes["scores"]["gar"]["all_retrieved"])
        self.assertEqual(probes["question"], outcomes["scores"]["rag"]["all_retrieved"])
        case = compact_trace(self.row["runs"]["gar"], self.row["case"])
        self.assertEqual(len(case["guesses"]), 3)
        self.assertEqual(len(case["ranks"]), 8)
        for key, rank in zip(self.row["case"]["gold"], case["ranks"][-1], strict=True):
            if key in case["retrieved"]:
                self.assertEqual(rank, case["retrieved"].index(key) + 1)
            else:
                self.assertIsNone(rank)
        self.assertNotIn("</script><evil>", render({"value": "</script><evil>"}))

    def test_difference_of_paired_effects(self):
        left, right = copy.deepcopy(self.rows), copy.deepcopy(self.rows)
        left[0]["runs"]["rag"]["answer"] = "miss"
        right[0]["runs"]["gar"]["answer"] = "miss"
        result = contrast(left, right, draws=10)
        self.assertEqual(result["gar_minus_rag"]["em"]["difference"], 2)
        self.assertEqual(result["identical_drafts"], 1)
        self.assertNotIn("p_exact", result["gar_minus_rag"]["em"])
        left[0]["case"]["question"] = "Different?"
        with self.assertRaises(ValueError):
            contrast(left, right, draws=10)

    def test_export_keeps_all_predictions(self):
        with tempfile.TemporaryDirectory() as name:
            raw, out = Path(name) / "input", Path(name) / "export"
            raw.mkdir()
            config = {"methods": self.methods, "n": 1, "k": 3}
            (raw / "manifest.json").write_text(json.dumps({"configuration": config}))
            path = raw / "predictions.jsonl"
            path.write_text(json.dumps(self.row) + "\n")
            export(raw, out, draws=20)
            meta, rows = load(out)
            self.assertEqual(meta["configuration"], config)
            self.assertEqual(rows, self.rows)
            path.write_text((json.dumps(self.row) + "\n") * 2)
            with self.assertRaises(ValueError):
                load(raw)

    def test_intervention_reuses_drafts_and_does_not_modify_source(self):
        model = Stub([])
        doc = Document("m", "memo", "Handover happened in 1995.")
        case = {"id": "1", "answers": ["1995"], "question": "When was handover?"}
        probe = experiment(case, doc, "2002", model)
        self.assertEqual(model.events.count("draft"), 1)
        self.assertEqual(model.events.count("verify"), 3)
        self.assertEqual(model.events.count("answer"), 3)
        passages = [request["passages"][0]["text"] for request in model.prompts[1:]]
        self.assertEqual(passages.count("Handover happened in 2002."), 2)
        self.assertEqual(passages.count("Handover happened in [year withheld]."), 2)
        self.assertIn("1995", doc.text)
        self.assertEqual(summarize_probe([probe])["all"]["n"], 1)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Optional hybrid dependency")
class HybridTests(unittest.TestCase):
    def test_hybrid_fusion_ties_and_consensus(self):
        self.assertEqual(combine(["x", "y"], ["z", "y"], 3), ["y", "x", "z"])

    def test_embeddings_sorted_and_validated(self):
        model = Embedder(model="test")
        values = [{"index": 1, "embedding": [1, 0]}, {"index": 0, "embedding": [0, 2]}]
        with patch.object(model, "_request", return_value={"data": values}):
            self.assertEqual(model.encode(["a", "b"]).tolist(), [[0, 1], [1, 0]])
            with self.assertRaises(ModelError):
                model.encode(["a"])
            values[0]["embedding"] = [0, 0]
            with self.assertRaises(ModelError):
                model.encode(["a", "b"])

    def test_embeddings_cached_only_for_identical_corpus(self):
        import numpy as np

        model = Embedder(model="test")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            vectors = np.array([[0, 1], [1, 0]], dtype="float32")
            with patch.object(model, "encode", return_value=vectors) as encode:
                _, key = build_vectors(["ab", "c"], model, directory)
                duplicate, key2 = build_vectors(["ab", "c"], model, directory)
                _, key3 = build_vectors(["a", "bc"], model, directory)
                self.assertEqual(encode.call_count, 2)
                self.assertEqual(key, key2)
                self.assertNotEqual(key, key3)
                self.assertTrue(np.array_equal(duplicate, vectors))

    def test_semantic_recall_without_shared_terms(self):
        import numpy as np

        docs = [Document("car", "Car", "Sedan"), Document("bot", "Robot", "Machine")]
        model = Embedder(model="test")
        with patch.object(model, "encode", side_effect=[np.eye(2), np.array([[1, 0]])]):
            index = HybridIndex(docs, model)
            self.addCleanup(index.db.close)
            self.assertEqual(index.search("automobile", 1), ["car"])
            self.assertEqual(index.search(""), [])


class ClusterTests(unittest.TestCase):
    def test_linked_sources_keep_groups_together(self):
        cases = [{"gold": refs} for refs in [["a", "b"], ["c", "d"], ["e", "f"], ["b", "c"]]]
        mapping = {k: k for k in "abcdef"}
        groups = clusters(cases, mapping)
        self.assertIn([0, 1, 3], groups)
        self.assertIn([2], groups)
        self.assertEqual(clustered_interval([1, 1, 1, 1], groups, 100)["ci95"], [1, 1])

    def test_separate_paragraphs_in_one_article(self):
        cases = [{"gold": ["a1"]}, {"gold": ["a2"]}, {"gold": ["b1"]}]
        self.assertEqual(clusters(cases, {"a1": "A", "a2": "A", "b1": "B"}), [[0, 1], [2]])
