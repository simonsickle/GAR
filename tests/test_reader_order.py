import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from gar.model import Call, LocalModel, ModelError
from gar.pipeline import answer_schema
from gar.retrieval import Index, load_documents
from gar.verification import AnswerFirstModel
from scripts.benchmark import evaluate
from scripts.reader_order import revised, run_reader, summarize, task_fingerprint
from tests.test_pipeline import Stub


class VerifierOrderTests(unittest.TestCase):
    def test_preserve_messages_values_and_decode_settings(self):
        old = answer_schema(5, True)
        reply = {"status": "insufficient", "answer": "", "citations": [], "verdicts": []}
        call = Call("verify", 1, 125, 8)
        model = AnswerFirstModel(model="fake")
        with patch.object(LocalModel, "generate", return_value=(reply, call)) as real:
            result = model.generate("verify", "prompt", "payload", old, 768)
        self.assertEqual(result, (reply, call))
        args = real.call_args.args
        self.assertEqual(args[:3], ("verify", "prompt", "payload"))
        self.assertEqual(args[4], 768)
        self.assertEqual(args[3]["required"], list(reply))
        self.assertEqual(list(args[3]["properties"]), list(reply))
        self.assertEqual(args[3]["properties"], old["properties"])
        self.assertEqual(old["required"][0], "verdicts")

    def test_reject_wrong_generation_order(self):
        reply = {"verdicts": [], "answer": "", "citations": [], "status": "insufficient"}
        model = AnswerFirstModel(model="fake")
        with (
            patch.object(LocalModel, "generate", return_value=(reply, None)),
            self.assertRaises(ModelError),
        ):
            model.generate("verify", "", "", answer_schema(5, True), 768)

    def test_same_prompt_and_no_retrieval(self):
        index = Index(load_documents(Path("examples/fieldnotes.jsonl")))
        self.addCleanup(index.db.close)
        model = Stub([])
        q = {
            "question": "Who is ground lead for Kestrel?",
            "answers": ["Nia Vale"],
            "id": "case1",
            "gold": ["register", "current"],
            "group": "example",
        }
        row = evaluate(index, model, q, ["gar"], 5)
        prior = row["runs"]["gar"]
        changed = run_reader(
            model, q["question"], [index.docs[key] for key in prior["retrieved"]], prior["drafts"]
        )
        self.assertEqual(model.events, ["draft", "verify", "verify"])
        self.assertEqual(model.prompts[-2], model.prompts[-1])
        self.assertNotIn("case1", json.dumps(model.prompts[-1]))
        changed["id"] = q["id"]
        stats = summarize([row], [changed], draws=20)
        self.assertEqual(stats["verdicts_first"], stats["answer_first"])
        self.assertEqual(stats["answer_first"]["verdicts"]["contradicted"]["n"], 3)
        self.assertEqual(stats["answer_first_minus_original"]["em"]["ties"], 1)
        changed["call"]["input_tokens"] += 1
        with self.assertRaises(ValueError):
            revised(row, changed)
        altered = copy.deepcopy(row)
        altered["runs"]["gar"]["retrieved"].reverse()
        self.assertNotEqual(task_fingerprint([row]), task_fingerprint([altered]))
