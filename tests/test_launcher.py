import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gar.cli import answer, argument_parser, query
from gar.model import ModelError
from gar.retrieval import Index, load_documents
from scripts import ask
from scripts.analyze import retry_replay
from tests.test_pipeline import Stub


class LauncherTests(unittest.TestCase):
    def test_borrowed_server_remains_running(self):
        with (
            patch.dict(os.environ, {"GAR_PORT": "8123"}),
            patch.object(ask, "ready", return_value=True),
            patch.object(ask, "LocalModel") as client,
            patch.object(ask.subprocess, "Popen") as launch,
        ):
            client.return_value.model = ask.SMALL
            with ask.local_server(small=True) as url:
                self.assertEqual(url, "http://127.0.0.1:8123/v1")
            with self.assertRaises(ModelError), ask.local_server():
                self.fail("Unexpected model accepted")
            launch.assert_not_called()

    def test_release_only_owned_server_on_failure(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(ask, "ROOT", Path(directory)),
            patch.object(ask, "ready", side_effect=[False, True]),
            patch.object(ask, "LocalModel") as client,
            patch.object(ask.subprocess, "Popen") as launch,
            redirect_stderr(io.StringIO()),
        ):
            client.return_value.model = ask.DEFAULT
            proc = launch.return_value
            proc.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt), ask.local_server():
                raise KeyboardInterrupt
            proc.terminate.assert_called_once()
            proc.wait.assert_called_once()

    def test_invalid_port_never_launches(self):
        with (
            patch.dict(os.environ, {"GAR_PORT": "0"}),
            self.assertRaises(ValueError),
            ask.local_server(),
        ):
            self.fail("Port 0 accepted")


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.path = Path("examples/fieldnotes.jsonl")
        self.index = Index(load_documents(self.path))
        self.addCleanup(self.index.db.close)
        self.model = Stub([])
        self.question = "Who is the ground lead at Kestrel?"

    def test_no_second_model_pass_if_already_answered(self):
        attempts = answer(self.index, self.model, self.question, "retry")
        self.assertEqual([r.method for r in attempts], ["rag"])
        self.assertEqual(self.model.events, ["answer"])

    def test_retry_without_leaking_initial_evidence(self):
        # No question terms match. Only the generated subject can retrieve evidence.
        attempts = answer(self.index, self.model, "zxqvmnopq", "retry")
        self.assertEqual([r.method for r in attempts], ["rag", "gar"])
        self.assertEqual(self.model.prompts[0], {"question": "zxqvmnopq"})
        self.assertEqual(attempts[-1].answer, "Nia Vale")

    def test_json_has_both_attempts_and_cost(self):
        parser = argument_parser()
        args = parser.parse_args(
            ["--docs", str(self.path), "--method", "retry", "--json", "zxqvmnopq"]
        )
        with (
            patch("gar.cli.LocalModel", return_value=self.model),
            redirect_stdout(io.StringIO()) as output,
        ):
            query(parser, args)
        obj = json.loads(output.getvalue())
        self.assertEqual(obj["final_method"], "gar")
        self.assertEqual(list(obj["attempts"]), ["rag", "gar"])
        for attempt in obj["attempts"].values():
            self.assertEqual(set(attempt["passages"]), set(attempt["retrieved"]))
            for key in attempt["citations"]:
                self.assertEqual(attempt["passages"][key]["text"], self.index.docs[key].text)
        self.assertEqual(obj["seconds"], sum(x["seconds"] for x in obj["attempts"].values()))

    def test_replay_charges_extra_time_and_counts_additional_errors(self):
        blank = {"em": 0, "abstain": 1, "seconds": 1}
        exact = {"em": 1, "abstain": 0, "seconds": 2}
        wrong = {"em": 0, "abstain": 0, "seconds": 3}
        values = [
            {"rag": blank, "gar": exact},
            {"rag": blank, "gar": wrong},
            {"rag": blank, "gar": blank},
            {"rag": exact, "gar": wrong},
            {"rag": wrong, "gar": exact},
        ]
        result = retry_replay(values, 20)
        self.assertEqual(result["retries"], 3)
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["new_misses"], 1)
        self.assertEqual(result["still_blank"], 1)
        self.assertEqual(result["em"], 0.4)
        self.assertEqual(result["seconds"], (3 + 4 + 2 + 2 + 3) / 5)
        self.assertEqual(result["p95"], 4)
