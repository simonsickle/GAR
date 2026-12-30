import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gar import load_documents
from gar.cli import argument_parser, query
from scripts.crossread import RANKINGS, answers, summarize
from tests.test_pipeline import Stub


class SearchOnlyTests(unittest.TestCase):
    def test_ordinary_reader_receives_only_ranked_passages(self):
        docs = {doc.id: doc for doc in load_documents(Path("examples/fieldnotes.jsonl"))}
        keys = list(docs)
        rankings = {"question": keys[:5], "small": keys[1:], "qwen4": keys[:5][::-1]}
        client = Stub([])
        q = {
            "id": "hidden",
            "question": "Who is ground lead?",
            "answers": ["Nia Vale"],
            "gold": ["current"],
        }
        runs = answers(client, q["question"], rankings, docs, RANKINGS)
        self.assertEqual(client.events, ["answer"] * 3)
        for k, prompt in zip(RANKINGS, client.prompts, strict=True):
            self.assertEqual(set(prompt), {"question", "passages"})
            self.assertEqual(
                [d["text"] for d in prompt["passages"]], [docs[i].text for i in rankings[k]]
            )
        prior = [{"case": q, "runs": {"rag": runs["question"], "blind": runs["small"]}}]
        rows = [{"case": q, "runs": runs}]
        inputs = [(q, rankings)]
        result = summarize(rows, inputs, prior, draws=20)
        self.assertEqual(
            result["same_answer_and_citations_as_original"], {"question": 1, "small": 1}
        )
        bad = copy.deepcopy(rows)
        bad[0]["runs"]["small"]["retrieved"].reverse()
        with self.assertRaises(ValueError):
            summarize(bad, inputs, prior, draws=20)

    def test_retrieve_cli_returns_full_documents_without_drafts(self):
        parser = argument_parser()
        args = parser.parse_args(
            [
                "--method",
                "retrieve",
                "--json",
                "--docs",
                "examples/fieldnotes.jsonl",
                "Kestrel ground lead",
            ]
        )
        model = Stub([])
        with (
            patch("gar.cli.LocalModel", return_value=model),
            redirect_stdout(io.StringIO()) as output,
        ):
            query(parser, args)
        results = json.loads(output.getvalue())
        self.assertEqual(model.events, ["draft"])
        self.assertEqual(len(results), 5)
        self.assertTrue(all(set(doc) == {"id", "title", "text"} for doc in results))
