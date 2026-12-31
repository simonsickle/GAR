import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ask import DEFAULT, SMALL
from scripts.iteration_study import TRIALS
from scripts.runtime_check import FILE, check, collect, parse_log


def log(task=1):
    return f"""Local path or server detail should never leave the log
slot print_timing: id 0 | task {task} | prompt eval time = 385.48 ms / 397 tokens
slot print_timing: id 0 | task {task} |        eval time =  74.40 ms /   9 tokens
slot print_timing: id 0 | task {task} |       total time = 459.88 ms / 406 tokens
slot      release: id 0 | task {task} | stop processing: n_tokens = 405, truncated = 0
"""


class RuntimeTests(unittest.TestCase):
    def test_one_supplemental_model(self):
        from scripts.iteration_study import control_trials

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "No trials"):
                check(root, trials=control_trials(root))
            (root / "small").mkdir()
            row = {
                "case": {"id": "id"},
                "runs": {"refine-rag": {"calls": [{"input_tokens": 397, "output_tokens": 9}]}},
            }
            (root / "small/predictions.jsonl").write_text(json.dumps(row) + "\n")
            path = root / "server.log"
            path.write_text(log())
            trials = control_trials(root)
            with self.assertRaisesRegex(ValueError, "one log"):
                collect(root, {DEFAULT: path}, trials=trials)
            collect(root, {SMALL: path}, trials=trials)
            self.assertEqual(check(root, trials=trials)["verified"]["small"]["calls"], 1)

    def test_complete_log(self):
        rows = list(parse_log((log() + log(500)).splitlines()))
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[0],
            {"input_tokens": 397, "output_tokens": 9, "prompt_ms": 385.48, "decode_ms": 74.4},
        )

    def test_strictly_sequential_and_complete(self):
        for bad in (
            log().replace("truncated = 0", "truncated = 1"),
            log().replace("task 1", "task 2", 1),
            log().replace("prompt eval", "eval"),
            "\n".join(log().splitlines()[:-1]),
        ):
            with self.assertRaises(ValueError):
                list(parse_log(bad.splitlines()))

    @patch("scripts.runtime_check.TRIALS", {"hotpot": TRIALS["hotpot"], "small": TRIALS["small"]})
    def test_reconciles_both_models_and_no_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            logs = {DEFAULT: root / "server.log", SMALL: root / "other.log"}
            for path in logs.values():
                path.write_text(log())
            row = {
                "case": {"id": "id"},
                "runs": {"igar": {"calls": [{"input_tokens": 397, "output_tokens": 9}]}},
            }
            for name in ("hotpot", "small"):
                (root / name).mkdir()
                (root / name / "predictions.jsonl").write_text(json.dumps(row) + "\n")
            logs[SMALL].write_text(log().replace("397", "396"))
            with self.assertRaisesRegex(ValueError, "Server usage differs"):
                collect(root, logs)
            self.assertFalse((root / FILE).exists())
            logs[SMALL].write_text(log())
            collect(root, logs)
            with self.assertRaises(FileExistsError):
                collect(root, logs)
            summary = check(root)
            self.assertEqual(summary["verified"]["small"]["calls"], 1)
            self.assertEqual(summary["verified"]["hotpot"]["output_tokens"], 9)
            text = gzip.decompress((root / FILE).read_bytes()).decode()
            self.assertNotIn("server detail", text)
            self.assertNotIn("task", text)
            (root / FILE).write_bytes(gzip.compress(text.replace("397", "0").encode()))
            with self.assertRaisesRegex(ValueError, "Server usage differs"):
                check(root)
