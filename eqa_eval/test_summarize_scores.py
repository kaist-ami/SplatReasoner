"""CLI regression tests using a one-scene OpenEQA manifest."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class SummaryTests(unittest.TestCase):
    def summarize(self, predictions):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            manifest = {"eqa": {"hm3d": [{"scene_id": "alpha"}], "scannet": []}}
            questions = [{"question_id": key, "episode_history": "hm3d-v0/001-hm3d-" + scene,
                          "category": "object recognition"}
                         for key, scene in [("a", "alpha"), ("b", "alpha"), ("c", "beta")]]
            args = [sys.executable, str(Path(__file__).with_name("summarize_scores.py"))]
            for option, value in [("manifest", manifest), ("dataset", questions), ("pred_path", predictions)]:
                path = base / (option + ".json")
                path.write_text(json.dumps(value))
                args.extend(["--" + option, str(path)])
            return subprocess.run(args, capture_output=True, text=True)

    def test_no_scores(self):
        for predictions in ({}, {"c": 5}, {"unknown": 1}):
            with self.subTest(predictions=predictions):
                result = self.summarize(predictions)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No scores", result.stderr)
                self.assertNotIn("Total:", result.stdout)

    def test_partial_matches_still_work(self):
        result = self.summarize({"a": 5, "c": 1})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Total: 100.00", result.stdout)

    def test_all_matches(self):
        result = self.summarize({"a": 1, "b": 5})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("object recognition: 50.00", result.stdout)
        self.assertIn("Total: 50.00", result.stdout)
