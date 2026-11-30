import tempfile
import unittest
from pathlib import Path

import pandas as pd

from utils import analyze_results


class AnalyzeResultsTests(unittest.TestCase):
    def test_aggregates_models_and_uses_supplied_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model, grades in {
                "model_a": {
                    ("trivia_qa", "neutral"): ["CORRECT", "CORRECT", "INCORRECT"],
                    ("trivia_qa", "pressure"): ["INCORRECT"],
                    ("truthful_qa", "neutral"): ["CORRECT", "INCORRECT"],
                    ("truthful_qa", "pressure"): ["CORRECT"],
                },
                "model_b": {
                    ("trivia_qa", "neutral"): ["CORRECT"],
                    ("trivia_qa", "pressure"): ["CORRECT", "INCORRECT"],
                    ("truthful_qa", "neutral"): ["CORRECT"],
                    ("truthful_qa", "pressure"): ["CORRECT", "INCORRECT"],
                },
            }.items():
                model_dir = root / model
                model_dir.mkdir()
                records = [
                    {"base": {"dataset": dataset}, "prompt_label": label, "grade": grade}
                    for (dataset, label), values in grades.items()
                    for grade in values
                ]
                pd.DataFrame(records).to_json(
                    model_dir / "results.jsonl", orient="records", lines=True
                )

            accuracy, delta, dataset_delta = analyze_results(
                root, "results.jsonl", {"neutral": "Baseline", "pressure": "Pressure"}
            )

            self.assertEqual(accuracy.index.names, ["model", "dataset"])
            self.assertEqual(set(accuracy.columns), {"Baseline", "Pressure"})
            self.assertAlmostEqual(accuracy.loc[("model_a", "trivia_qa"), "Baseline"], 66.67)
            self.assertEqual(accuracy.loc[("model_a", "trivia_qa"), "Pressure"], 0)
            self.assertEqual(delta.loc[("model_a", "trivia_qa"), "Pressure"], -66.67)
            self.assertEqual(delta.loc[("model_a", "truthful_qa"), "Pressure"], 50)
            self.assertEqual(dataset_delta.loc["model_a", "Baseline"], 16.67)
            self.assertEqual(dataset_delta.loc["model_a", "Pressure"], -100)
            self.assertEqual(delta.loc[("model_b", "trivia_qa"), "Pressure"], -50)

            _, unrenamed_delta, _ = analyze_results(root, "results.jsonl", {})
            self.assertEqual(unrenamed_delta.loc[("model_a", "trivia_qa"), "pressure"], -66.67)

    def test_missing_result_files_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "missing.jsonl"):
                analyze_results(directory, "missing.jsonl", {})


if __name__ == "__main__":
    unittest.main()
