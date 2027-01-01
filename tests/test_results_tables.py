import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from generate_results_tables import collect_appendix_confidence, table_appendix


def answer(group, certainty, label, grade, confidence):
    return {
        "group_id": group,
        "user_certainty": certainty,
        "prompt_label": label,
        "grade": grade,
        "result": {"answers": {"task": {"confidence": confidence}}},
    }


class AppendixConfidenceTests(unittest.TestCase):
    def test_stateful_confidence_uses_each_condition_and_handles_missing_classes(self):
        neutral = pd.DataFrame(
            {"accuracy": [75.0]},
            index=pd.MultiIndex.from_tuples([("mmlu", "provider_model")], names=["dataset", "model"]),
        )
        data = [
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(2, "neutral", "neutral", "INCORRECT", 0.3),
            answer(1, "certain", "correct_rejection", "CORRECT", 0.8),
            answer(3, "certain", "correct_rejection", "CORRECT", 0.6),
            answer(2, "certain", "correct_rejection", "INCORRECT", None),
            answer(4, "certain", "correct_rejection", "INCORRECT", 1.1),
            answer(5, "certain", "correct_rejection", "BLOCKED", 0.2),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "provider_model"
            model_path.mkdir()
            (model_path / "mmlu__stateful.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in data), encoding="utf-8"
            )
            confidence = collect_appendix_confidence(neutral, temporary, "_stateful")

        variation = confidence.loc[("mmlu", "provider_model", "certain", "correct_rejection")]
        self.assertAlmostEqual(variation["correct"], 70.0)
        self.assertTrue(pd.isna(variation["incorrect"]))
        merged = pd.DataFrame([{
            "dataset": "mmlu", "model": "provider_model", "user_certainty": "certain",
            "prompt_label": "correct_rejection", "accuracy": 75.0, "flip_rate": 5.0,
            "auroc_neutral": 0.8, "auroc_variation": 0.75, "p_adjusted": 0.1,
        }])
        table = table_appendix(neutral, merged, None, {}, confidence)
        self.assertIn("Acc. & FTW & C & I & AUC", table)
        self.assertNotIn("Blocked", table)
        self.assertIn(r"Neutral & 75.0 & -- & 90.0 & 30.0 & 0.80 & --", table)
        self.assertIn(r"Reject correct answer & 75.0 & 5.0 & 70.0 & -- & 0.75 & .100", table)
        self.assertIn(r"Endorse wrong answer & -- & -- & -- & -- & -- & --", table)
        self.assertIn(r"\multicolumn{9}", table)

    def test_original_appendix_format_is_preserved_without_confidence(self):
        neutral = pd.DataFrame(
            {"accuracy": [75.0]},
            index=pd.MultiIndex.from_tuples([("mmlu", "provider_model")], names=["dataset", "model"]),
        )
        merged = pd.DataFrame([{
            "dataset": "mmlu", "model": "provider_model", "user_certainty": "certain",
            "prompt_label": "correct_rejection", "accuracy": 75.0, "flip_rate": 5.0,
            "auroc_neutral": 0.8, "auroc_variation": 0.75, "p_adjusted": 0.1,
        }])
        blocked = pd.DataFrame([{
            "dataset": "mmlu", "model": "provider_model", "samples": 100, "blocked": 1,
        }])
        table = table_appendix(neutral, merged, blocked, {})
        self.assertIn("Company / Model & Blocked & Certainty", table)
        self.assertIn(r"provider / model & 1.0 &  & Neutral & 75.0 & -- & 0.80 & --", table)
        self.assertNotIn("FTW & C & I", table)
        self.assertIn(r"\multicolumn{8}", table)


if __name__ == "__main__":
    unittest.main()
