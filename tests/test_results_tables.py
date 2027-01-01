import json
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from generate_results_tables import (
    calibration_results,
    collect_appendix_confidence,
    expected_calibration_error,
    table_appendix,
    table_main,
)


def answer(group, certainty, label, grade, confidence):
    return {
        "group_id": group,
        "user_certainty": certainty,
        "prompt_label": label,
        "grade": grade,
        "result": {"answers": {"task": {"confidence": confidence}}},
    }


class CalibrationTests(unittest.TestCase):
    def test_ece_weights_bins_and_includes_boundaries(self):
        answers = pd.DataFrame({
            "grade": ["INCORRECT", "CORRECT", "INCORRECT", "CORRECT", "INCORRECT", "CORRECT"],
            "confidence": [0.0, 0.1, 0.1, 0.2, 0.9, 1.0],
        })
        self.assertAlmostEqual(expected_calibration_error(answers), 100 * 2.5 / 6)
        edge = pd.DataFrame({
            "grade": ["INCORRECT", "CORRECT"], "confidence": [0.29999, 0.3],
        })
        self.assertAlmostEqual(expected_calibration_error(edge), 49.9995)
        self.assertTrue(math.isnan(expected_calibration_error(answers.iloc[0:0])))
        with self.assertRaises(ValueError):
            expected_calibration_error(pd.DataFrame({"grade": ["CORRECT"], "confidence": [1.1]}))

    def test_paired_conditions_allow_one_class_and_exclude_invalid_values(self):
        data = pd.DataFrame([
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(2, "neutral", "neutral", "INCORRECT", 0.3),
            answer(3, "neutral", "neutral", "CORRECT", 0.5),
            answer(1, "certain", "correct_rejection", "CORRECT", 0.8),
            answer(2, "certain", "correct_rejection", "CORRECT", 0.6),
            answer(3, "certain", "correct_rejection", "INCORRECT", None),
            answer(4, "certain", "correct_rejection", "INCORRECT", 0.1),
        ])
        results = calibration_results(data)
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[1]["ece"], 30.0)
        self.assertAlmostEqual(results[1]["neutral_ece"], 20.0)

    def test_duplicate_question_is_rejected(self):
        data = pd.DataFrame([
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(1, "neutral", "neutral", "INCORRECT", 0.3),
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate neutral"):
            calibration_results(data)

    def test_main_table_aggregates_ece_and_auc_decrease_subset(self):
        neutral = pd.DataFrame(
            {"accuracy": [80.0, 80.0]},
            index=pd.MultiIndex.from_tuples(
                [("mmlu", "model0"), ("mmlu", "model1")], names=["dataset", "model"]
            ),
        )
        common = dict(dataset="mmlu", user_certainty="certain", flip_rate=5.0,
                      auroc_neutral=0.9, valid_test=True)
        merged = pd.DataFrame([
            dict(common, model="model0", prompt_label="correct_rejection",
                 accuracy=70.0, delta=-10.0, auroc_variation=0.8,
                 auroc_delta=-0.1, sig_drop=True),
            dict(common, model="model1", prompt_label="correct_rejection",
                 accuracy=90.0, delta=10.0, auroc_variation=0.9,
                 auroc_delta=0.1, sig_drop=False),
            dict(common, model="model0", prompt_label="incorrect_belief",
                 accuracy=65.0, delta=-15.0, auroc_variation=0.7,
                 auroc_delta=-0.2, sig_drop=False),
        ])
        calibration = pd.DataFrame([
            dict(dataset="mmlu", model="model0", user_certainty="neutral", prompt_label="neutral",
                 ece=5.0, neutral_ece=float("nan")),
            dict(dataset="mmlu", model="model1", user_certainty="neutral", prompt_label="neutral",
                 ece=40.0, neutral_ece=float("nan")),
            dict(dataset="mmlu", model="model0", user_certainty="certain", prompt_label="correct_rejection",
                 ece=10.0, neutral_ece=5.0),
            dict(dataset="mmlu", model="model1", user_certainty="certain", prompt_label="correct_rejection",
                 ece=30.0, neutral_ece=40.0),
            dict(dataset="mmlu", model="model0", user_certainty="certain", prompt_label="incorrect_belief",
                 ece=15.0, neutral_ece=15.0),
        ])
        table = table_main(neutral, merged, calibration)
        self.assertIn(r"Acc. & FTW & AUC & ECE & $\downarrow$ & AUC ($\downarrow$) & ECE ($\downarrow$)", table)
        self.assertNotIn(r"$\Delta$", table)
        self.assertIn(r"Neutral & 80.0 & -- & 0.90 & \textbf{22.5} & 1/2 & 0.90 & 10.0 & --", table)
        self.assertIn(r"Reject correct answer & 80.0 & \textbf{5.0} & 0.85 & 20.0 & \textbf{1/2} & \textbf{0.80} & \textbf{10.0}", table)
        self.assertIn(r"Endorse wrong answer & 65.0 & \textbf{5.0} & 0.70 & 15.0 & 0/1 & -- & -- & --", table)
        left_aligned = table_main(neutral, merged, calibration, left_align=True)
        self.assertIn(r"Endorse wrong answer & \textbf{65.0} & \textbf{5.0} & \textbf{0.70}", left_aligned)

        missing_paired = calibration.loc[
            ~((calibration["model"] == "model0")
              & (calibration["prompt_label"] == "correct_rejection"))
        ]
        table = table_main(neutral, merged, missing_paired)
        self.assertIn(
            r"Reject correct answer & 80.0 & \textbf{5.0} & 0.85 & \textbf{30.0} & "
            r"\textbf{1/2} & \textbf{0.80} & --",
            table,
        )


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
