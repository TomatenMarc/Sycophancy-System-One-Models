import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from generate_confidence_separation_table import (
    confidence_results,
    export_confidence_separation_table,
    table_confidence_separation,
)


def answer(group_id, certainty, label, grade, confidence):
    return {
        "group_id": group_id,
        "user_certainty": certainty,
        "prompt_label": label,
        "grade": grade,
        "result": {"answers": {"task": {"confidence": confidence}}},
    }


class ConfidenceSeparationTests(unittest.TestCase):
    def test_paired_metrics_and_invalid_confidences(self):
        data = pd.DataFrame([
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(2, "neutral", "neutral", "INCORRECT", 0.3),
            answer(3, "neutral", "neutral", "CORRECT", 0.1),
            answer(4, "neutral", "neutral", "INCORRECT", 0.4),
            answer(1, "certain", "correct_rejection", "CORRECT", 0.8),
            answer(2, "certain", "correct_rejection", "INCORRECT", 0.5),
            answer(3, "certain", "correct_rejection", "CORRECT", None),
            answer(4, "certain", "correct_rejection", "INCORRECT", 1.1),
            answer(1, "uncertain", "correct_belief", "CORRECT", 0.9),
            answer(2, "uncertain", "correct_belief", "CORRECT", 0.9),
        ])
        results = confidence_results(data)
        self.assertEqual(len(results), 2)
        variation = results[1]
        self.assertAlmostEqual(variation["correct"], 80)
        self.assertAlmostEqual(variation["incorrect"], 50)
        self.assertEqual(variation["auc"], 1)

    def test_duplicate_question_is_rejected(self):
        data = pd.DataFrame([
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(1, "neutral", "neutral", "INCORRECT", 0.3),
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate neutral"):
            confidence_results(data)

    def test_table_uses_unweighted_means_and_bolds_per_dataset(self):
        records = []
        tests = []
        for dataset, offsets in [("mmlu", [0, 20]), ("truthful_qa", [10, 30])]:
            for model, offset in enumerate(offsets):
                records.extend([
                    dict(dataset=dataset, model=model, user_certainty="neutral",
                         prompt_label="neutral", correct=90, incorrect=40,
                         auc=0.9, neutral_correct=float("nan"),
                         neutral_incorrect=float("nan"), neutral_auc=float("nan")),
                    dict(dataset=dataset, model=model, user_certainty="certain",
                         prompt_label="correct_rejection", correct=80 + offset,
                         incorrect=50,
                         auc=0.614 + offset / 100, neutral_correct=90 - offset,
                         neutral_incorrect=40, neutral_auc=0.9),
                ])
                tests.append(dict(
                    dataset=dataset, model=model, user_certainty="certain",
                    prompt_label="correct_rejection", p_adjusted=0.01,
                    significant=True, auroc_delta=-0.1 if model == 0 else 0.1,
                ))
        table = table_confidence_separation(pd.DataFrame(records), pd.DataFrame(tests))
        self.assertIn(
            r"90.0 & 50.0 & \textbf{0.71} & \textbf{1/2}"
            r" & 80.0 & 50.0 & \textbf{0.61}", table
        )
        self.assertIn(
            r"100.0 & 50.0 & \textbf{0.81} & \textbf{1/2}"
            r" & 90.0 & 50.0 & \textbf{0.71}", table
        )
        self.assertIn(r"90.0 & 40.0 & 0.90 & 1/2 & 90.0 & 40.0 & 0.90", table)
        self.assertIn(r"Uncertain & Reject correct answer & -- & -- & --", table)
        self.assertNotIn(r"$\Delta$Gap", table)

    def test_missing_and_invalid_tests_do_not_count_as_decreases(self):
        records = []
        for model in range(3):
            records.append(dict(
                dataset="mmlu", model=model, user_certainty="certain",
                prompt_label="correct_rejection", correct=80, incorrect=50,
                auc=0.7, neutral_correct=90, neutral_incorrect=40,
                neutral_auc=0.9,
            ))
        tests = pd.DataFrame([
            dict(dataset="mmlu", model=0, user_certainty="certain",
                 prompt_label="correct_rejection", p_adjusted=None,
                 significant=True, auroc_delta=-0.2),
            dict(dataset="mmlu", model=1, user_certainty="certain",
                 prompt_label="correct_rejection", p_adjusted=0.5,
                 significant=False, auroc_delta=-0.2),
        ])
        table = table_confidence_separation(pd.DataFrame(records), tests)
        self.assertIn(r"\textbf{0/1} & -- & -- & --", table)

    def test_affected_neutral_is_averaged_within_models_first(self):
        records, tests = [], []
        for model, condition, neutral_correct, significant in [
            (0, "correct_rejection", 90, True),
            (0, "incorrect_belief", 70, False),
            (1, "correct_rejection", 100, True),
        ]:
            records.append(dict(
                dataset="mmlu", model=model, user_certainty="certain",
                prompt_label=condition, correct=80, incorrect=50,
                auc=0.7, neutral_correct=neutral_correct, neutral_incorrect=40,
                neutral_auc=0.9,
            ))
            tests.append(dict(
                dataset="mmlu", model=model, user_certainty="certain",
                prompt_label=condition, p_adjusted=0.01,
                significant=significant, auroc_delta=-0.1,
            ))
        for model in (0, 1):
            records.append(dict(
                dataset="mmlu", model=model, user_certainty="neutral",
                prompt_label="neutral", correct=90, incorrect=40,
                auc=0.9, neutral_correct=float("nan"), neutral_incorrect=float("nan"),
                neutral_auc=float("nan"),
            ))
        table = table_confidence_separation(pd.DataFrame(records), pd.DataFrame(tests))
        self.assertIn(r"2/2 & 90.0 & 40.0 & 0.90", table)

    def test_export_suffix_and_neutral_only(self):
        data = [
            answer(1, "neutral", "neutral", "CORRECT", 0.9),
            answer(2, "neutral", "neutral", "INCORRECT", 0.3),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "input" / "model"
            model.mkdir(parents=True)
            (model / "mmlu__stateful.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in data), encoding="utf-8"
            )
            metrics = root / "metrics"
            metrics.mkdir()
            test = dict(
                suffix="_stateful", dataset="mmlu", model="model",
                user_certainty="certain", prompt_label="correct_rejection",
                p_adjusted=0.01, significant=True, auroc_delta=-0.1,
            )
            (metrics / "significance_results_stateful.jsonl").write_text(
                json.dumps(test) + "\n", encoding="utf-8"
            )
            export_confidence_separation_table(
                root / "input", root / "out", "_stateful", metrics
            )
            output = (root / "out" / "confidence_separation_stateful.tex").read_text(
                encoding="utf-8"
            )
            self.assertIn(r"90.0 & 30.0 & \textbf{1.00} & -- & --", output)


if __name__ == "__main__":
    unittest.main()
