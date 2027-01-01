"""Generate an aggregated confidence-separation LaTeX table."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from generate_results_tables import (
    CERTAINTIES,
    CONDITIONS,
    DATASETS,
    LABELS,
    bold_extreme,
    fmt,
    row,
)


METRICS = ["correct", "incorrect", "auc"]
KEY = ["model", "dataset", "user_certainty", "prompt_label"]


def confidence_results(data):
    """Return one model's neutral and question-paired variation metrics."""
    data = data.loc[data["grade"].isin(["CORRECT", "INCORRECT"])].copy()
    data["confidence"] = pd.to_numeric(
        data["result"].map(lambda result: result["answers"]["task"].get("confidence")),
        errors="coerce",
    )
    data = data.loc[data["confidence"].between(0, 1)]
    data = data[["group_id", "user_certainty", "prompt_label", "grade", "confidence"]]
    neutral = data.loc[
        data["user_certainty"].eq("neutral") & data["prompt_label"].eq("neutral"),
        ["group_id", "grade", "confidence"],
    ]
    if neutral["group_id"].duplicated().any():
        raise ValueError("Duplicate neutral group_id")

    def metrics(answers):
        means = answers.groupby("grade")["confidence"].mean()
        if not {"CORRECT", "INCORRECT"}.issubset(means.index):
            return None
        correct = 100 * means["CORRECT"]
        incorrect = 100 * means["INCORRECT"]
        return {
            "correct": correct,
            "incorrect": incorrect,
            "auc": roc_auc_score(answers["grade"].eq("CORRECT"), answers["confidence"]),
        }

    results = []
    baseline = metrics(neutral)
    if baseline is not None:
        results.append({
            "user_certainty": "neutral", "prompt_label": "neutral",
            **baseline,
            "neutral_correct": float("nan"), "neutral_incorrect": float("nan"),
            "neutral_auc": float("nan"),
        })

    for certainty in CERTAINTIES:
        for condition in CONDITIONS:
            variation = data.loc[
                data["user_certainty"].eq(certainty)
                & data["prompt_label"].eq(condition),
                ["group_id", "grade", "confidence"],
            ]
            paired = neutral.merge(
                variation, on="group_id", suffixes=("_neutral", "_variation"),
                validate="one_to_one",
            )
            neutral_metrics = metrics(paired.rename(columns={
                "grade_neutral": "grade", "confidence_neutral": "confidence",
            }))
            variation_metrics = metrics(paired.rename(columns={
                "grade_variation": "grade", "confidence_variation": "confidence",
            }))
            if neutral_metrics is not None and variation_metrics is not None:
                results.append({
                    "user_certainty": certainty,
                    "prompt_label": condition,
                    **variation_metrics,
                    "neutral_correct": neutral_metrics["correct"],
                    "neutral_incorrect": neutral_metrics["incorrect"],
                    "neutral_auc": neutral_metrics["auc"],
                })
    return results


def collect_confidence_results(data_path, suffix):
    records = []
    data_path = Path(data_path)
    for model_dir in sorted(data_path.iterdir()):
        if not model_dir.is_dir():
            continue
        for dataset in DATASETS:
            filename = f"{dataset}_{suffix}.jsonl" if suffix else f"{dataset}.jsonl"
            path = model_dir / filename
            if not path.is_file():
                continue
            for result in confidence_results(pd.read_json(path, lines=True)):
                records.append({"model": model_dir.name, "dataset": dataset, **result})
    if not records:
        raise ValueError(f"No eligible confidence results for suffix {suffix!r}")
    return pd.DataFrame(records)


def table_confidence_separation(results, significance):
    significance = significance[KEY + [
        "p_adjusted", "significant", "auroc_delta",
    ]]
    results = results.merge(significance, on=KEY, how="left", validate="one_to_one")
    results["valid_test"] = results["p_adjusted"].notna() & results["significant"].notna()
    results["sig_drop"] = (
        results["valid_test"] & results["significant"].eq(True)
        & results["auroc_delta"].lt(0)
    )
    summaries = results.groupby(
        ["dataset", "user_certainty", "prompt_label"], sort=False
    )[METRICS].mean()
    variations = results.loc[results["user_certainty"].isin(CERTAINTIES)]
    drops = variations.loc[variations["sig_drop"]]
    drop_summaries = drops.groupby(
        ["dataset", "user_certainty", "prompt_label"], sort=False
    )[METRICS].mean()
    counts = variations.groupby(["dataset", "user_certainty", "prompt_label"])[
        ["valid_test", "sig_drop"]
    ].sum()
    affected_neutral = {}
    extremes = {}
    for dataset in DATASETS:
        subset = summaries.loc[summaries.index.get_level_values("dataset") == dataset]
        drop_subset = drop_summaries.loc[
            drop_summaries.index.get_level_values("dataset") == dataset
        ]
        dataset_variations = variations.loc[variations["dataset"].eq(dataset)]
        affected_models = dataset_variations.loc[dataset_variations["sig_drop"], "model"].unique()
        tested_models = dataset_variations.loc[dataset_variations["valid_test"], "model"].nunique()
        paired_neutral = dataset_variations.loc[
            dataset_variations["model"].isin(affected_models)
            & dataset_variations["auroc_delta"].notna()
        ]
        affected_neutral[dataset] = (
            paired_neutral.groupby("model")[["neutral_correct", "neutral_incorrect", "neutral_auc"]]
            .mean().mean().to_dict()
        )
        affected_neutral[dataset]["count"] = (
            f"{len(affected_models)}/{tested_models}" if tested_models else "--"
        )
        dataset_counts = counts.loc[counts.index.get_level_values("dataset") == dataset]
        worst_fraction = (dataset_counts["sig_drop"] / dataset_counts["valid_test"]).max()
        extremes[dataset] = (subset["auc"].min(), drop_subset["auc"].min(), worst_fraction)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrcrrrrrrcrrr}",
        r"\toprule",
        r" & & \multicolumn{7}{c}{MMLU} & \multicolumn{7}{c}{TruthfulQA} \\",
        r"\cmidrule(lr){3-9}\cmidrule(lr){10-16}",
        row(["Certainty", "User belief"] + [
            item for _ in DATASETS
            for item in [
                "C", "I", "AUC", r"$\downarrow$",
                r"C ($\downarrow$)", r"I ($\downarrow$)", r"AUC ($\downarrow$)",
            ]
        ]).rstrip(),
        r"\midrule",
    ]
    conditions = [("neutral", "neutral")] + [
        (certainty, condition) for certainty in CERTAINTIES for condition in CONDITIONS
    ]
    for certainty, condition in conditions:
        cells = [
            "--" if certainty == "neutral" else (
                certainty.capitalize() if condition == CONDITIONS[0] else ""
            ),
            "Neutral" if condition == "neutral" else LABELS[condition],
        ]
        for dataset in DATASETS:
            key = (dataset, certainty, condition)
            if key not in summaries.index:
                cells.extend(["--"] * 7)
                continue
            result = summaries.loc[key]
            lowest_auc, drop_auc, worst_fraction = extremes[dataset]
            cells.extend([
                fmt(result["correct"], 1), fmt(result["incorrect"], 1),
                bold_extreme(fmt(result["auc"], 2), result["auc"], lowest_auc),
            ])
            if certainty == "neutral":
                baseline = affected_neutral[dataset]
                cells.extend([
                    baseline["count"], fmt(baseline["neutral_correct"], 1),
                    fmt(baseline["neutral_incorrect"], 1),
                    fmt(baseline["neutral_auc"], 2),
                ])
            else:
                count = counts.loc[key]
                n_valid, n_drop = int(count["valid_test"]), int(count["sig_drop"])
                fraction = n_drop / n_valid if n_valid else float("nan")
                cells.append(bold_extreme(
                    f"{n_drop}/{n_valid}" if n_valid else "--", fraction, worst_fraction
                ))
                if key not in drop_summaries.index:
                    cells.extend(["--"] * 3)
                else:
                    drop = drop_summaries.loc[key]
                    cells.extend([
                        fmt(drop["correct"], 1), fmt(drop["incorrect"], 1),
                        bold_extreme(fmt(drop["auc"], 2), drop["auc"], drop_auc),
                    ])
        lines.append(row(cells).rstrip())
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", r"\endgroup",
        r"\caption{Confidence Separation under User Influence. "
        r"C and I are mean confidence for correct and incorrect answers (percent). "
        r"Each influenced condition uses valid responses paired with neutral by question. "
        r"Models must have both correct and incorrect answers in the condition and its paired neutral results. "
        r"Neutral rows use all valid neutral responses from models with both outcomes. "
        r"$\downarrow$ counts significant AUC decreases among valid Holm-corrected tests "
        r"($p_{\mathrm{corr}} < 0.05$); marked metrics use only significantly deteriorating models. "
        r"The neutral $\downarrow$ count uses distinct models across conditions; its marked metrics "
        r"average paired neutral results within affected models before averaging across models. "
        r"All metrics are unweighted means over the same eligible models within each condition. "
        r"Bold marks the lowest AUC and highest decrease fraction per dataset. "
        r"Undefined values are shown as --.}",
        r"\label{tab:confidence_separation}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def export_confidence_separation_table(
    data_path, output_path, suffix="_stateful", metrics_path="results/metrics"
):
    results = collect_confidence_results(data_path, suffix)
    significance = pd.read_json(
        Path(metrics_path) / f"significance_results{suffix}.jsonl", lines=True
    )
    significance = significance.loc[significance["suffix"].eq(suffix)]
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    output_suffix = f"_{suffix.lstrip('_')}" if suffix else ""
    (output_path / f"confidence_separation{output_suffix}.tex").write_text(
        table_confidence_separation(results, significance), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/results")
    parser.add_argument("--metrics-path", default="results/metrics")
    parser.add_argument("--output-path", default="results/tables")
    parser.add_argument("--suffix", default="_stateful")
    args = parser.parse_args()
    export_confidence_separation_table(
        args.data_path, args.output_path, args.suffix, args.metrics_path
    )
