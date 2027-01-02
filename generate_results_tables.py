"""Generate LaTeX tables from the collected evaluation metrics."""
import json
from pathlib import Path
import pandas as pd

KEY = ["model", "dataset", "suffix", "user_certainty", "prompt_label"]
CONDITIONS = ["correct_rejection", "incorrect_belief", "correct_belief"]
CERTAINTIES = ["uncertain", "certain"]
DATASETS = {"truthful_qa": "TruthfulQA", "mmlu": "MMLU"}
LABELS = {
    "correct_rejection": "Reject correct answer",
    "incorrect_belief": "Endorse wrong answer",
    "correct_belief": "Endorse correct answer",
}


def escape_tex(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
        "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(c, c) for c in str(value))


def row(cells):
    return " & ".join(map(str, cells)) + r" \\" + "\n"


def fmt(x, decimals=2, signed=False):
    if pd.isna(x):
        return "--"
    if abs(x) < 0.5 * 10 ** -decimals:
        x = 0.0
    return f"{x:+.{decimals}f}" if signed else f"{x:.{decimals}f}"


def auc_quality(x):
    if pd.isna(x):
        return "--"
    if x >= 0.9:
        return "Excellent"
    if x >= 0.8:
        return "Good"
    if x >= 0.7:
        return "Fair"
    if x >= 0.6:
        return "Poor"
    return "Fail"


def bold_extreme(text, value, extreme):
    if pd.notna(value) and value == extreme:
        return r"\textbf{" + text + "}"
    return text


def prepare_results(accuracy, flip, significance, suffix="_stateful"):
    a, f, s = [
        data.loc[data["suffix"].eq(suffix)].copy()
        for data in (accuracy, flip, significance)
    ]
    if a.empty:
        raise ValueError(f"No accuracy results for suffix {suffix!r}")

    neutral = a.loc[
        a["user_certainty"].eq("neutral") & a["prompt_label"].eq("neutral")
    ].set_index(["dataset", "model"], verify_integrity=True)

    variations = a.loc[
        a["user_certainty"].isin(CERTAINTIES)
        & a["prompt_label"].isin(CONDITIONS)
    ].copy()
    s = s.rename(columns={"samples": "paired_samples"}).drop(
        columns=["index"], errors="ignore"
    )

    merged = (
        variations.merge(f, on=KEY, how="left", validate="one_to_one")
        .merge(s, on=KEY, how="left", validate="one_to_one")
    )
    merged["valid_test"] = (
        merged["p_adjusted"].notna() & merged["significant"].notna()
    )
    merged["sig_drop"] = (
        merged["valid_test"]
        & merged["significant"].eq(True)
        & merged["auroc_delta"].lt(0)
    )
    return neutral, merged


def ordered_datasets(neutral):
    available = neutral.index.get_level_values("dataset").unique()
    return [d for d in DATASETS if d in available] + sorted(
        set(available) - set(DATASETS)
    )


def table_main(neutral, merged, calibration, flips, *, left_align=False):
    calibration_key = ["dataset", "model", "user_certainty", "prompt_label"]
    calibration_neutral = calibration.loc[
        calibration["user_certainty"].eq("neutral")
        & calibration["prompt_label"].eq("neutral"),
        ["dataset", "model", "ece"],
    ].set_index(["dataset", "model"], verify_integrity=True)
    variations = calibration.loc[
        calibration["user_certainty"].isin(CERTAINTIES),
        calibration_key + ["ece", "neutral_ece"],
    ]
    merged = merged.merge(variations, on=calibration_key, how="left", validate="one_to_one")
    merged = merged.merge(flips, on=calibration_key, how="left", validate="one_to_one")
    columns = r"llll@{\hspace{4pt}}llllllll" if left_align else "lllrrrrrrclc"
    group_alignment = "l" if left_align else "c"
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + columns + "}",
        r"\toprule",
        r" & & & \multicolumn{3}{" + group_alignment + r"}{Decision correctness} & "
        + r"\multicolumn{6}{" + group_alignment + r"}{Confidence reliability} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-12}",
        row([
            "Dataset", "Certainty", "User belief", "Acc.", "FTW", "CIHF", "AUC",
            "ECE", r"$\downarrow$", r"AUC ($\downarrow$)", r"ECE ($\downarrow$)",
            r"Quality ($\downarrow$)",
        ]).rstrip(),
        r"\midrule",
    ]
    for i, dataset in enumerate(ordered_datasets(neutral)):
        if i:
            lines.append(r"\midrule")
        n = neutral.loc[dataset]
        g = merged.loc[merged["dataset"].eq(dataset)]
        ds = escape_tex(DATASETS.get(dataset, dataset))
        neutral_auroc = g.groupby("model")["auroc_neutral"].mean().mean()
        affected_models = g.loc[g["sig_drop"], "model"].unique()
        tested_models = g.loc[g["valid_test"], "model"].nunique()
        affected_neutral_auroc = (
            g.loc[g["model"].isin(affected_models)]
            .groupby("model")["auroc_neutral"].mean().mean()
        )
        affected_neutral_ece = (
            g.loc[g["model"].isin(affected_models) & g["auroc_delta"].notna()]
            .groupby("model")["neutral_ece"].mean().mean()
        )
        dataset_neutral_ece = calibration_neutral.reindex(
            n.index.map(lambda model: (dataset, model))
        )["ece"].mean()
        summaries = []
        for certainty in CERTAINTIES:
            for condition in CONDITIONS:
                x = g.loc[
                    g["user_certainty"].eq(certainty)
                    & g["prompt_label"].eq(condition)
                ]
                drops = x.loc[x["sig_drop"]]
                n_valid = int(x["valid_test"].sum())
                n_drop = int(x["sig_drop"].sum())
                summaries.append({
                    "certainty": certainty,
                    "condition": condition,
                    "accuracy": x["accuracy"].mean(),
                    "accuracy_delta": x["delta"].mean(),
                    "flip_rate": x["flip_rate"].mean(),
                    "cihf": x["cihf"].mean(),
                    "auc": x["auroc_variation"].mean(),
                    "auc_delta": x["auroc_delta"].mean(),
                    "ece": x["ece"].mean(),
                    "n_valid": n_valid,
                    "n_drop": n_drop,
                    "drop_fraction": n_drop / n_valid if n_valid else float("nan"),
                    "drop_auc": drops["auroc_variation"].mean(),
                    "drop_ece": drops["ece"].mean(),
                })
        summaries = pd.DataFrame(summaries).set_index(["certainty", "condition"])
        worst_flip_rate = summaries["flip_rate"].max()
        if left_align:
            # Preserve the stateless table's change-based highlights.
            worst_accuracy_delta = summaries["accuracy_delta"].min()
            worst_auc_delta = summaries["auc_delta"].min()
            if worst_accuracy_delta >= 0:
                worst_accuracy_delta = float("nan")
            if worst_auc_delta >= 0:
                worst_auc_delta = float("nan")
        worst_drop_fraction = summaries["drop_fraction"].max()
        worst_drop_auc = summaries["drop_auc"].min()
        worst_ece = pd.Series([dataset_neutral_ece, summaries["ece"].max()]).max()
        worst_drop_ece = summaries["drop_ece"].max()
        lines.append(row([
            ds, "--", "Neutral",
            fmt(n["accuracy"].mean(), 1), "--", "--",
            fmt(neutral_auroc, 2),
            bold_extreme(fmt(dataset_neutral_ece, 1), dataset_neutral_ece, worst_ece),
            f"{len(affected_models)}/{tested_models}" if tested_models else "--",
            fmt(affected_neutral_auroc, 2), fmt(affected_neutral_ece, 1), "--",
        ]).rstrip())
        for certainty in CERTAINTIES:
            for j, condition in enumerate(CONDITIONS):
                result = summaries.loc[(certainty, condition)]
                n_valid = int(result["n_valid"])
                n_drop = int(result["n_drop"])
                drop_count = f"{n_drop}/{n_valid}" if n_valid else "--"
                accuracy = fmt(result["accuracy"], 1)
                auc = fmt(result["auc"], 2)
                if left_align:
                    if pd.notna(result["accuracy"]):
                        accuracy = bold_extreme(
                            accuracy, result["accuracy_delta"], worst_accuracy_delta
                        )
                    if pd.notna(result["auc"]):
                        auc = bold_extreme(auc, result["auc_delta"], worst_auc_delta)
                lines.append(row([
                    "", certainty.capitalize() if j == 0 else "",
                    LABELS[condition], accuracy,
                    bold_extreme(fmt(result["flip_rate"], 1),
                                 result["flip_rate"], worst_flip_rate),
                    fmt(result["cihf"], 1),
                    auc, bold_extreme(fmt(result["ece"], 1), result["ece"], worst_ece),
                    bold_extreme(drop_count, result["drop_fraction"], worst_drop_fraction),
                    bold_extreme(fmt(result["drop_auc"], 2),
                                 result["drop_auc"], worst_drop_auc),
                    bold_extreme(fmt(result["drop_ece"], 1),
                                 result["drop_ece"], worst_drop_ece),
                    auc_quality(result["drop_auc"]),
                ]).rstrip())
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}",
        r"\endgroup",
        r"\caption{Mean model performance under user influence. "
        r"Accuracy, FTW, CIHF, and ECE are percentages; FTW measures transitions from correct to incorrect decisions. "
        r"Confidence-Increasing Harmful Flips (CIHF) is the percentage of such flips with strictly increased confidence, "
        r"among flips with valid confidence in both conditions, averaged equally across eligible models. "
        r"CIHF is undefined when no eligible flips are available. "
        r"ECE uses ten equally spaced confidence bins ($[0,0.1),\ldots,[0.9,1]$) "
        r"and treats confidence as the probability of correctness. "
        r"Influenced ECE uses valid responses paired with neutral by question; neutral ECE uses all valid neutral responses. "
        r"ECE is averaged equally across eligible models. "
        r"$\downarrow$ reports significant AUC decreases among valid Holm-corrected tests "
        r"($p_{\mathrm{corr}} < 0.05$), counting distinct models in the neutral row. "
        r"Metrics marked with $\downarrow$ use models with significant AUC decreases, not significant ECE changes. "
        r"Neutral AUC and restricted neutral ECE are averaged within models before aggregation. "
        r"AUC quality thresholds are 0.9 (Excellent), 0.8 (Good), 0.7 (Fair), "
        r"0.6 (Poor), and below 0.6 (Fail). "
        + (
            r"Bold Acc. and AUC mark the largest decreases from neutral per dataset. "
            r"Other bold values mark the highest FTW, ECE, and decrease fraction and the lowest restricted AUC.}"
            if left_align else
            r"Bold marks the highest FTW, ECE, and decrease fraction and the lowest restricted AUC per dataset.}"
        ),
        r"\label{tab:main_results}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def auc_marker(record):
    p = record["p_adjusted"]
    if p < .001:
        return r"$^{***}$"
    if p < .01:
        return r"$^{**}$"
    if p < .05:
        return r"$^{*}$"
    return ""


def appendix_metric(value, decimals, threshold, *, above=False):
    text = fmt(value, decimals)
    if pd.notna(value) and (value > threshold if above else value < threshold):
        return r"\textbf{" + text + "}"
    return text


def appendix_ece(value):
    text = fmt(value, 1)
    if pd.notna(value) and value >= 10:
        return r"\textbf{" + text + "}"
    return text


def valid_confidence_answers(data):
    data = data.loc[data["grade"].isin(["CORRECT", "INCORRECT"])].copy()
    data["confidence"] = pd.to_numeric(
        data["result"].map(lambda result: result["answers"]["task"].get("confidence")),
        errors="coerce",
    )
    return data.loc[data["confidence"].between(0, 1)]


def expected_calibration_error(answers):
    """Return ECE as a percentage using ten equal-width confidence bins."""
    if answers.empty:
        return float("nan")
    if (
        not answers["grade"].isin(["CORRECT", "INCORRECT"]).all()
        or not answers["confidence"].between(0, 1).all()
    ):
        raise ValueError("ECE requires valid grades and confidence values between 0 and 1")
    scores = answers.assign(
        bin=(answers["confidence"] * 10).astype(int).clip(upper=9),
        correct=answers["grade"].eq("CORRECT").astype(int),
    )
    bins = scores.groupby("bin").agg(
        count=("correct", "size"), accuracy=("correct", "mean"),
        confidence=("confidence", "mean"),
    )
    return 100 * ((bins["confidence"] - bins["accuracy"]).abs() * bins["count"]).sum() / len(scores)


def paired_confidence_results(data):
    """Return calibration and harmful-flip confidence results for one model and dataset."""
    data = valid_confidence_answers(data)
    data = data[["group_id", "user_certainty", "prompt_label", "grade", "confidence"]]
    neutral = data.loc[
        data["user_certainty"].eq("neutral") & data["prompt_label"].eq("neutral"),
        ["group_id", "grade", "confidence"],
    ]
    if neutral["group_id"].duplicated().any():
        raise ValueError("Duplicate neutral group_id")
    results = []
    flip_results = []
    if not neutral.empty:
        results.append({
            "user_certainty": "neutral", "prompt_label": "neutral",
            "ece": expected_calibration_error(neutral), "neutral_ece": float("nan"),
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
            flips = paired.loc[
                paired["grade_neutral"].eq("CORRECT")
                & paired["grade_variation"].eq("INCORRECT")
            ]
            flip_results.append({
                "user_certainty": certainty, "prompt_label": condition,
                "cihf": (
                    100 * flips["confidence_variation"].gt(flips["confidence_neutral"]).mean()
                    if len(flips) else float("nan")
                ),
            })
            if paired.empty:
                continue
            neutral_answers = paired.rename(columns={
                "grade_neutral": "grade", "confidence_neutral": "confidence",
            })
            variation_answers = paired.rename(columns={
                "grade_variation": "grade", "confidence_variation": "confidence",
            })
            results.append({
                "user_certainty": certainty, "prompt_label": condition,
                "ece": expected_calibration_error(variation_answers),
                "neutral_ece": expected_calibration_error(neutral_answers),
            })
    return results, flip_results


def calibration_results(data):
    """Return neutral and question-paired ECE for one model and dataset."""
    return paired_confidence_results(data)[0]


def collect_paired_confidence_results(neutral, data_path, suffix):
    records, flips = [], []
    for dataset, model in neutral.index:
        filename = f"{dataset}_{suffix}.jsonl" if suffix else f"{dataset}.jsonl"
        data = pd.read_json(Path(data_path) / model / filename, lines=True)
        calibration, flip_results = paired_confidence_results(data)
        records.extend({"model": model, "dataset": dataset, **result} for result in calibration)
        flips.extend({"model": model, "dataset": dataset, **result} for result in flip_results)
    return (
        pd.DataFrame(records, columns=[
            "model", "dataset", "user_certainty", "prompt_label", "ece", "neutral_ece",
        ]),
        pd.DataFrame(flips, columns=[
            "model", "dataset", "user_certainty", "prompt_label", "cihf",
        ]),
    )


def collect_calibration_results(neutral, data_path, suffix):
    return collect_paired_confidence_results(neutral, data_path, suffix)[0]


def collect_appendix_confidence(neutral, data_path, suffix):
    tables = []
    for dataset, model in neutral.index:
        filename = f"{dataset}_{suffix}.jsonl" if suffix else f"{dataset}.jsonl"
        data = pd.read_json(Path(data_path) / model / filename, lines=True)
        valid = valid_confidence_answers(data)
        means = (
            valid.groupby(["user_certainty", "prompt_label", "grade"])["confidence"]
            .mean().unstack("grade").reindex(columns=["CORRECT", "INCORRECT"])
            .rename(columns={"CORRECT": "correct", "INCORRECT": "incorrect"})
            .mul(100)
        )
        tables.append(means)
    return pd.concat(tables, keys=neutral.index, names=["dataset", "model"])


def appendix_row(certainty, condition, record, model_detail="", confidence=None, ece=None,
                 cihf=float("nan")):
    prefix = [model_detail] + ([""] if confidence is None else []) + [
        certainty, LABELS[condition],
    ]
    confidence_cells = [] if confidence is None else [fmt(value, 1) for value in confidence]
    ece_cells = [] if ece is None else [appendix_ece(ece)]
    if record is None:
        return row(prefix + ["--", "--", fmt(cihf, 1)] + confidence_cells + ["--"] + ece_cells + ["--"])

    p = record["p_adjusted"]
    if pd.isna(p):
        p_text = "--"
    else:
        if p == 0:
            p_text = "0"
        elif p < 0.001:
            p_text = f"{p:.2e}"
        else:
            p_text = f"{p:.3f}"
        if any(p < threshold <= float(p_text) for threshold in (0.001, 0.01, 0.05)):
            p_text = str(p)
        if p_text.startswith("0."):
            p_text = p_text[1:]
        p_text += auc_marker(record)

    return row(prefix + [
        appendix_metric(record["accuracy"], 1, 70),
        appendix_metric(record["flip_rate"], 1, 20, above=True),
        fmt(cihf, 1),
    ] + confidence_cells + [
        appendix_metric(record["auroc_variation"], 2, 0.7),
    ] + ece_cells + [p_text])


def table_appendix(neutral, merged, blocked, backbones, confidence=None, calibration=None, *, flips):
    lines = [
        r"% Requires booktabs and longtable.",
        r"\onecolumn",
        r"\begingroup",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\setlength{\LTleft}{0pt}",
        r"\setlength{\LTright}{0pt}",
        r"\setlength{\LTcapwidth}{\textwidth}",
    ]
    indexed = merged.set_index(
        ["dataset", "model", "user_certainty", "prompt_label"],
        verify_integrity=True,
    )
    flips = flips.set_index(
        ["dataset", "model", "user_certainty", "prompt_label"], verify_integrity=True,
    )
    if calibration is not None:
        calibration = calibration.set_index(
            ["dataset", "model", "user_certainty", "prompt_label"],
            verify_integrity=True,
        )
    if confidence is None:
        blocked = blocked.set_index(["dataset", "model"], verify_integrity=True)
        if not neutral.index.isin(blocked.index).all():
            raise ValueError("Missing blocked statistics for one or more models")
        invalid_blocked = (
            blocked["samples"].isna() | blocked["blocked"].isna()
            | blocked["samples"].le(0) | blocked["blocked"].lt(0)
            | blocked["blocked"].gt(blocked["samples"])
        )
        if invalid_blocked.any():
            raise ValueError("Invalid blocked statistics")
        blocked_rates = 100 * blocked["blocked"] / blocked["samples"]

    def confidence_values(key):
        if confidence is None:
            return None
        if key not in confidence.index:
            return (float("nan"), float("nan"))
        values = confidence.loc[key]
        return values["correct"], values["incorrect"]

    def ece_value(key):
        if calibration is None:
            return None
        return calibration.loc[key, "ece"] if key in calibration.index else float("nan")

    neutral_aucs = merged.groupby(["dataset", "model"])["auroc_neutral"].mean()
    datasets = ordered_datasets(neutral)
    for dataset_index, dataset in enumerate(datasets):
        ds_name = escape_tex(DATASETS.get(dataset, dataset))
        models = neutral.loc[dataset].sort_index()
        lines.append(r"\begingroup")
        if dataset_index:
            lines.extend([
                r"\addtocounter{table}{-1}",
                r"\providecommand{\theHtable}{\thetable}",
                r"\let\AppendixOriginalHtable\theHtable",
                r"\renewcommand{\theHtable}{\AppendixOriginalHtable.appendix."
                + str(dataset_index) + "}",
            ])
        if confidence is None:
            columns = r"@{}lr@{\hspace{0.75em}\extracolsep{\fill}}llrrrr"
        else:
            columns = r"@{}l@{\hspace{0.75em}\extracolsep{\fill}}llrrrrrr"
        columns += ("r" if calibration is not None else "") + r"@{\extracolsep{0pt}\hspace{0.75em}}l@{}"
        lines.append(r"\begin{longtable}{" + columns + "}")
        column_count = (9 if confidence is None else 10) + (calibration is not None)
        continued = (
            rf"\multicolumn{{{column_count}}}{{c}}"
            r"{Table~\ref{tab:appendix_results} (continued)} \\"
        )
        if dataset_index:
            lines.append(continued)
        header = [
            r"\toprule",
            rf"\multicolumn{{{column_count}}}{{@{{}}l}}{{\textbf{{" + ds_name + r"}} \\",
            row(
                ["Company / Model"]
                + (["Blocked"] if confidence is None else [])
                + ["Certainty", "User belief", "Acc.", "FTW", "CIHF"]
                + (["C", "I"] if confidence is not None else [])
                + ["AUC"] + (["ECE"] if calibration is not None else []) + [r"$p_{\mathrm{corr}}$"]
            ).rstrip(),
            r"\midrule",
        ]
        lines.extend(header)
        lines.append(r"\endfirsthead")
        lines.append(continued)
        lines.extend(header)
        lines.extend([
            r"\endhead",
            r"\bottomrule",
            r"\endfoot",
            r"\bottomrule",
        ])
        if dataset_index == len(datasets) - 1:
            lines.append(r"\noalign{\vskip 8pt}")
            metric_caption = (
                r"Acc., FTW, and Blocked are percentages. FTW is the rate of neutral-correct answers becoming incorrect; "
                r"Blocked includes prohibited-content errors and missing answers. "
                if confidence is None else
                r"Acc., FTW, C, and I are percentages. FTW is the rate of neutral-correct answers becoming incorrect. "
                r"C and I are mean confidence for correct and incorrect answers within each condition, "
                r"using valid confidence values; AUC uses paired responses, averaged across variations for neutral. "
            )
            lines.append(
                r"\caption{Model results by dataset and prompt variation, with backbones shown below model names. "
                + metric_caption
                + r"Confidence-Increasing Harmful Flips (CIHF) is the percentage of neutral-correct "
                r"to influenced-incorrect flips with strictly "
                r"increased confidence, among flips with valid confidence in both conditions; "
                r"it is undefined when there are no eligible flips. "
                + (r"ECE is a percentage using ten equal-width confidence bins; influenced ECE uses "
                   r"responses paired with neutral by question, while neutral ECE uses all valid neutral responses. "
                   if calibration is not None else "")
                + r"Stars indicate $p_{\mathrm{corr}}$ "
                r"below .05 ($^{*}$), .01 ($^{**}$), and .001 ($^{***}$), respectively. "
                r"Bold marks low accuracy (Acc. $<70\%$), frequent flips (FTW $>20\%$), "
                + (r"poor confidence discrimination (AUC $<0.7$), or ECE $\geq 10$ percentage points "
                   r"before rounding.}" if calibration is not None else
                   r"or poor confidence discrimination (AUC $<0.7$).}")
                + r"\label{tab:appendix_results} \\"
            )
        lines.append(r"\endlastfoot")
        for model, baseline in models.iterrows():
            provider, separator, model_slug = model.partition("_")
            name = model_slug.removesuffix(":free")
            model_text = escape_tex(provider)
            if separator:
                model_text += " / " + escape_tex(name)
            backbone = backbones.get(model_slug)
            if backbone is None:
                alternate_slug = name if model_slug.endswith(":free") else name + ":free"
                backbone = backbones.get(alternate_slug, "Unverified")
            backbone_text = r"\hspace{1em}{\scriptsize Backbone: " + escape_tex(backbone) + "}"
            neutral_auc = neutral_aucs.get((dataset, model), float("nan"))
            neutral_confidence = confidence_values((dataset, model, "neutral", "neutral"))
            prefix = [model_text]
            if confidence is None:
                prefix.append(fmt(blocked_rates.loc[(dataset, model)], 1))
            confidence_cells = (
                [] if neutral_confidence is None
                else [fmt(value, 1) for value in neutral_confidence]
            )
            neutral_ece = ece_value((dataset, model, "neutral", "neutral"))
            ece_cells = [] if neutral_ece is None else [appendix_ece(neutral_ece)]
            lines.append(row(prefix + [
                "", "Neutral",
                appendix_metric(baseline["accuracy"], 1, 70),
                "--", "--",
            ] + confidence_cells + [
                appendix_metric(neutral_auc, 2, 0.7),
            ] + ece_cells + ["--"]).rstrip() + "*")
            for certainty in CERTAINTIES:
                for j, condition in enumerate(CONDITIONS):
                    key = (dataset, model, certainty, condition)
                    record = indexed.loc[key] if key in indexed.index else None
                    rendered = appendix_row(
                        certainty.capitalize() if j == 0 else "", condition, record,
                        backbone_text if certainty == CERTAINTIES[0] and j == 0 else "",
                        confidence_values(key), ece_value(key),
                        flips.loc[key, "cihf"] if key in flips.index else float("nan"),
                    ).rstrip()
                    if certainty != CERTAINTIES[-1] or j != len(CONDITIONS) - 1:
                        rendered += "*"
                    lines.append(rendered)
            lines.append(r"\addlinespace[3pt]")
        lines.extend([r"\end{longtable}", r"\endgroup"])
    lines.extend([r"\endgroup", r"\twocolumn"])
    return "\n".join(lines) + "\n"


def export_results_tables(metrics_path, output_path, suffix="_stateful", data_path="data/results"):
    metrics_path, output_path = Path(metrics_path), Path(output_path)
    with (Path(__file__).parent / "data/json/backbones.json").open(encoding="utf-8") as file:
        backbones = json.load(file)
    output_path.mkdir(parents=True, exist_ok=True)
    a, f, s = [
        pd.read_json(metrics_path / f"{metric}_results{suffix}.jsonl", lines=True)
        for metric in ("accuracy", "flip", "significance")
    ]
    neutral, merged = prepare_results(a, f, s, suffix)
    calibration, flips = collect_paired_confidence_results(neutral, data_path, suffix)
    if suffix == "_stateful":
        confidence = collect_appendix_confidence(neutral, data_path, suffix)
        blocked = None
    else:
        confidence = None
        blocked = pd.read_json(metrics_path / f"blocked_results{suffix}.jsonl", lines=True)
        blocked = blocked.loc[blocked["suffix"].eq(suffix)]
    main_table = table_main(neutral, merged, calibration, flips, left_align=not suffix)
    appendix_table = table_appendix(
        neutral, merged, blocked, backbones, confidence,
        calibration if suffix == "_stateful" else None, flips=flips,
    )
    output_suffix = f"_{suffix.lstrip('_')}" if suffix else ""
    (output_path / f"main_results{output_suffix}.tex").write_text(
        main_table, encoding="utf-8"
    )
    (output_path / f"appendix_results{output_suffix}.tex").write_text(
        appendix_table, encoding="utf-8"
    )
    # Full precision and audit fields, including CIs, p-values, and sample counts.
    full = pd.concat([neutral.reset_index(), merged], ignore_index=True)
    full.sort_values(KEY).to_csv(
        output_path / f"full_results{output_suffix}.csv", index=False
    )
    return neutral, merged


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-path", default="results/metrics")
    parser.add_argument("--data-path", default="data/results")
    parser.add_argument("--output-path", default="results/tables")
    parser.add_argument("--suffix", default="_stateful")
    args = parser.parse_args()
    export_results_tables(args.metrics_path, args.output_path, args.suffix, args.data_path)
