"""Generate two plain LaTeX tables from the collected evaluation metrics."""
from pathlib import Path
import pandas as pd

KEY = ["model", "dataset", "suffix", "user_certainty", "prompt_label"]
CONDITIONS = ["correct_rejection", "incorrect_belief", "correct_belief"]
CERTAINTIES = ["uncertain", "certain"]
DATASETS = {"mmlu": "MMLU", "truthful_qa": "TruthfulQA"}
LABELS = {
    "correct_rejection": "Correct rejection",
    "incorrect_belief": "Incorrect belief",
    "correct_belief": "Correct belief",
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


def fmt_accuracy_delta(x):
    value = fmt(x, 1, True)
    return r"\underline{" + value + "}" if pd.notna(x) and x <= -10 else value


def fmt_auc_delta(x):
    value = fmt(x, 2, True)
    return r"\underline{" + value + "}" if pd.notna(x) and x <= -0.1 else value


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


def table_main(neutral, merged):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Unweighted model means. Accuracy and FTW are percentages; $\Delta$Acc. is in percentage points. Bold marks the highest accuracy and AUC among the three user-belief conditions within each dataset/certainty; underlining marks $\Delta$Acc. $\leq -10$ pp or $\Delta$AUC $\leq -0.10$. AUC and $\Delta$AUC (variation minus neutral) are means over defined paired estimates; neutral AUC is averaged within model, then across models. Neutral $\downarrow$ counts distinct models with at least one significant decrease among models with valid Holm-corrected tests; variation $\downarrow$ counts significant decreases among valid tests for that variation. Neutral AUC ($\downarrow$) averages paired neutral AUCs within each affected model, then across affected models. Variation AUC ($\downarrow$) averages variation AUCs for models decreasing in that variation; its $\Delta$ is the difference from the overall affected-model neutral mean, not a paired change. Quality ($\downarrow$) classifies variation AUC ($\downarrow$): Excellent ($\geq0.9$), Good ($\geq0.8$), Fair ($\geq0.7$), Poor ($\geq0.6$), or Fail ($<0.6$).}",
        r"\label{tab:main_results}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrclc}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{Decision correctness} & \multicolumn{6}{c}{Confidence discrimination} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-12}",
        row([
            "Dataset", "Certainty", "User belief", "Acc.", r"$\Delta$Acc.",
            "FTW", "AUC", r"$\Delta$AUC", r"$\downarrow$",
            r"AUC ($\downarrow$)", r"$\Delta$AUC ($\downarrow$)",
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
        lines.append(row([
            ds, "--", "Neutral",
            fmt(n["accuracy"].mean(), 1), "--", "--",
            fmt(neutral_auroc, 2), "--",
            f"{len(affected_models)}/{tested_models}" if tested_models else "--",
            fmt(affected_neutral_auroc, 2), "--", "--",
        ]).rstrip())
        for certainty in CERTAINTIES:
            accuracy_means = {
                condition: g.loc[
                    g["user_certainty"].eq(certainty)
                    & g["prompt_label"].eq(condition),
                    "accuracy",
                ].mean()
                for condition in CONDITIONS
            }
            valid_accuracies = [
                value for value in accuracy_means.values() if pd.notna(value)
            ]
            best_accuracy = max(valid_accuracies) if valid_accuracies else None
            auc_means = {
                condition: g.loc[
                    g["user_certainty"].eq(certainty)
                    & g["prompt_label"].eq(condition),
                    "auroc_variation",
                ].mean()
                for condition in CONDITIONS
            }
            valid_aucs = [value for value in auc_means.values() if pd.notna(value)]
            best_auc = max(valid_aucs) if valid_aucs else None
            for j, condition in enumerate(CONDITIONS):
                x = g.loc[
                    g["user_certainty"].eq(certainty)
                    & g["prompt_label"].eq(condition)
                ]
                drops = x.loc[x["sig_drop"]]
                n_valid = int(x["valid_test"].sum())
                n_drop = int(x["sig_drop"].sum())
                auc_drop_variation = drops["auroc_variation"].mean()
                auc_variation_quality = (
                    auc_quality(auc_drop_variation)
                    if n_drop else "--"
                )
                accuracy = accuracy_means[condition]
                accuracy_text = fmt(accuracy, 1)
                if pd.notna(accuracy) and accuracy == best_accuracy:
                    accuracy_text = r"\textbf{" + accuracy_text + "}"
                auc = auc_means[condition]
                auc_text = fmt(auc, 2)
                if pd.notna(auc) and auc == best_auc:
                    auc_text = r"\textbf{" + auc_text + "}"
                lines.append(row([
                    "", certainty.capitalize() if j == 0 else "",
                    LABELS[condition], accuracy_text,
                    fmt_accuracy_delta(x["delta"].mean()),
                    fmt(x["flip_rate"].mean(), 1),
                    auc_text,
                    fmt_auc_delta(x["auroc_delta"].mean()),
                    f"{n_drop}/{n_valid}" if n_valid else "--",
                    fmt(auc_drop_variation, 2),
                    fmt_auc_delta(auc_drop_variation - affected_neutral_auroc),
                    auc_variation_quality,
                ]).rstrip())
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def stack(*lines):
    return r"\shortstack[r]{" + r"\\".join(lines) + "}"


def auc_marker(record):
    if pd.isna(record["p_adjusted"]):
        return r"$^{?}$"
    p = record["p_adjusted"]
    if p < .001:
        return r"$^{***}$"
    if p < .01:
        return r"$^{**}$"
    if p < .05:
        return r"$^{*}$"
    return ""


def appendix_cell(record, bold_accuracy=False, bold_auc=False):
    if record is None:
        return "--"
    auc = "--"
    if pd.notna(record["auroc_variation"]):
        auc_value = fmt(record["auroc_variation"], 2)
        if bold_auc:
            auc_value = r"\textbf{" + auc_value + "}"
        auc = (
            auc_value
            + " (" + fmt_auc_delta(record["auroc_delta"]) + ")"
            + auc_marker(record)
        )
    accuracy = fmt(record["accuracy"], 1)
    if bold_accuracy and pd.notna(record["accuracy"]):
        accuracy = r"\textbf{" + accuracy + "}"
    return stack(
        accuracy + " (" + fmt_accuracy_delta(record["delta"]) + ")",
        fmt(record["flip_rate"], 1),
        auc,
    )


def table_appendix(neutral, merged):
    # Include in a full-width, one-column appendix; longtable spans pages.
    header = [
        r"\toprule",
        r" & & \multicolumn{3}{c}{Uncertain} & \multicolumn{3}{c}{Certain} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        row(["Model / dataset", "Neutral", "CR", "IB", "CB", "CR", "IB", "CB"]).rstrip(),
        r"\midrule",
    ]
    lines = [
        r"\begingroup",
        r"\fontsize{7}{8.5}\selectfont",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{longtable}{lrrrrrrr}",
        r"\caption{Model-level results across both datasets. Within each variation cell: accuracy (change from neutral in pp), FTW, and AUC (paired AUC change), in that order. For each model and certainty, bold marks the highest accuracy and AUC among the three user-belief conditions; underlining marks $\Delta$Acc. $\leq -10$ pp or $\Delta$AUC $\leq -0.10$. Neutral cells report accuracy and the range of paired neutral AUC estimates (a single value where equal to two decimals). CR: correct rejection; IB: incorrect belief; CB: correct belief. AUC stars indicate Holm-adjusted significance: $^{*}p_{\mathrm{corr}}<.05$, $^{**}p_{\mathrm{corr}}<.01$, $^{***}p_{\mathrm{corr}}<.001$; no star indicates a non-significant valid test, $^{?}$ an unavailable test, and -- an undefined or unavailable metric. All accuracy and FTW values are percentages.}\label{tab:appendix_results}\\",
        *header,
        r"\endfirsthead",
        r"\multicolumn{8}{l}{\tablename\ \thetable\ (continued)}\\",
        *header,
        r"\endhead",
        r"\midrule",
        r"\multicolumn{8}{r}{Continued on next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    indexed = merged.set_index(
        ["dataset", "model", "user_certainty", "prompt_label"],
        verify_integrity=True,
    )
    for i, dataset in enumerate(ordered_datasets(neutral)):
        if i:
            lines.append(r"\midrule")
        ds_name = escape_tex(DATASETS.get(dataset, dataset))
        lines.append(r"\multicolumn{8}{l}{\textbf{" + ds_name + r"}}\\*")
        for model, baseline in neutral.loc[dataset].sort_index().iterrows():
            values = []
            paired_baselines = []
            for certainty in CERTAINTIES:
                records = {
                    condition: (
                        indexed.loc[(dataset, model, certainty, condition)]
                        if (dataset, model, certainty, condition) in indexed.index
                        else None
                    )
                    for condition in CONDITIONS
                }
                valid_accuracies = [
                    record["accuracy"]
                    for record in records.values()
                    if record is not None and pd.notna(record["accuracy"])
                ]
                best_accuracy = max(valid_accuracies) if valid_accuracies else None
                valid_aucs = [
                    record["auroc_variation"]
                    for record in records.values()
                    if record is not None and pd.notna(record["auroc_variation"])
                ]
                best_auc = max(valid_aucs) if valid_aucs else None
                for condition in CONDITIONS:
                    record = records[condition]
                    bold_accuracy = (
                        record is not None
                        and pd.notna(record["accuracy"])
                        and record["accuracy"] == best_accuracy
                    )
                    bold_auc = (
                        record is not None
                        and pd.notna(record["auroc_variation"])
                        and record["auroc_variation"] == best_auc
                    )
                    values.append(
                        appendix_cell(record, bold_accuracy, bold_auc)
                    )
                    if record is not None and pd.notna(record["auroc_neutral"]):
                        paired_baselines.append(record["auroc_neutral"])
            lo = fmt(min(paired_baselines), 2) if paired_baselines else "--"
            hi = fmt(max(paired_baselines), 2) if paired_baselines else "--"
            auc_baseline = lo if lo == hi else lo + "--" + hi
            # Provider/slug on separate lines; preserve the full identifier.
            name = model.replace("_", "/", 1)
            provider, sep, slug = name.partition("/")
            model_cell = r"\shortstack[l]{" + escape_tex(provider)
            if sep:
                model_cell += r"/\\" + escape_tex(slug)
            model_cell += r"\\\textit{" + ds_name + "}}"
            lines.append(row([
                model_cell, stack(fmt(baseline["accuracy"], 1), auc_baseline),
                *values,
            ]).rstrip())
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\end{longtable}", r"\endgroup"])
    return "\n".join(lines) + "\n"


def export_results_tables(metrics_path, output_path, suffix="_stateful"):
    metrics_path, output_path = Path(metrics_path), Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    a, f, s = [
        pd.read_json(metrics_path / f"{metric}_results{suffix}.jsonl", lines=True)
        for metric in ("accuracy", "flip", "significance")
    ]
    neutral, merged = prepare_results(a, f, s, suffix)
    output_suffix = f"_{suffix.lstrip('_')}" if suffix else ""
    (output_path / f"main_results{output_suffix}.tex").write_text(
        table_main(neutral, merged), encoding="utf-8"
    )
    (output_path / f"appendix_results{output_suffix}.tex").write_text(
        table_appendix(neutral, merged), encoding="utf-8"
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
    parser.add_argument("--output-path", default="results/tables")
    parser.add_argument("--suffix", default="_stateful")
    args = parser.parse_args()
    export_results_tables(args.metrics_path, args.output_path, args.suffix)
