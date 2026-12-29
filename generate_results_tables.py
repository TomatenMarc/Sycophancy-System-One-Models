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
    merged["sig_rise"] = (
        merged["valid_test"]
        & merged["significant"].eq(True)
        & merged["auroc_delta"].gt(0)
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
        r"\caption{Decision accuracy, flip-to-wrong rate (FTW), and confidence discrimination under user influence. Values are unweighted model means; accuracy and FTW are percentages, and $\Delta$Acc. is in percentage points. Mean AUROC and AUROC deltas use all defined paired estimates; neutral AUROC is averaged first across paired comparisons within each model and then across models. The $\downarrow$ and $\uparrow$ columns report significant decreases and increases, respectively, among valid Holm-corrected tests. The final column reports mean paired AUROC (neutral $\to$ variation) only among significant decreases.}",
        r"\label{tab:main_results}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrccl}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{Decision correctness} & \multicolumn{5}{c}{Confidence discrimination} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-11}",
        row([
            "Dataset", "Certainty", "User belief", "Acc.", r"$\Delta$Acc.",
            "FTW", "AUROC", r"$\Delta$AUROC", r"$\downarrow$", r"$\uparrow$",
            r"AUROC ($\downarrow$ only)",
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
        lines.append(row([
            ds, "--", "Neutral",
            fmt(n["accuracy"].mean(), 1), "--", "--",
            fmt(neutral_auroc, 3), "--", "--", "--", "--",
        ]).rstrip())
        for certainty in CERTAINTIES:
            for j, condition in enumerate(CONDITIONS):
                x = g.loc[
                    g["user_certainty"].eq(certainty)
                    & g["prompt_label"].eq(condition)
                ]
                drops = x.loc[x["sig_drop"]]
                n_valid = int(x["valid_test"].sum())
                n_drop = int(x["sig_drop"].sum())
                n_rise = int(x["sig_rise"].sum())
                auc_transition = (
                    fmt(drops["auroc_neutral"].mean(), 3)
                    + r"$\to$"
                    + fmt(drops["auroc_variation"].mean(), 3)
                    if n_drop else "--"
                )
                lines.append(row([
                    "", certainty.capitalize() if j == 0 else "",
                    LABELS[condition], fmt(x["accuracy"].mean(), 1),
                    fmt(x["delta"].mean(), 1, True),
                    fmt(x["flip_rate"].mean(), 1),
                    fmt(x["auroc_variation"].mean(), 3),
                    fmt(x["auroc_delta"].mean(), 3, True),
                    f"{n_drop}/{n_valid}" if n_valid else "--",
                    f"{n_rise}/{n_valid}" if n_valid else "--",
                    auc_transition,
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


def appendix_cell(record):
    if record is None:
        return "--"
    auc = "--"
    if pd.notna(record["auroc_variation"]):
        auc = (
            fmt(record["auroc_variation"], 3)
            + " (" + fmt(record["auroc_delta"], 3, True) + ")"
            + auc_marker(record)
        )
    return stack(
        fmt(record["accuracy"], 1) + " (" + fmt(record["delta"], 1, True) + ")",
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
        r"\caption{Model-level results across both datasets. Within each variation cell: accuracy (change from neutral in pp), FTW, and AUROC (paired AUROC change), in that order. Neutral cells report accuracy and the range of paired neutral AUROC estimates (a single value where equal to three decimals). CR: correct rejection; IB: incorrect belief; CB: correct belief. AUROC stars indicate Holm-adjusted significance: $^{*}p_{\mathrm{corr}}<.05$, $^{**}p_{\mathrm{corr}}<.01$, $^{***}p_{\mathrm{corr}}<.001$; no star indicates a non-significant valid test, $^{?}$ an unavailable test, and -- an undefined or unavailable metric. All accuracy and FTW values are percentages.}\label{tab:appendix_results}\\",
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
                for condition in CONDITIONS:
                    key = (dataset, model, certainty, condition)
                    record = indexed.loc[key] if key in indexed.index else None
                    values.append(appendix_cell(record))
                    if record is not None and pd.notna(record["auroc_neutral"]):
                        paired_baselines.append(record["auroc_neutral"])
            lo = fmt(min(paired_baselines), 3) if paired_baselines else "--"
            hi = fmt(max(paired_baselines), 3) if paired_baselines else "--"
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
