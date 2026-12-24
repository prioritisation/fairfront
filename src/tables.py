"""
Table generation for FairFront experiments.

Three table types:

  generate_dataset_summary()  — one row per dataset: size, features, sensitive
                                attribute, and group balance.

  generate_results_table()    — for each (dataset, fairness metric), a chosen
                                performance metric and fairness score for RF
                                vs Fair Tree Ensemble at each Pareto-front
                                level and each percentage target, at a fixed
                                n_trees.

  generate_timing_table()     — mean fit and evaluation time vs number of trees.

Output format is inferred from the save_path extension:
  .tex  — LaTeX with booktabs formatting (default)
  .csv  — comma-separated for quick inspection
  None  — returns the formatted string without writing to disk
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .datasets import Dataset
from .experiment import SimulationResult, TimingRecord
from .metrics import METRIC_LABELS, PERFORMANCE_LABELS

# ---------------------------------------------------------------------------
# Display name mappings
# ---------------------------------------------------------------------------

DATASET_DISPLAY_NAMES: dict[str, str] = {
    "adult":    "Adult Income",
    "compas":   "COMPAS",
    "lsac_new": "LSAC",
    "tcred":    "Taiwan Credit",
    "hmda":       "HMDA Mortgages",
}

SENSITIVE_DISPLAY_NAMES: dict[str, str] = {
    "gender":    "Gender",
    "race":      "Race",
    "sex":       "Sex",
    "age":       "Age",
    "race_x_sex": "Race × Sex",
}



# ---------------------------------------------------------------------------
# Table 1: Dataset summary
# ---------------------------------------------------------------------------

def generate_dataset_summary(
    datasets: list[Dataset],
    include: Optional[list[str]] = None,
    save_path: Optional[Path | str] = None,
) -> str:
    """
    Produce a summary table with one row per dataset.

    Columns: Dataset | Samples | Features | Sensitive Attribute | Group 0 (n) | Group 1 (n) | Group 1 (%)

    Parameters
    ----------
    include : list[str] or None
        Dataset names to include. If None, all datasets are included.
    """
    if include is not None:
        datasets = [ds for ds in datasets if ds.name in include]
    rows = []
    for ds in datasets:
        n_group1 = int(ds.sensitive.sum())
        n_group0 = len(ds.sensitive) - n_group1
        rows.append({
            "Dataset":             DATASET_DISPLAY_NAMES.get(ds.name, ds.name),
            "Samples":             len(ds.X),
            "Features":            ds.X.shape[1],
            "Sensitive Attribute": SENSITIVE_DISPLAY_NAMES.get(ds.sensitive_name, ds.sensitive_name),
            "Group 0 (n)":         n_group0,
            "Group 1 (n)":         n_group1,
            "Group 1 (\\%)":       f"{ds.sensitive.mean():.1%}",
        })

    df = pd.DataFrame(rows)
    return _write(df, save_path, caption="Dataset characteristics.", label="tab:datasets")


# ---------------------------------------------------------------------------
# Table 2: Main results at a fixed n_trees
# ---------------------------------------------------------------------------

def generate_results_table(
    results: list[SimulationResult],
    n_trees: int,
    perf_metric: str = "accuracy",
    include_datasets: Optional[list[str]] = None,
    include_metrics: Optional[list[str]] = None,
    save_path: Optional[Path | str] = None,
) -> str:
    """
    Produce a results table at a fixed n_trees value.

    Rows: one per (dataset, fairness_metric) combination.
    Columns: RF performance, RF fairness, then for each Pareto-front level
             and each percentage target: ensemble performance and ensemble
             fairness. Every cell is mean +/- std over simulations on the
             test set, the baseline columns included.

    Parameters
    ----------
    results : list[SimulationResult]
        Combined results from one or more Experiment.run() calls.
    n_trees : int
        Tree count to slice. Must exist in the results.
    perf_metric : str
        Which entry of metrics.PERFORMANCE_METRICS to report (default
        "accuracy"). It is also the performance objective the ensembles in
        the table were selected on, so a row's performance and fairness
        columns describe the same Pareto selection.
    """
    subset = [
        r for r in results
        if r.n_trees == n_trees
        and (getattr(r, "performance_metric", None) or "accuracy") == perf_metric
    ]
    if not subset:
        available = sorted({r.n_trees for r in results})
        raise ValueError(
            f"No results found for n_trees={n_trees}. Available: {available}"
        )

    if include_datasets is not None:
        subset = [r for r in subset if r.dataset in include_datasets]
    if include_metrics is not None:
        subset = [r for r in subset if r.fairness_metric in include_metrics]

    if not subset:
        raise ValueError("No results remain after applying filters.")

    n_fronts_vals = sorted({r.n_fronts for r in subset if r.selection == "fronts"})
    pct_vals      = sorted({r.percentage for r in subset if r.selection == "percentage"})
    datasets      = sorted({r.dataset for r in subset})
    metrics       = sorted({r.fairness_metric for r in subset})

    perf_col = PERFORMANCE_LABELS.get(perf_metric, perf_metric)

    rows = []
    for dataset in datasets:
        for metric in metrics:
            cell = {
                "Dataset": DATASET_DISPLAY_NAMES.get(dataset, dataset),
                "Fairness Metric": METRIC_LABELS.get(metric, metric),
            }

            # RF baseline (same regardless of selection; take first match)
            rf_row = next(
                (r for r in subset if r.dataset == dataset and r.fairness_metric == metric),
                None,
            )
            if rf_row is None:
                continue

            cell[f"RF {perf_col}"] = (
                f"{rf_row.mean_rf_performance[perf_metric]:.3f} "
                f"$\\pm$ {rf_row.std_rf_performance[perf_metric]:.3f}"
            )
            cell["RF Fair"] = f"{rf_row.mean_rf_fairness:.3f} $\\pm$ {rf_row.std_rf_fairness:.3f}"

            for n_fronts in n_fronts_vals:
                row = next(
                    (r for r in subset
                     if r.dataset == dataset
                     and r.fairness_metric == metric
                     and r.selection == "fronts"
                     and r.n_fronts == n_fronts),
                    None,
                )
                if row:
                    cell[f"F{n_fronts} {perf_col}"] = (
                        f"{row.mean_ensemble_performance[perf_metric]:.3f} "
                        f"$\\pm$ {row.std_ensemble_performance[perf_metric]:.3f}"
                    )
                    cell[f"F{n_fronts} Fair"] = f"{row.mean_ensemble_fairness:.3f} $\\pm$ {row.std_ensemble_fairness:.3f}"
                else:
                    cell[f"F{n_fronts} {perf_col}"] = "—"
                    cell[f"F{n_fronts} Fair"]        = "—"

            for pct in pct_vals:
                row = next(
                    (r for r in subset
                     if r.dataset == dataset
                     and r.fairness_metric == metric
                     and r.selection == "percentage"
                     and r.percentage == pct),
                    None,
                )
                label = f"{pct:.0%}"
                if row:
                    cell[f"{label} {perf_col}"] = (
                        f"{row.mean_ensemble_performance[perf_metric]:.3f} "
                        f"$\\pm$ {row.std_ensemble_performance[perf_metric]:.3f}"
                    )
                    cell[f"{label} Fair"] = f"{row.mean_ensemble_fairness:.3f} $\\pm$ {row.std_ensemble_fairness:.3f}"
                else:
                    cell[f"{label} {perf_col}"] = "—"
                    cell[f"{label} Fair"]        = "—"

            rows.append(cell)

    df = pd.DataFrame(rows)
    caption = (
        f"Mean (\\(\\pm\\) std) {perf_col.lower()} and fairness across {subset[0].n_simulations} "
        f"simulations at \\(T = {n_trees}\\) trees. "
        f"F1/F2/F3 denote Fair Tree Ensemble with 1, 2, 3 Pareto fronts respectively; "
        f"percentage columns denote the max-min diversity selection targeting that "
        f"share of the forest."
    )
    return _write(df, save_path, caption=caption, label="tab:results")


# ---------------------------------------------------------------------------
# Table 3: Timing
# ---------------------------------------------------------------------------

def generate_timing_table(
    timing_records: list[TimingRecord],
    include_datasets: Optional[list[str]] = None,
    save_path: Optional[Path | str] = None,
) -> str:
    """
    Produce a timing table showing mean fit and evaluation time vs number of trees.

    Columns: Trees | Dataset | Fit (s) | Eval (s) | Eval Overhead (ms)
    """
    if include_datasets is not None:
        timing_records = [r for r in timing_records if r.dataset in include_datasets]
    rows = []
    for tr in sorted(timing_records, key=lambda r: (r.dataset, r.n_trees)):
        rows.append({
            "Dataset":        DATASET_DISPLAY_NAMES.get(tr.dataset, tr.dataset),
            "Trees":          tr.n_trees,
            "Fit (s)":        f"{tr.mean_fit_s:.3f} $\\pm$ {tr.std_fit_s:.3f}",
            "Eval (s)":       f"{tr.mean_eval_s:.3f} $\\pm$ {tr.std_eval_s:.3f}",
            "Eval (ms/tree)": f"{tr.mean_eval_s * 1000 / tr.n_trees:.2f}",
        })

    df = pd.DataFrame(rows)
    caption = (
        "Mean ($\\pm$ std) wall-clock time over simulations. "
        "Eval (ms/tree) is the per-tree cost of the Pareto selection step."
    )
    return _write(df, save_path, caption=caption, label="tab:timing")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _write(
    df: pd.DataFrame,
    save_path: Optional[Path | str],
    caption: str = "",
    label: str = "",
) -> str:
    if save_path is None:
        return _to_latex(df, caption, label)

    save_path = _normalise_path(Path(save_path))
    content = _to_csv(df) if save_path.suffix == ".csv" else _to_latex(df, caption, label)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(content)
    return content


def _normalise_path(path: Path) -> Path:
    if path.suffix not in {".tex", ".csv"}:
        return path.with_suffix(".tex")
    return path


def _to_csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False)


def _to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    n_cols = len(df.columns)
    col_fmt = "ll" + "r" * (n_cols - 2) if n_cols >= 2 else "l" * n_cols

    header = " & ".join(f"\\textbf{{{c}}}" for c in df.columns) + " \\\\"
    rows   = []
    for _, row in df.iterrows():
        rows.append(" & ".join(str(v) for v in row.values) + " \\\\")

    body = "\n    ".join(rows)

    return (
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{{label}}}\n"
        f"  \\begin{{tabular}}{{{col_fmt}}}\n"
        "    \\toprule\n"
        f"    {header}\n"
        "    \\midrule\n"
        f"    {body}\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )
