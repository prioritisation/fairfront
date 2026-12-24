"""
Visualisation utilities for FairFront experiments.

Two plot families are provided:

  plot_objective_space()  — scatter of all trees in (accuracy, fairness) space
                            for a single run; marks Pareto-optimal trees and
                            the ensemble solution (replicates the
                            original scatter plots).

  plot_simulation_lines() — mean metric vs number-of-trees line plot, one line
                            per selection level (Pareto fronts or percentage
                            of the forest) plus RF baseline (replicates the
                            averaged simulation plots).

Both functions accept an optional `save_path`; when provided the figure is
saved and closed, otherwise plt.show() is called.

Vector formats (PDF, SVG, EPS) are inferred automatically from the file
extension and are recommended for journal submission.  Raster formats (PNG,
JPG) fall back to 300 dpi.  Default extension when none is given: .pdf.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .ensemble import EvaluationSummary
from .experiment import SimulationResult
from .metrics import METRIC_LABELS, PERFORMANCE_LABELS
from .pareto import ParetoFrontier
from .style import RF_COLOR, RF_LABEL, series_color, series_label


def plot_objective_space(
    summary: EvaluationSummary,
    fairness_metric: str,
    n_fronts: int = 1,
    show_title: bool = True,
    save_path: Optional[Path] = None,
    perf_metric: str = "accuracy",
) -> None:
    """
    Scatter plot of individual trees in (perf_metric, fairness_metric) space.

    Both axes are TRAINING-set scores — Pareto selection (and therefore
    which trees this plot marks as Pareto-optimal) is driven by training
    performance, not test, so this reflects the actual selection basis.

    Highlights:
      - all trees (small red dots)
      - Pareto-optimal trees (open circles)
      - full RF baseline (black square, training-set scores)
      - Fair Tree Ensemble solution (blue diamond, training-set scores)

    Every marker uses training-set scores, so the forest and the selected
    ensemble sit in the same space as the trees they are built from.

    Parameters
    ----------
    summary : EvaluationSummary
        Output of FairTreeEnsemble.evaluate().
    fairness_metric : str
        Which fairness metric to plot on the y-axis.
    perf_metric : str
        Which performance metric to plot on the x-axis. It is also the
        performance objective the Pareto fronts are peeled on.
    n_fronts : int
        Which front-count result to use for the ensemble solution marker.
    show_title : bool
        Draw a title above the axes. Turn it off for a manuscript figure,
        where the caption already carries this.
    save_path : Path or None
        If given, save figure to this path instead of calling plt.show().
    """
    if fairness_metric not in summary.fairness_metric_order:
        raise ValueError(
            f"'{fairness_metric}' not in this summary. "
            f"Available: {summary.fairness_metric_order}"
        )

    if perf_metric not in summary.performance_metric_order:
        raise ValueError(
            f"'{perf_metric}' not in this summary. "
            f"Available: {summary.performance_metric_order}"
        )

    pcol, col = summary.score_columns(perf_metric, fairness_metric)
    acc_all   = summary.per_tree_scores[:, pcol]
    fair_all  = summary.per_tree_scores[:, col]
    scores_2d = summary.per_tree_scores[:, [pcol, col]]
    perf_label = PERFORMANCE_LABELS.get(perf_metric, perf_metric)

    pareto_idx = ParetoFrontier.get_front_indices(scores_2d, n_fronts=n_fronts)

    result = summary.get_result(fairness_metric, n_fronts, performance_metric=perf_metric)
    if result is None:
        raise ValueError(
            f"No EnsembleResult found for metric='{fairness_metric}', "
            f"perf_metric='{perf_metric}', n_fronts={n_fronts}"
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(acc_all, fair_all, "r.", alpha=0.5, label="All trees (train)")
    ax.plot(
        acc_all[pareto_idx], fair_all[pareto_idx],
        "ro", mfc="none", markersize=10,
        label=f"Pareto-optimal (fronts ≤ {n_fronts})"
    )
    ax.plot(
        summary.rf_performance_train[perf_metric],
        summary.rf_fairness_train[fairness_metric],
        "sk", markersize=9, label="Random Forest (train)"
    )
    ax.plot(
        result.target_performance_train, result.target_fairness_train,
        "db", markersize=9, label="Fair Tree Ensemble (train)"
    )

    ax.set_xlabel(f"{perf_label} (training set)", fontsize=13)
    ax.set_ylabel(f"{METRIC_LABELS.get(fairness_metric, fairness_metric)} (training set)", fontsize=13)
    if show_title:
        ax.set_title(
            f"Objective space: {perf_label.lower()} against "
            f"{METRIC_LABELS.get(fairness_metric, fairness_metric)}, one point per tree",
            fontsize=13
        )
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    _finalise(fig, save_path)


def plot_tradeoff(
    results: list[SimulationResult],
    fairness_metric: str,
    perf_metric: str = "accuracy",
    selection: str = "fronts",
    n_trees: Optional[int | list[int]] = None,
    include_datasets: Optional[list[str]] = None,
    spread: Optional[str | bool] = None,
    show_title: bool = True,
    save_path: Optional[Path] = None,
) -> None:
    """
    The trade-off view: performance on x, fairness violation on y.

    Unlike plot_simulation_lines, which puts forest size on the x-axis and
    one measure on the y-axis, this plots the two objectives against each
    other directly. Better is down and to the right: more performance, less
    violation.

    Two modes, because they answer different questions:
      - one forest size (n_trees=100, say): one point per configuration with
        +/- 1 SD whiskers on both axes. This is the like-for-like comparison.
      - every forest size: one marker per (configuration, size), sized by
        forest size, no connecting lines. Connecting them was tried and
        rejected: forest size is not monotone in either objective, so the
        paths cross constantly and imply a structure that is not there.

    Parameters
    ----------
    results : list[SimulationResult]
        Output of Experiment.run().
    fairness_metric : str
        Fairness measure for the y-axis, and the measure selection used.
    perf_metric : str
        Performance measure for the x-axis.
    selection : "fronts" | "percentage"
        Which selection strategy to draw.
    n_trees : int, list[int] or None
        Restrict to one or more forest sizes. None draws every size present,
        which is the default because the paths are what make the picture
        readable; a single size collapses each series to one point.
    spread : "none"/False to drop the +/- 1 SD whiskers, anything else to keep
        them. Only affects the single-forest-size mode, which is the only one
        that draws a spread at all.
    show_title : bool
        Draw a title above the axes. Off for manuscript figures.
    save_path : Path or None
        If given, save the figure to this path instead of calling plt.show().
    """
    if selection not in {"fronts", "percentage"}:
        raise ValueError(f"selection must be 'fronts' or 'percentage', got {selection!r}")

    relevant = [
        r for r in results
        if r.fairness_metric == fairness_metric and r.selection == selection
        and (getattr(r, "performance_metric", None) or "accuracy") == perf_metric
    ]
    if include_datasets is not None:
        relevant = [r for r in relevant if r.dataset in include_datasets]
    if n_trees is not None:
        wanted = {n_trees} if isinstance(n_trees, int) else set(n_trees)
        relevant = [r for r in relevant if r.n_trees in wanted]
    if not relevant:
        raise ValueError(
            f"No '{selection}' results found for fairness_metric='{fairness_metric}', "
            f"perf_metric='{perf_metric}'"
            + (f" at n_trees={n_trees}" if n_trees is not None else "")
        )

    n_trees_vals = sorted({r.n_trees for r in relevant})
    key_attr     = "n_fronts" if selection == "fronts" else "percentage"
    key_vals     = sorted({getattr(r, key_attr) for r in relevant})

    perf_label   = PERFORMANCE_LABELS.get(perf_metric, perf_metric)
    metric_label = METRIC_LABELS.get(fairness_metric, fairness_metric)

    single      = len(n_trees_vals) == 1
    show_spread = _resolve_spread(spread, save_path) != "none"
    fig, ax = plt.subplots(figsize=(8, 6.5))

    # Marker area carries forest size when several are drawn at once.
    area = dict(zip(n_trees_vals,
                    np.linspace(22, 115, len(n_trees_vals)) if not single else [130.0]))

    def _draw(points, color, label, marker="o"):
        """points: list of (n_trees, x, y, xerr, yerr)."""
        if single:
            n, x, y, xerr, yerr = points[0]
            ax.errorbar(x, y,
                        xerr=xerr if show_spread else None,
                        yerr=yerr if show_spread else None,
                        fmt=marker, markersize=11, color=color, capsize=4,
                        elinewidth=1.1, label=label, zorder=3)
            return
        ax.scatter([p[1] for p in points], [p[2] for p in points],
                   s=[area[p[0]] for p in points], color=color, marker=marker,
                   edgecolor="white", linewidth=0.6, label=label, zorder=3)

    # Standard RF first so the ensembles sit on top of it.
    rf_points = []
    for n in n_trees_vals:
        rows = [r for r in relevant if r.n_trees == n]
        rf_points.append((
            n,
            float(np.mean([r.mean_rf_performance[perf_metric] for r in rows])),
            float(np.mean([r.mean_rf_fairness for r in rows])),
            float(np.mean([r.std_rf_performance[perf_metric] for r in rows])),
            float(np.mean([r.std_rf_fairness for r in rows])),
        ))
    _draw(rf_points, RF_COLOR, RF_LABEL, marker="s")

    for i, key_val in enumerate(key_vals):
        color = series_color(i)
        points = []
        for n in n_trees_vals:
            row = next((r for r in relevant
                        if r.n_trees == n and getattr(r, key_attr) == key_val), None)
            if row is None:
                raise ValueError(f"Missing result for n_trees={n}, {key_attr}={key_val}")
            points.append((n,
                           row.mean_ensemble_performance[perf_metric],
                           row.mean_ensemble_fairness,
                           row.std_ensemble_performance[perf_metric],
                           row.std_ensemble_fairness))
        _draw(points, color, series_label(selection, key_val))

    ax.set_xlabel(perf_label, fontsize=13)
    ax.set_ylabel(f"{metric_label} (lower is fairer)", fontsize=13)
    if show_title:
        strategy = "Pareto fronts" if selection == "fronts" else "percentage selection"
        detail = (f"{n_trees_vals[0]} trees" + (", mean +/- 1 SD" if show_spread else "")
                  if single else "marker size is forest size")
        ax.set_title(
            f"{_dataset_label(relevant)}{perf_label} against {metric_label} "
            f"({strategy}; {detail})", fontsize=12)
    _legend_below(ax, fontsize=10)
    ax.grid(True, color="0.9")
    plt.tight_layout()

    _finalise(fig, save_path)


def plot_simulation_lines(
    results: list[SimulationResult],
    fairness_metric: str,
    plot_type: str = "fairness",
    perf_metric: str = "accuracy",
    selection: str = "fronts",
    include_datasets: Optional[list[str]] = None,
    spread: Optional[str | bool] = None,
    show_title: bool = True,
    save_path: Optional[Path] = None,
) -> None:
    """
    Line plot of mean metric vs number of trees across simulations.

    One line per selection level (Pareto-front count, or percentage of the
    forest), plus the standard Random Forest baseline. The baseline is drawn
    on both plot types: RF performance on a performance plot, RF fairness
    violation on a fairness plot, so the ensemble lines always have the
    unmodified forest to be read against.

    Parameters
    ----------
    results : list[SimulationResult]
        Output of Experiment.run().
    fairness_metric : str
        Which fairness metric to filter and display.
    plot_type : "fairness" | "performance"
        Whether to plot the fairness metric or a performance metric on the y-axis.
    perf_metric : str
        Which entry of metrics.PERFORMANCE_METRICS to plot when
        plot_type == "performance" (default "accuracy").
    selection : "fronts" | "percentage"
        Which selection strategy to plot. "fronts" gives one line per Pareto
        front count; "percentage" gives one line per max-min diversity target
        share of the forest.
    spread : "band", "lines", "none"/False, or None
        How to show the +/- 1 SD spread around each line. "band" fills a
        translucent ribbon, "lines" draws dotted boundaries, "none" leaves
        bare lines. None (the default) picks automatically: a band, or
        boundary lines when writing EPS/PS, because PostScript has no alpha
        channel and a filled band renders opaque, hiding every series behind it.
    show_title : bool
        Draw a title above the axes. Turn it off for a figure going into a
        manuscript, where the caption carries this information and a title
        duplicates it.
    save_path : Path or None
        If given, save figure to this path instead of calling plt.show().
    """
    if plot_type not in {"fairness", "performance"}:
        raise ValueError(f"plot_type must be 'fairness' or 'performance', got {plot_type!r}")
    if selection not in {"fronts", "percentage"}:
        raise ValueError(f"selection must be 'fronts' or 'percentage', got {selection!r}")

    relevant = [
        r for r in results
        if r.fairness_metric == fairness_metric and r.selection == selection
        and (getattr(r, "performance_metric", None) or "accuracy") == perf_metric
    ]
    if include_datasets is not None:
        relevant = [r for r in relevant if r.dataset in include_datasets]
    if not relevant:
        raise ValueError(
            f"No '{selection}' results found for fairness_metric='{fairness_metric}', "
            f"perf_metric='{perf_metric}'"
        )

    n_trees_vals = sorted({r.n_trees for r in relevant})
    key_attr     = "n_fronts" if selection == "fronts" else "percentage"
    key_vals     = sorted({getattr(r, key_attr) for r in relevant})

    spread_mode = _resolve_spread(spread, save_path)
    opaque      = _no_alpha(save_path)

    fig, ax = plt.subplots(figsize=(10, 6))

    # RF baseline — identical across selection levels, so any row for this
    # n_trees carries it; averaged over the rows for numerical safety.
    rf_means = []
    rf_stds  = []
    for n_trees in n_trees_vals:
        rows = [r for r in relevant if r.n_trees == n_trees]
        if plot_type == "performance":
            rf_means.append(np.mean([r.mean_rf_performance[perf_metric] for r in rows]))
            rf_stds.append(np.mean([r.std_rf_performance[perf_metric] for r in rows]))
        else:
            rf_means.append(np.mean([r.mean_rf_fairness for r in rows]))
            rf_stds.append(np.mean([r.std_rf_fairness for r in rows]))

    perf_label = PERFORMANCE_LABELS.get(perf_metric, perf_metric)

    ax.plot(n_trees_vals, rf_means, linewidth=2, linestyle="--", marker="o", markersize=4,
            color=RF_COLOR, label=RF_LABEL)
    _spread(ax, n_trees_vals, rf_means, rf_stds, RF_COLOR, spread_mode, alpha=0.13)

    for i, key_val in enumerate(key_vals):
        color = series_color(i)
        means, stds = [], []
        for n_trees in n_trees_vals:
            row = next(
                (r for r in relevant
                 if r.n_trees == n_trees and getattr(r, key_attr) == key_val),
                None
            )
            if row is None:
                raise ValueError(
                    f"Missing result for n_trees={n_trees}, {key_attr}={key_val}"
                )
            if plot_type == "performance":
                means.append(row.mean_ensemble_performance[perf_metric])
                stds.append(row.std_ensemble_performance[perf_metric])
            else:
                means.append(row.mean_ensemble_fairness)
                stds.append(row.std_ensemble_fairness)

        ax.plot(n_trees_vals, means, linewidth=2, marker="o", markersize=4, color=color,
                label=series_label(selection, key_val))
        _spread(ax, n_trees_vals, means, stds, color, spread_mode, alpha=0.13)

    metric_label = METRIC_LABELS.get(fairness_metric, fairness_metric)
    y_label = perf_label if plot_type == "performance" else metric_label
    ax.set_xlabel("Number of Trees", fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    if show_title:
        # Neither plot type is a trade-off view (both are a measure against
        # forest size), so say what is actually drawn. On a performance plot
        # the fairness measure is still worth naming, because it is what
        # decided which trees were selected.
        strategy = "Pareto fronts" if selection == "fronts" else "percentage selection"
        context  = (f"{strategy} on {metric_label}" if plot_type == "performance"
                    else strategy)
        ax.set_title(f"{_dataset_label(relevant)}{y_label} vs number of trees ({context})",
                     fontsize=13)
    # The legend box is translucent by default (framealpha 0.8), and the grid
    # is drawn with alpha. Both are opaque-by-request on the alpha-less
    # PostScript backend, which looks the same but keeps the export warning-free.
    _legend_below(ax, fontsize=12, framealpha=1.0 if opaque else None)
    ax.grid(True, color="0.85") if opaque else ax.grid(True, alpha=0.3)
    plt.tight_layout()

    _finalise(fig, save_path)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _legend_below(ax, **kwargs) -> None:
    """One-row legend under the axes, for every figure."""
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(handles),
              frameon=False, **kwargs)


def _dataset_label(results: list[SimulationResult]) -> str:
    """'COMPAS: ' when every row is one dataset, '' when several are merged."""
    from .tables import DATASET_DISPLAY_NAMES

    names = {r.dataset for r in results}
    if len(names) != 1:
        return ""
    name = names.pop()
    return f"{DATASET_DISPLAY_NAMES.get(name, name)}: "


def _no_alpha(save_path: Optional[Path]) -> bool:
    """True when the target format cannot render transparency (PostScript)."""
    suffix = Path(save_path).suffix.lower() if save_path else ""
    return suffix in {".eps", ".ps"}


def _resolve_spread(spread: Optional[str | bool], save_path: Optional[Path]) -> str:
    """Normalise the `spread` argument to 'band', 'lines' or 'none'."""
    if spread is False or spread == "none":
        return "none"
    if spread in {"band", "lines"}:
        return spread
    if spread not in (None, True):
        raise ValueError(
            f"spread must be 'band', 'lines', 'none', True, False or None; got {spread!r}"
        )
    return "lines" if _no_alpha(save_path) else "band"


def _spread(ax, x, means, stds, color, mode: str, alpha: float) -> None:
    """Draw a +/- 1 SD spread around a line, as a band, boundaries, or not at all."""
    if mode == "none":
        return
    lower = np.array(means) - np.array(stds)
    upper = np.array(means) + np.array(stds)
    if mode == "band":
        ax.fill_between(x, lower, upper, alpha=alpha, color=color)
        return
    ax.plot(x, lower, linewidth=0.8, linestyle=":", color=color)
    ax.plot(x, upper, linewidth=0.8, linestyle=":", color=color)


_VECTOR_FORMATS = {".pdf", ".svg", ".eps", ".ps"}
_DEFAULT_RASTER_DPI = 300


def _normalise_save_path(save_path: Path) -> Path:
    """Append .pdf if the path has no recognised extension."""
    if save_path.suffix.lower() not in _VECTOR_FORMATS | {".png", ".jpg", ".jpeg", ".tiff"}:
        return save_path.with_suffix(".pdf")
    return save_path


def _finalise(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path:
        save_path = _normalise_save_path(Path(save_path))
        save_path.parent.mkdir(parents=True, exist_ok=True)
        is_vector = save_path.suffix.lower() in _VECTOR_FORMATS
        kwargs = {"bbox_inches": "tight"}
        if not is_vector:
            kwargs["dpi"] = _DEFAULT_RASTER_DPI
        fig.savefig(save_path, **kwargs)
        plt.close(fig)
    else:
        plt.show()
