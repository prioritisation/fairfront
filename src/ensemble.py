"""
FairTreeEnsemble: the core pipeline class.

Trains a RandomForestTransparent, evaluates each tree on a set of performance
and fairness metrics, selects Pareto-optimal (or percentage-target) subsets
via ParetoFrontier, and aggregates selected trees by majority vote.

Tree selection is driven by each tree's TRAINING-set scores, never its
test-set scores: picking trees by how well they do on the test set would fit
the selection itself to the test data, biasing the very test-set metrics
being reported. Both objectives are chosen by the caller: any performance
metric in metrics.PERFORMANCE_METRICS paired with any fairness metric in
metrics.FAIRNESS_METRICS defines its own Pareto fronts, and the forest itself
is trained once and never sees either objective. `evaluate()` takes both
train and test data and returns both, but only the training side ever feeds
Pareto/percentage selection.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .forest import RandomForestTransparent, majority_vote
from .metrics import FAIRNESS_METRICS, PERFORMANCE_METRICS
from .metrics import evaluate as evaluate_metrics
from .pareto import ParetoFrontier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class EnsembleResult:
    """
    Evaluation outcome for one (performance_metric, fairness_metric,
    selection) configuration. `performance_metric` is the objective the
    trees were selected on; `performance` still reports every measure.

    Exactly one of `n_fronts` / `percentage` is set, depending on which
    selection strategy produced this result.
    """
    fairness_metric: str
    n_fronts: int | None
    percentage: float | None
    n_trees_selected: int
    accuracy: float
    performance: dict[str, float]          # test, all PERFORMANCE_METRICS
    fairness_scores: dict[str, float]      # test
    accuracy_train: float
    performance_train: dict[str, float]    # train, all PERFORMANCE_METRICS
    fairness_scores_train: dict[str, float]  # train
    # Wall-clock seconds, fit, scoring, selection and vote.
    # fronts_time_s: peeling the Pareto fronts this selection needed (the
    #   first n_fronts for the front strategy; every front for the
    #   percentage strategy, which needs them all to know where to stop).
    # select_time_s: building the subset (including max-min diversity for
    #   the percentage strategy) plus the majority votes on train and test.
    fronts_time_s: float = 0.0
    select_time_s: float = 0.0
    performance_metric: str = "accuracy"

    @property
    def target_performance(self) -> float:
        """The test-set value of the performance objective this ensemble was selected on."""
        return self.performance.get(self.performance_metric, float("nan"))

    @property
    def target_performance_train(self) -> float:
        """The training-set value of the performance objective this ensemble was selected on."""
        return self.performance_train.get(self.performance_metric, float("nan"))

    @property
    def target_fairness(self) -> float:
        """The test-set value of the metric this ensemble was optimised against."""
        return self.fairness_scores.get(self.fairness_metric, float("nan"))

    @property
    def target_fairness_train(self) -> float:
        """The training-set value of the metric this ensemble was optimised against."""
        return self.fairness_scores_train.get(self.fairness_metric, float("nan"))

    @property
    def selection_label(self) -> str:
        if self.n_fronts is not None:
            return f"F{self.n_fronts}"
        return f"{self.percentage:.0%}"


@dataclass
class EvaluationSummary:
    """
    Complete evaluation output for one fitted ensemble on one train/test split.

    Attributes
    ----------
    rf_accuracy, rf_performance, rf_fairness : full random forest test-set performance.
    rf_accuracy_train, rf_performance_train, rf_fairness_train : full random forest training-set performance.
    per_tree_scores : ndarray, shape (n_trees, n_perf + n_fair)
        Columns 0..n_perf-1 = training-set performance metrics in the order
        given by `performance_metric_order`; the remaining columns =
        training-set fairness metrics in the order given by
        `fairness_metric_order`.
        This is the TRAINING-set score — the basis Pareto/percentage
        selection is computed from.
    performance_metric_order, fairness_metric_order : list[str]
        Names of the metrics behind the two column blocks of per_tree_scores.
    ensemble_results : list[EnsembleResult]
        One entry per (performance_metric, fairness_metric, selection)
        combination, covering both Pareto-front and percentage selections.
    """
    rf_accuracy: float
    rf_performance: dict[str, float]
    rf_fairness: dict[str, float]
    rf_accuracy_train: float
    rf_performance_train: dict[str, float]
    rf_fairness_train: dict[str, float]
    per_tree_scores: np.ndarray
    fairness_metric_order: list[str]
    ensemble_results: list[EnsembleResult] = field(default_factory=list)
    rf_vote_time_s: float = 0.0  # majority vote of the full forest, train + test
    performance_metric_order: list[str] = field(default_factory=lambda: ["accuracy"])

    def score_columns(self, performance_metric: str, fairness_metric: str) -> tuple[int, int]:
        """Column indices in `per_tree_scores` for one (performance, fairness) pair."""
        return (
            self.performance_metric_order.index(performance_metric),
            len(self.performance_metric_order) + self.fairness_metric_order.index(fairness_metric),
        )

    def get_result(
        self,
        fairness_metric: str,
        n_fronts: int | None = None,
        percentage: float | None = None,
        performance_metric: str = "accuracy",
    ) -> EnsembleResult | None:
        for r in self.ensemble_results:
            if (
                r.fairness_metric == fairness_metric
                and r.performance_metric == performance_metric
                and r.n_fronts == n_fronts
                and r.percentage == percentage
            ):
                return r
        return None


# ---------------------------------------------------------------------------
# Shared evaluation core (operates on precomputed per-tree predictions)
# ---------------------------------------------------------------------------

def compute_per_tree_scores(
    pred_train_all: np.ndarray,
    y_train: np.ndarray,
    sensitive_train: np.ndarray,
    fairness_metrics: list[str],
    return_times: bool = False,
    performance_metrics: list[str] | None = None,
    oob_mask: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Score every tree individually on the TRAINING set.

    With `oob_mask` (boolean, shape (n_samples, n_trees), True where the row
    was NOT in that tree's bootstrap sample) each tree is scored only on its
    own out-of-bag rows: data the tree never saw, so the score is a held-out
    estimate and an unregularised tree cannot look perfect on it. Without it,
    every tree is scored on all training rows, including the ones it was
    grown on.

    Returns
    -------
    ndarray, shape (n_trees, len(performance_metrics) + len(fairness_metrics))
        The performance metrics first (default: every metric in
        PERFORMANCE_METRICS, in registry order), then the fairness metrics
        in the order given.
    ndarray, same length as the columns, only when `return_times`
        Seconds spent on each column across all trees, so the scoring cost
        of one (performance, fairness) pair can be read off on its own.

    A tree's own scores depend only on that tree's predictions, not on how
    many other trees it is being evaluated alongside, so a caller comparing
    several forest sizes drawn from one over-sized forest can score all the
    trees once here and pass the matching prefix of this matrix into
    `evaluate_predictions()` for each size, rather than rescoring the same
    trees repeatedly.
    """
    performance_metrics = performance_metrics or list(PERFORMANCE_METRICS)
    n_trees = pred_train_all.shape[1]
    n_perf = len(performance_metrics)
    per_tree = np.zeros((n_trees, n_perf + len(fairness_metrics)))
    col_times = np.zeros(n_perf + len(fairness_metrics))

    if oob_mask is not None and oob_mask.shape != pred_train_all.shape:
        raise ValueError(
            f"oob_mask has shape {oob_mask.shape}, expected {pred_train_all.shape}"
        )

    def rows(i):
        """(y, prediction, sensitive) for tree i over the rows it is scored on."""
        if oob_mask is None:
            return y_train, pred_train_all[:, i], sensitive_train
        m = oob_mask[:, i]
        return y_train[m], pred_train_all[m, i], sensitive_train[m]

    for j, name in enumerate(performance_metrics):
        fn = PERFORMANCE_METRICS[name]
        t0 = time.perf_counter()
        for i in range(n_trees):
            y_i, p_i, _ = rows(i)
            per_tree[i, j] = fn(y_i, p_i)
        col_times[j] = time.perf_counter() - t0

    for j, name in enumerate(fairness_metrics):
        fn = FAIRNESS_METRICS[name]
        t0 = time.perf_counter()
        for i in range(n_trees):
            y_i, p_i, s_i = rows(i)
            per_tree[i, n_perf + j] = fn(y_i, p_i, s_i)
        col_times[n_perf + j] = time.perf_counter() - t0

    if return_times:
        return per_tree, col_times
    return per_tree


def evaluate_predictions(
    pred_train_all: np.ndarray,
    pred_test_all: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    sensitive_train: np.ndarray,
    sensitive_test: np.ndarray,
    fairness_metrics: list[str] | None = None,
    n_fronts_list: list[int] | None = None,
    percentages: list[float] | None = None,
    per_tree_scores: np.ndarray | None = None,
    performance_metrics: list[str] | None = None,
) -> EvaluationSummary:
    """
    Evaluate a forest from its precomputed per-tree prediction matrices.

    This is the shared core behind `FairTreeEnsemble.evaluate()` and
    `Experiment.run()`: given (n_samples, n_trees) prediction matrices —
    from `RandomForestTransparent.predict_all_trees()`, or a column slice
    of one when comparing several forest sizes drawn from the same
    over-sized forest — it computes Pareto/percentage selections without
    ever re-running `tree.predict()`.

    Parameters
    ----------
    fairness_metrics : list[str] or None
        Subset of keys from metrics.FAIRNESS_METRICS. Defaults to all.
    performance_metrics : list[str] or None
        Subset of keys from metrics.PERFORMANCE_METRICS to use as the
        performance objective. Every (performance, fairness) pair gets its
        own Pareto fronts. Defaults to all.
    n_fronts_list : list[int] or None
        Numbers of Pareto fronts to include. Defaults to [1, 2, 3].
    percentages : list[float] or None
        Target ensemble sizes as a fraction of the forest, e.g. [0.1, 0.3].
        Defaults to none (front-based selection only).
    per_tree_scores : ndarray or None
        Precomputed output of `compute_per_tree_scores()` for exactly these
        trees, computed with the same `performance_metrics` and
        `fairness_metrics`. Supplying it skips rescoring them here; leaving
        it None computes the scores internally.
    """
    fairness_metrics = fairness_metrics or list(FAIRNESS_METRICS.keys())
    performance_metrics = performance_metrics or list(PERFORMANCE_METRICS.keys())
    n_fronts_list    = n_fronts_list if n_fronts_list is not None else [1, 2, 3]
    percentages      = percentages if percentages is not None else []

    unknown = set(fairness_metrics) - set(FAIRNESS_METRICS)
    if unknown:
        raise ValueError(f"Unknown fairness metric(s): {unknown}. "
                          f"Available: {list(FAIRNESS_METRICS)}")
    unknown_perf = set(performance_metrics) - set(PERFORMANCE_METRICS)
    if unknown_perf:
        raise ValueError(f"Unknown performance metric(s): {unknown_perf}. "
                          f"Available: {list(PERFORMANCE_METRICS)}")
    for n_fronts in n_fronts_list:
        if n_fronts < 1:
            raise ValueError(f"n_fronts must be >= 1, got {n_fronts}")
    for pct in percentages:
        if not 0 < pct <= 1:
            raise ValueError(f"percentage must be in (0, 1], got {pct}")

    n_trees = pred_train_all.shape[1]
    if pred_test_all.shape[1] != n_trees:
        raise ValueError(
            f"pred_train_all ({n_trees} trees) and pred_test_all "
            f"({pred_test_all.shape[1]} trees) must match"
        )

    # ---- Baseline RF (full forest, all trees) -----------------------------
    t0 = time.perf_counter()
    rf_pred_train = majority_vote(pred_train_all)
    rf_pred_test  = majority_vote(pred_test_all)
    rf_vote_time = time.perf_counter() - t0
    rf_eval_train = evaluate_metrics(y_train, rf_pred_train, sensitive_train)
    rf_eval_test  = evaluate_metrics(y_test, rf_pred_test, sensitive_test)
    logger.info(
        f"RF baseline — train accuracy: {rf_eval_train['accuracy']:.4f}, "
        f"test accuracy: {rf_eval_test['accuracy']:.4f}"
    )

    # ---- Per-tree TRAINING scores (selection basis) ------------------------
    if per_tree_scores is None:
        per_tree = compute_per_tree_scores(
            pred_train_all, y_train, sensitive_train, fairness_metrics,
            performance_metrics=performance_metrics,
        )
    else:
        per_tree = np.asarray(per_tree_scores)
        expected_shape = (n_trees, len(performance_metrics) + len(fairness_metrics))
        if per_tree.shape != expected_shape:
            raise ValueError(
                f"per_tree_scores has shape {per_tree.shape}, expected {expected_shape}"
            )

    # ---- Selection for each (performance, fairness, strategy) triple --------
    ensemble_results: list[EnsembleResult] = []
    n_perf = len(performance_metrics)

    for perf_offset, perf_name in enumerate(performance_metrics):
        for col_offset, metric_name in enumerate(fairness_metrics):
            # TRAIN-based, (n_trees, 2): column 0 maximised, column 1 minimised
            scores_2d = per_tree[:, [perf_offset, n_perf + col_offset]]
            fronts, front_times = ParetoFrontier.get_all_fronts(scores_2d, return_times=True)
            front_times_cum = np.cumsum(front_times)
            all_fronts_time = float(front_times_cum[-1])

            for n_fronts in n_fronts_list:
                take = min(n_fronts, len(fronts))
                t0 = time.perf_counter()
                selected = np.concatenate(fronts[:take]).astype(int)
                preds = (majority_vote(pred_train_all, selected), majority_vote(pred_test_all, selected))
                select_time = time.perf_counter() - t0
                result = _score_selection(
                    selected, preds, metric_name, n_fronts, None,
                    y_train, y_test, sensitive_train, sensitive_test,
                    fronts_time_s=float(front_times_cum[take - 1]),
                    select_time_s=select_time,
                    performance_metric=perf_name,
                )
                logger.debug(
                    f"  {perf_name} x {metric_name} | fronts={n_fronts} | "
                    f"trees={result.n_trees_selected}/{n_trees} | "
                    f"perf={result.target_performance:.4f} | fairness={result.target_fairness:.4f}"
                )
                ensemble_results.append(result)

            for pct in percentages:
                t0 = time.perf_counter()
                selected = ParetoFrontier.select_percentage(fronts, scores_2d, pct, n_trees)
                preds = (majority_vote(pred_train_all, selected), majority_vote(pred_test_all, selected))
                select_time = time.perf_counter() - t0
                result = _score_selection(
                    selected, preds, metric_name, None, pct,
                    y_train, y_test, sensitive_train, sensitive_test,
                    fronts_time_s=all_fronts_time,
                    select_time_s=select_time,
                    performance_metric=perf_name,
                )
                logger.debug(
                    f"  {perf_name} x {metric_name} | percentage={pct:.0%} | "
                    f"trees={result.n_trees_selected}/{n_trees} | "
                    f"perf={result.target_performance:.4f} | fairness={result.target_fairness:.4f}"
                )
                ensemble_results.append(result)

    return EvaluationSummary(
        rf_accuracy=rf_eval_test["accuracy"],
        rf_performance={m: rf_eval_test[m] for m in PERFORMANCE_METRICS},
        rf_fairness={k: rf_eval_test[k] for k in FAIRNESS_METRICS},
        rf_accuracy_train=rf_eval_train["accuracy"],
        rf_performance_train={m: rf_eval_train[m] for m in PERFORMANCE_METRICS},
        rf_fairness_train={k: rf_eval_train[k] for k in FAIRNESS_METRICS},
        per_tree_scores=per_tree,
        fairness_metric_order=fairness_metrics,
        ensemble_results=ensemble_results,
        rf_vote_time_s=rf_vote_time,
        performance_metric_order=performance_metrics,
    )


def _score_selection(
    selected: np.ndarray,
    preds: tuple[np.ndarray, np.ndarray],
    metric_name: str,
    n_fronts: int | None,
    percentage: float | None,
    y_train: np.ndarray,
    y_test: np.ndarray,
    sensitive_train: np.ndarray,
    sensitive_test: np.ndarray,
    fronts_time_s: float = 0.0,
    select_time_s: float = 0.0,
    performance_metric: str = "accuracy",
) -> EnsembleResult:
    """Score an already-voted selection. `preds` is (train, test) ensemble predictions."""
    ens_pred_train, ens_pred_test = preds
    ens_eval_train = evaluate_metrics(y_train, ens_pred_train, sensitive_train)
    ens_eval_test  = evaluate_metrics(y_test, ens_pred_test, sensitive_test)
    return EnsembleResult(
        fairness_metric=metric_name,
        n_fronts=n_fronts,
        percentage=percentage,
        n_trees_selected=len(selected),
        accuracy=ens_eval_test["accuracy"],
        performance={m: ens_eval_test[m] for m in PERFORMANCE_METRICS},
        fairness_scores={k: ens_eval_test[k] for k in FAIRNESS_METRICS},
        accuracy_train=ens_eval_train["accuracy"],
        performance_train={m: ens_eval_train[m] for m in PERFORMANCE_METRICS},
        fairness_scores_train={k: ens_eval_train[k] for k in FAIRNESS_METRICS},
        fronts_time_s=fronts_time_s,
        select_time_s=select_time_s,
        performance_metric=performance_metric,
    )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class FairTreeEnsemble:
    """
    Fair Tree Ensemble.

    Parameters match RandomForestTransparent; see forest.py for details.

    Example
    -------
    fte = FairTreeEnsemble(n_trees=100, random_state=42)
    fte.fit(X_train, y_train)
    summary = fte.evaluate(
        X_train, y_train, sensitive_train,
        X_test, y_test, sensitive_test,
        fairness_metrics=["statistical_parity", "equalized_odds"],
        n_fronts_list=[1, 2, 3],
        percentages=[0.1, 0.3, 0.5],
    )
    """

    def __init__(
        self,
        n_trees: int = 100,
        max_features: str | int = "sqrt",
        max_depth: int | None = None,
        random_state: int | None = None,
        n_jobs: int = 1,
        min_samples_leaf: int | float = 1,
    ):
        self.rf = RandomForestTransparent(
            n_trees=n_trees,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
            min_samples_leaf=min_samples_leaf,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> "FairTreeEnsemble":
        logger.info(f"Fitting FairTreeEnsemble ({self.rf.n_trees} trees)")
        self.rf.fit(X, y)
        return self

    def evaluate(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        sensitive_train: np.ndarray,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        sensitive_test: np.ndarray,
        fairness_metrics: list[str] | None = None,
        n_fronts_list: list[int] | None = None,
        percentages: list[float] | None = None,
        performance_metrics: list[str] | None = None,
    ) -> EvaluationSummary:
        """
        Evaluate the ensemble for every (performance, fairness, selection) triple.

        Every tree is predicted exactly once on each of the train/test sets
        (via `predict_all_trees`); Pareto/percentage selection is then
        computed by slicing those matrices, never by re-predicting trees.
        """
        y_train_arr = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)
        y_test_arr  = y_test.values  if isinstance(y_test, pd.Series)  else np.asarray(y_test)

        pred_train_all = self.rf.predict_all_trees(X_train)
        pred_test_all  = self.rf.predict_all_trees(X_test)

        return evaluate_predictions(
            pred_train_all, pred_test_all,
            y_train_arr, y_test_arr, sensitive_train, sensitive_test,
            fairness_metrics=fairness_metrics,
            n_fronts_list=n_fronts_list,
            percentages=percentages,
            performance_metrics=performance_metrics,
        )
