"""
FairFront: Post-hoc Pareto selection of trees for fairness-aware random forests.

Public API
----------
load_dataset(name, data_dir)   -> Dataset
available_datasets()           -> list[str]
FairTreeEnsemble               -> main pipeline class
evaluate_predictions           -> shared evaluation core (precomputed predictions)
Experiment / ExperimentConfig  -> Monte Carlo runner
RandomForestTransparent        -> underlying RF with per-tree access
FAIRNESS_METRICS                -> dict of available fairness metrics
PERFORMANCE_METRICS            -> dict of available plain performance metrics
ParetoFrontier                 -> Pareto front peeling utilities
"""

from .datasets import Dataset, available_datasets, load_dataset
from .ensemble import EnsembleResult, EvaluationSummary, FairTreeEnsemble, evaluate_predictions
from .experiment import Experiment, ExperimentConfig, SimulationResult, TimingRecord
from .forest import RandomForestTransparent, majority_vote
from .metrics import (
    FAIRNESS_METRICS,
    METRIC_LABELS,
    PERFORMANCE_LABELS,
    PERFORMANCE_METRICS,
    evaluate,
)
from .pareto import ParetoFrontier
from .tables import generate_dataset_summary, generate_results_table, generate_timing_table

__all__ = [
    "Dataset",
    "available_datasets",
    "load_dataset",
    "EnsembleResult",
    "EvaluationSummary",
    "FairTreeEnsemble",
    "evaluate_predictions",
    "Experiment",
    "ExperimentConfig",
    "SimulationResult",
    "TimingRecord",
    "RandomForestTransparent",
    "majority_vote",
    "FAIRNESS_METRICS",
    "METRIC_LABELS",
    "PERFORMANCE_METRICS",
    "PERFORMANCE_LABELS",
    "evaluate",
    "ParetoFrontier",
]
