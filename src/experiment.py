"""
Monte Carlo experiment runner.

ExperimentConfig   — declares all hyperparameters for a run
Experiment         — executes the run and saves structured results to JSON
SimulationResult   — aggregated statistics for one (n_trees, selection, metric) cell
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .datasets import load_dataset
from .ensemble import FairTreeEnsemble, compute_per_tree_scores, evaluate_predictions
from .metrics import FAIRNESS_METRICS, PERFORMANCE_METRICS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    dataset: str
    n_trees_list: list[int]      = field(default_factory=lambda: list(range(20, 201, 20)))
    n_fronts_list: list[int]     = field(default_factory=lambda: [1, 2, 3])
    percentages: list[float]     = field(default_factory=lambda: [0.10, 0.30, 0.50])
    fairness_metrics: list[str]  = field(default_factory=lambda: list(FAIRNESS_METRICS.keys()))
    # Performance objectives; every (performance, fairness) pair gets its own
    # Pareto fronts, so this multiplies the number of selections.
    performance_metrics: list[str] = field(default_factory=lambda: list(PERFORMANCE_METRICS.keys()))
    n_simulations: int           = 30
    test_size: float             = 0.2
    data_dir: str                = "data"
    results_dir: str             = "results"
    logs_dir: str                = "logs"
    n_jobs: int                  = 1  # passed to RandomForestTransparent; -1 = all cores
    # Forest regularisation. The defaults (unlimited depth, leaves of one
    # sample) are the standard forest every frozen result used; larger
    # min_samples_leaf or a depth cap stop the trees memorising their
    # bootstrap sample and are run as separate result sets.
    max_depth: int | None        = None
    min_samples_leaf: int        = 1
    # What the per-tree selection scores are measured on. "train": every tree
    # on all training rows (including the rows it was grown on). "oob": every
    # tree on its own out-of-bag rows, which it never saw.
    selection_scores: str        = "train"
    # Also write <result file>.trees.npz: for every simulation, the split, every
    # tree's 0/1 predictions on the training and test rows, every tree's
    # selection scores, depth and leaf count. Enough to redo any selection rule
    # or metric later without refitting a forest. Off by default (file size).
    save_trees: bool             = False
    # Base seed. Simulation i uses seed + i for both its train/test split and
    # its forest, so the 30 simulations differ from each other but a rerun
    # with the same seed reproduces every number. None = unseeded (not
    # reproducible; only for exploration).
    seed: int | None             = 20260930

    def __post_init__(self):
        if self.dataset not in self._available():
            from .datasets import available_datasets
            raise ValueError(
                f"Unknown dataset '{self.dataset}'. "
                f"Available: {available_datasets()}"
            )
        if not 0 < self.test_size < 1:
            raise ValueError(f"test_size must be in (0, 1), got {self.test_size}")
        if self.n_simulations < 1:
            raise ValueError(f"n_simulations must be >= 1, got {self.n_simulations}")
        unknown = set(self.fairness_metrics) - set(FAIRNESS_METRICS)
        if unknown:
            raise ValueError(f"Unknown fairness metrics: {unknown}")
        unknown_perf = set(self.performance_metrics) - set(PERFORMANCE_METRICS)
        if unknown_perf:
            raise ValueError(f"Unknown performance metrics: {unknown_perf}")
        if not self.performance_metrics:
            raise ValueError("performance_metrics must not be empty")
        if self.selection_scores not in ("train", "oob"):
            raise ValueError(f"selection_scores must be 'train' or 'oob', got {self.selection_scores!r}")
        if not self.n_trees_list:
            raise ValueError("n_trees_list must not be empty")
        if not self.n_fronts_list and not self.percentages:
            raise ValueError("at least one of n_fronts_list / percentages must be non-empty")
        for p in self.percentages:
            if not 0 < p <= 1:
                raise ValueError(f"percentages must be in (0, 1], got {p}")

    @staticmethod
    def _available() -> list[str]:
        from .datasets import available_datasets
        return available_datasets()


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class TimingRecord:
    """Mean wall-clock times (seconds) for one n_trees value, averaged over simulations."""
    dataset: str
    n_trees: int
    n_simulations: int
    mean_fit_s: float
    mean_eval_s: float
    std_fit_s: float
    std_eval_s: float

    @property
    def mean_overhead_ms(self) -> float:
        """Extra cost of Pareto selection + per-tree scoring over bare fit, in milliseconds."""
        return self.mean_eval_s * 1000


@dataclass
class SimulationResult:
    """Mean +/- std statistics for one (dataset, n_trees, selection,
    performance objective, fairness objective) cell."""
    dataset: str
    n_trees: int
    selection: str              # "fronts" | "percentage"
    n_fronts: int | None        # set when selection == "fronts"
    percentage: float | None    # set when selection == "percentage"
    fairness_metric: str
    n_simulations: int
    mean_rf_performance: dict        # {perf_metric_name: float}, test
    mean_rf_fairness: float
    mean_ensemble_performance: dict  # {perf_metric_name: float}, test
    mean_ensemble_fairness: float
    std_rf_performance: dict
    std_rf_fairness: float
    std_ensemble_performance: dict
    std_ensemble_fairness: float
    mean_rf_performance_train: dict
    mean_rf_fairness_train: float
    mean_ensemble_performance_train: dict
    mean_ensemble_fairness_train: float
    std_rf_performance_train: dict
    std_rf_fairness_train: float
    std_ensemble_performance_train: dict
    std_ensemble_fairness_train: float
    # Wall-clock seconds per simulation, mean and std over simulations.
    # Components (all for this n_trees and this fairness metric):
    #   fit     - forest training, scaled to n_trees / max(n_trees_list)
    #             because one forest is grown per simulation and sliced
    #   rf_vote - majority vote of all n_trees, train + test
    #   scoring - per-tree training scores for this performance and fairness metric
    #   fronts  - Pareto front peeling this selection needed
    #   select  - subset construction plus the ensemble's majority votes
    # rf    = fit + rf_vote                    (the standard forest)
    # total = fit + scoring + fronts + select  (this FairFront selection)
    mean_time_fit_s: float = 0.0
    mean_time_rf_vote_s: float = 0.0
    mean_time_scoring_s: float = 0.0
    mean_time_fronts_s: float = 0.0
    mean_time_select_s: float = 0.0
    mean_time_rf_s: float = 0.0
    std_time_rf_s: float = 0.0
    mean_time_total_s: float = 0.0
    std_time_total_s: float = 0.0
    # The performance objective the trees were selected on. Older result
    # files predate it and were all selected on accuracy.
    performance_metric: str = "accuracy"


def _timing_fields(vals: dict) -> dict:
    """Mean/std timing fields for SimulationResult from one bucket's per-simulation lists."""
    fit     = np.asarray(vals["t_fit"])
    rf_vote = np.asarray(vals["t_rf_vote"])
    scoring = np.asarray(vals["t_scoring"])
    fronts  = np.asarray(vals["t_fronts"])
    select  = np.asarray(vals["t_select"])
    rf      = fit + rf_vote
    total   = fit + scoring + fronts + select
    return {
        "mean_time_fit_s":     float(fit.mean()),
        "mean_time_rf_vote_s": float(rf_vote.mean()),
        "mean_time_scoring_s": float(scoring.mean()),
        "mean_time_fronts_s":  float(fronts.mean()),
        "mean_time_select_s":  float(select.mean()),
        "mean_time_rf_s":      float(rf.mean()),
        "std_time_rf_s":       float(rf.std()),
        "mean_time_total_s":   float(total.mean()),
        "std_time_total_s":    float(total.std()),
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def _environment() -> dict:
    """Library versions the numbers were produced with, for reproducibility."""
    import os
    import pandas, sklearn

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next((l.split(":", 1)[1].strip() for l in fh if l.startswith("model name")), cpu)
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return {
        "cpu":          cpu,
        "logical_cpus": os.cpu_count(),
        "python":       platform.python_version(),
        "numpy":        np.__version__,
        "pandas":       pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "platform":     platform.platform(),
    }


class Experiment:
    """
    Runs `config.n_simulations` independent train/test splits and averages
    results across (n_trees, selection, fairness_metric) combinations.

    Per simulation, one forest is trained at `max(n_trees_list)` trees and
    every tree is predicted exactly once on train and test; each smaller
    `n_trees` value re-uses a prefix of that same forest's predictions
    instead of retraining a fresh forest, since RandomForestTransparent
    grows trees sequentially and independently — the first N trees of a
    forest of size M are exactly what a forest grown with n_trees=N would
    have produced.

    Results are saved as JSON to `config.results_dir` and a log file is
    written to `config.logs_dir`.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.timing_records_: list[TimingRecord] = []
        self._setup_logging()

    def _setup_logging(self) -> None:
        logs_dir = Path(self.config.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time())
        log_file  = logs_dir / f"experiment_{self.config.dataset}_{timestamp}.log"

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(),
            ],
            force=True,
        )
        logger.info(f"Experiment started. Logging to {log_file}")

    def run(self) -> list[SimulationResult]:
        cfg     = self.config
        dataset = load_dataset(cfg.dataset, cfg.data_dir)

        logger.info(
            f"Dataset '{dataset.name}': {dataset.X.shape[0]} samples, "
            f"{dataset.X.shape[1]} features"
        )
        logger.info(
            f"Config: {cfg.n_simulations} sims x {len(cfg.n_trees_list)} tree counts x "
            f"({len(cfg.n_fronts_list)} front counts + {len(cfg.percentages)} percentages) x "
            f"{len(cfg.performance_metrics)} performance x {len(cfg.fairness_metrics)} "
            f"fairness metrics, n_jobs={cfg.n_jobs}, seed={cfg.seed}"
        )

        n_max = max(cfg.n_trees_list)

        # Accumulate raw per-simulation values.
        # key = (n_trees, "fronts"|"percentage", n_fronts_or_percentage,
        #        performance_metric, fairness_metric)
        def _bucket() -> dict:
            return {
                "rf_perf":  {p: [] for p in PERFORMANCE_METRICS},
                "ens_perf": {p: [] for p in PERFORMANCE_METRICS},
                "rf_fair": [], "ens_fair": [],
                "rf_perf_tr":  {p: [] for p in PERFORMANCE_METRICS},
                "ens_perf_tr": {p: [] for p in PERFORMANCE_METRICS},
                "rf_fair_tr": [], "ens_fair_tr": [],
                "t_fit": [], "t_rf_vote": [], "t_scoring": [], "t_fronts": [], "t_select": [],
            }

        raw: dict[tuple, dict] = {}
        for n in cfg.n_trees_list:
            for pm in cfg.performance_metrics:
                for m in cfg.fairness_metrics:
                    for f in cfg.n_fronts_list:
                        raw[(n, "fronts", f, pm, m)] = _bucket()
                    for p in cfg.percentages:
                        raw[(n, "percentage", p, pm, m)] = _bucket()

        timing_raw: dict[int, dict[str, list[float]]] = {
            n: {"fit": [], "eval": []} for n in cfg.n_trees_list
        }

        t_start = time.time()
        trees_log: dict[str, list] = {k: [] for k in (
            "idx_train", "idx_test", "pred_train_bits", "pred_test_bits",
            "tree_scores", "tree_depth", "tree_leaves")}

        for sim in range(cfg.n_simulations):
            logger.info(f"Simulation {sim + 1}/{cfg.n_simulations}")

            sim_seed = None if cfg.seed is None else cfg.seed + sim
            indices = np.arange(len(dataset.y))
            X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
                dataset.X, dataset.y, indices,
                test_size=cfg.test_size,
                random_state=sim_seed,
                stratify=dataset.y,
            )
            sensitive_train = dataset.sensitive[idx_train]
            sensitive_test  = dataset.sensitive[idx_test]
            y_train_arr = y_train.values if hasattr(y_train, "values") else np.asarray(y_train)
            y_test_arr  = y_test.values  if hasattr(y_test, "values")  else np.asarray(y_test)

            # Train ONE forest at the largest requested size and predict
            # every tree once; each n_trees value below just slices a
            # prefix of these matrices (~n_max/n_trees fewer RF fits than
            # retraining a fresh forest per n_trees value).
            fte = FairTreeEnsemble(
                n_trees=n_max, n_jobs=cfg.n_jobs, random_state=sim_seed,
                max_depth=cfg.max_depth, min_samples_leaf=cfg.min_samples_leaf,
            )

            t0 = time.perf_counter()
            fte.fit(X_train, y_train)
            fit_time_full = time.perf_counter() - t0

            pred_train_all = fte.rf.predict_all_trees(X_train)
            pred_test_all  = fte.rf.predict_all_trees(X_test)

            # A tree's own (accuracy, fairness) scores don't depend on how many
            # other trees sit alongside it, so score all n_max trees once and
            # give each n_trees slice the matching prefix, instead of rescoring
            # the same trees once per tree-count value.
            oob_mask = None
            if cfg.selection_scores == "oob":
                # Row r is out-of-bag for tree t unless t's bootstrap sample drew it.
                oob_mask = fte.rf.oob_mask(len(y_train_arr))
            t0 = time.perf_counter()
            per_tree_full, score_col_times = compute_per_tree_scores(
                pred_train_all, y_train_arr, sensitive_train, cfg.fairness_metrics,
                return_times=True, performance_metrics=cfg.performance_metrics,
                oob_mask=oob_mask,
            )
            per_tree_time = time.perf_counter() - t0
            if cfg.save_trees:
                # Rows are in the split's order (idx_train / idx_test), trees in
                # fit order; a bit is 1 where the tree predicts the positive class.
                trees_log["idx_train"].append(np.asarray(idx_train, dtype=np.int32))
                trees_log["idx_test"].append(np.asarray(idx_test, dtype=np.int32))
                trees_log["pred_train_bits"].append(np.packbits(pred_train_all.T > 0, axis=1))
                trees_log["pred_test_bits"].append(np.packbits(pred_test_all.T > 0, axis=1))
                trees_log["tree_scores"].append(np.asarray(per_tree_full, dtype=np.float32))
                trees_log["tree_depth"].append(np.array([t.get_depth() for t in fte.rf.trees_], dtype=np.int16))
                trees_log["tree_leaves"].append(np.array([t.get_n_leaves() for t in fte.rf.trees_], dtype=np.int32))
            n_perf = len(cfg.performance_metrics)
            perf_col   = {p: j for j, p in enumerate(cfg.performance_metrics)}
            metric_col = {m: n_perf + j for j, m in enumerate(cfg.fairness_metrics)}

            for n_trees in cfg.n_trees_list:
                sub_train = pred_train_all[:, :n_trees]
                sub_test  = pred_test_all[:, :n_trees]

                t0 = time.perf_counter()
                summary = evaluate_predictions(
                    sub_train, sub_test,
                    y_train_arr, y_test_arr, sensitive_train, sensitive_test,
                    fairness_metrics=cfg.fairness_metrics,
                    n_fronts_list=cfg.n_fronts_list,
                    percentages=cfg.percentages,
                    per_tree_scores=per_tree_full[:n_trees],
                    performance_metrics=cfg.performance_metrics,
                )
                eval_time = time.perf_counter() - t0

                # Fit and per-tree scoring are both shared across every size in
                # this simulation, so attribute each proportionally.
                timing_raw[n_trees]["fit"].append(fit_time_full * n_trees / n_max)
                timing_raw[n_trees]["eval"].append(
                    eval_time + per_tree_time * n_trees / n_max
                )

                for result in summary.ensemble_results:
                    selection = "fronts" if result.n_fronts is not None else "percentage"
                    value     = result.n_fronts if result.n_fronts is not None else result.percentage
                    key = (n_trees, selection, value,
                           result.performance_metric, result.fairness_metric)
                    b = raw[key]
                    for p in PERFORMANCE_METRICS:
                        b["rf_perf"][p].append(summary.rf_performance[p])
                        b["ens_perf"][p].append(result.performance[p])
                        b["rf_perf_tr"][p].append(summary.rf_performance_train[p])
                        b["ens_perf_tr"][p].append(result.performance_train[p])
                    b["rf_fair"].append(summary.rf_fairness[result.fairness_metric])
                    b["ens_fair"].append(result.target_fairness)
                    b["rf_fair_tr"].append(summary.rf_fairness_train[result.fairness_metric])
                    b["ens_fair_tr"].append(result.target_fairness_train)
                    b["t_fit"].append(fit_time_full * n_trees / n_max)
                    b["t_rf_vote"].append(summary.rf_vote_time_s)
                    b["t_scoring"].append(
                        (score_col_times[perf_col[result.performance_metric]]
                         + score_col_times[metric_col[result.fairness_metric]])
                        * n_trees / n_max
                    )
                    b["t_fronts"].append(result.fronts_time_s)
                    b["t_select"].append(result.select_time_s)

        elapsed = time.time() - t_start
        logger.info(f"Simulations complete in {elapsed:.1f}s")

        # Aggregate
        aggregated = [
            SimulationResult(
                dataset=cfg.dataset,
                n_trees=n_trees,
                selection=selection,
                n_fronts=(value if selection == "fronts" else None),
                percentage=(value if selection == "percentage" else None),
                fairness_metric=metric,
                performance_metric=perf_obj,
                n_simulations=cfg.n_simulations,
                mean_rf_performance={p: float(np.mean(v)) for p, v in vals["rf_perf"].items()},
                mean_rf_fairness=float(np.mean(vals["rf_fair"])),
                mean_ensemble_performance={p: float(np.mean(v)) for p, v in vals["ens_perf"].items()},
                mean_ensemble_fairness=float(np.mean(vals["ens_fair"])),
                std_rf_performance={p: float(np.std(v)) for p, v in vals["rf_perf"].items()},
                std_rf_fairness=float(np.std(vals["rf_fair"])),
                std_ensemble_performance={p: float(np.std(v)) for p, v in vals["ens_perf"].items()},
                std_ensemble_fairness=float(np.std(vals["ens_fair"])),
                mean_rf_performance_train={p: float(np.mean(v)) for p, v in vals["rf_perf_tr"].items()},
                mean_rf_fairness_train=float(np.mean(vals["rf_fair_tr"])),
                mean_ensemble_performance_train={p: float(np.mean(v)) for p, v in vals["ens_perf_tr"].items()},
                mean_ensemble_fairness_train=float(np.mean(vals["ens_fair_tr"])),
                std_rf_performance_train={p: float(np.std(v)) for p, v in vals["rf_perf_tr"].items()},
                std_rf_fairness_train=float(np.std(vals["rf_fair_tr"])),
                std_ensemble_performance_train={p: float(np.std(v)) for p, v in vals["ens_perf_tr"].items()},
                std_ensemble_fairness_train=float(np.std(vals["ens_fair_tr"])),
                **_timing_fields(vals),
            )
            for (n_trees, selection, value, perf_obj, metric), vals in raw.items()
        ]

        self.timing_records_ = [
            TimingRecord(
                dataset=cfg.dataset,
                n_trees=n_trees,
                n_simulations=cfg.n_simulations,
                mean_fit_s=float(np.mean(vals["fit"])),
                mean_eval_s=float(np.mean(vals["eval"])),
                std_fit_s=float(np.std(vals["fit"])),
                std_eval_s=float(np.std(vals["eval"])),
            )
            for n_trees, vals in timing_raw.items()
        ]

        out_path = self._save(aggregated)
        self._save_per_simulation(out_path, raw)
        if cfg.save_trees:
            self._save_trees(out_path, trees_log, n_train=len(y_train_arr), n_test=len(y_test_arr))
        return aggregated

    def _save_trees(self, json_path: Path, log: dict, n_train: int, n_test: int) -> None:
        """Write <result file>.trees.npz (see ExperimentConfig.save_trees).

        Arrays have one leading axis per simulation. pred_*_bits are
        np.packbits over rows: unpack with np.unpackbits(a, axis=-1, count=n_rows).
        tree_scores columns are score_columns (performance metrics first, then
        fairness metrics), measured as selection_scores says (train or oob).
        y and the sensitive attribute come from the dataset via idx_train/idx_test.
        Bootstrap samples are not stored: RandomForestTransparent.fit with the
        simulation's seed (seed + i) regenerates them without fitting.
        """
        cfg = self.config
        arrays = {k: np.stack(v) for k, v in log.items()}
        arrays["score_columns"] = np.array(list(cfg.performance_metrics) + list(cfg.fairness_metrics))
        arrays["n_train"] = np.array(n_train)
        arrays["n_test"] = np.array(n_test)
        arrays["sim_seeds"] = np.array([-1 if cfg.seed is None else cfg.seed + i
                                        for i in range(cfg.n_simulations)])
        out = json_path.with_suffix(".trees.npz")
        np.savez_compressed(out, **arrays)
        logger.info(f"Per-tree data saved to {out}")

    def _save(self, results: list[SimulationResult]) -> None:
        results_dir = Path(self.config.results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / f"results_{self.config.dataset}_{int(time.time())}.json"
        payload = {
            "config":  asdict(self.config),
            "environment": _environment(),
            "results": [asdict(r) for r in results],
        }
        with open(out_path, "w") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        logger.info(f"Results saved to {out_path}")
        return out_path

    def _save_per_simulation(self, json_path: Path, raw: dict) -> None:
        """Write the per-simulation values behind every aggregated row.

        The JSON keeps only the mean and standard deviation over simulations.
        Simulation i of a cell and simulation i of the standard forest come
        from the same forest, so the right test for "is the ensemble fairer?"
        is a paired one; that needs the individual values, saved here as
        <result file>.persim.npz with one row per key (same order as the
        JSON's results) and one column per simulation. See src/persim.py.
        """
        import numpy as _np
        keys = list(raw.keys())
        arrays = {
            "keys": _np.array([json.dumps([k[0], k[1], k[2], k[3], k[4]]) for k in keys]),
            "rf_fair":      _np.array([raw[k]["rf_fair"] for k in keys]),
            "ens_fair":     _np.array([raw[k]["ens_fair"] for k in keys]),
            "rf_fair_tr":   _np.array([raw[k]["rf_fair_tr"] for k in keys]),
            "ens_fair_tr":  _np.array([raw[k]["ens_fair_tr"] for k in keys]),
            "rf_perf":      _np.array([raw[k]["rf_perf"][k[3]] for k in keys]),
            "ens_perf":     _np.array([raw[k]["ens_perf"][k[3]] for k in keys]),
            "rf_perf_tr":   _np.array([raw[k]["rf_perf_tr"][k[3]] for k in keys]),
            "ens_perf_tr":  _np.array([raw[k]["ens_perf_tr"][k[3]] for k in keys]),
        }
        _np.savez_compressed(json_path.with_suffix(".persim.npz"), **arrays)
        logger.info(f"Per-simulation values saved to {json_path.with_suffix('.persim.npz')}")
