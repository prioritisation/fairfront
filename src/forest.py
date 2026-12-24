"""
RandomForestTransparent: a random forest that exposes per-tree predictions.

sklearn's RandomForestClassifier pools predictions internally and does not
provide easy access to individual tree outputs on arbitrary subsets.
This class replicates standard random forest training (a bootstrap sample
per tree, `max_features` candidate features drawn at every split) while
keeping every tree accessible for downstream Pareto selection.
"""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)


def majority_vote(pred_matrix: np.ndarray, subset: np.ndarray | list[int] | None = None) -> np.ndarray:
    """
    Majority-vote prediction across columns of a precomputed prediction matrix.

    Operates on an already-computed (n_samples, n_trees) matrix — e.g. from
    `RandomForestTransparent.predict_all_trees()` — so evaluating many
    different tree subsets from the same forest never re-runs `tree.predict()`,
    unlike `RandomForestTransparent.predict_subset()`.

    Parameters
    ----------
    pred_matrix : ndarray, shape (n_samples, n_trees)
    subset : array-like of int or None
        Column indices (tree indices) to vote over. None votes over every
        column (the full forest).
    """
    cols = pred_matrix if subset is None else pred_matrix[:, np.asarray(subset, dtype=int)]
    if cols.shape[1] == 0:
        raise ValueError("subset is empty")

    # Fast path for the +/-1 labelling every dataset loader produces: the
    # majority vote is just the sign of the row sum, which numpy does in one
    # vectorised pass instead of building a Counter object per sample row.
    # A tied row (sum == 0, only reachable with an even number of trees)
    # resolves to the row's first element, matching what Counter's
    # first-seen-wins ordering did.
    mn, mx = cols.min(), cols.max()
    if mn >= -1 and mx <= 1 and not np.any(cols == 0):
        totals = cols.sum(axis=1)
        return np.where(totals > 0, 1, np.where(totals < 0, -1, cols[:, 0])).astype(cols.dtype)

    # General fallback for any other labelling.
    return np.array([Counter(row).most_common(1)[0][0] for row in cols])


def _fit_one_tree(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    max_depth: int | None,
    random_state: int | None,
    max_features: int,
    min_samples_leaf: int | float = 1,
) -> DecisionTreeClassifier:
    """Fit a single tree on a pre-sampled bootstrap subset.

    `max_features` candidate features are drawn afresh at every split, as in
    a standard random forest. Before 2026-09-23 the features were drawn once
    per tree and the whole tree grown from that subset (random subspace),
    which left the forest vote near-constant on several datasets.

    Kept as a module-level function so joblib can pickle it for
    multiprocessing workers.
    """
    tree = DecisionTreeClassifier(
        max_depth=max_depth, random_state=random_state, max_features=max_features,
        min_samples_leaf=min_samples_leaf,
    )
    tree.fit(X_sub, y_sub)
    return tree


class RandomForestTransparent:

    def __init__(
        self,
        n_trees: int = 100,
        max_features: str | int = "sqrt",
        max_depth: int | None = None,
        random_state: int | None = None,
        n_jobs: int = 1,
        min_samples_leaf: int | float = 1,
    ):
        """
        Parameters
        ----------
        n_trees : int
            Number of decision trees to grow.
        max_features : "sqrt" | "log2" | int
            Number of candidate features drawn at each split.
        max_depth : int or None
            Maximum tree depth (None = unlimited).
        min_samples_leaf : int or float
            Smallest number (or fraction) of bootstrap samples a leaf may hold.
            1 (the default) lets trees grow until pure and so memorise their
            bootstrap sample; larger values regularise the trees.
        random_state : int or None
            Seed for reproducibility.
        n_jobs : int
            Number of parallel jobs for tree fitting (passed to joblib).
            1 = sequential; -1 = use all available cores. Prediction loops
            remain sequential because per-tree inference is fast enough that
            parallelism overhead exceeds the savings.
        """
        if n_trees < 1:
            raise ValueError(f"n_trees must be >= 1, got {n_trees}")
        if isinstance(max_features, int) and max_features < 1:
            raise ValueError(f"max_features as int must be >= 1, got {max_features}")

        self.n_trees = n_trees
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

        # Populated by fit()
        self.trees_: list[DecisionTreeClassifier] = []
        self.bootstrap_indices_: list[np.ndarray] = []
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _n_features_subset(self, n_features: int) -> int:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, int):
            if self.max_features > n_features:
                raise ValueError(
                    f"max_features={self.max_features} exceeds n_features={n_features}"
                )
            return self.max_features
        raise ValueError(
            f"max_features must be 'sqrt', 'log2', or int; got {self.max_features!r}"
        )

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "RandomForestTransparent":
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        y_arr = y.values if isinstance(y, pd.Series) else np.asarray(y)

        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y must have the same number of rows")

        n_samples, n_features = X_arr.shape
        n_feat_sub = self._n_features_subset(n_features)

        rng = np.random.default_rng(self.random_state)

        # Generate all bootstrap indices and per-tree seeds sequentially
        # first. This keeps the RNG advances deterministic regardless of
        # n_jobs, so results are reproducible whether running single- or
        # multi-core. Each tree needs its own seed because the seed decides
        # which features it tries at each split; one shared seed would make
        # every tree try the same feature sequence.
        samples = [
            (rng.choice(n_samples, size=n_samples, replace=True),
             int(rng.integers(0, 2**31 - 1)))
            for _ in range(self.n_trees)
        ]

        # Fit trees in parallel. Each worker receives a pre-sliced array so
        # joblib only serialises the bootstrap subset, not the full dataset.
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one_tree)(
                X_arr[boot_idx],
                y_arr[boot_idx],
                self.max_depth,
                seed,
                n_feat_sub,
                self.min_samples_leaf,
            )
            for boot_idx, seed in samples
        )

        self.trees_             = fitted
        self.bootstrap_indices_ = [boot_idx for boot_idx, _ in samples]
        self._is_fitted = True
        logger.debug(
            f"Fitted {self.n_trees} trees on {self.n_jobs} job(s), "
            f"{n_feat_sub}/{n_features} features per split"
        )
        return self

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

    def _to_array(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

    def predict_tree(self, X: pd.DataFrame | np.ndarray, tree_id: int) -> np.ndarray:
        """Return predictions from a single tree."""
        self._require_fitted()
        if not 0 <= tree_id < self.n_trees:
            raise IndexError(f"tree_id {tree_id} out of range [0, {self.n_trees})")
        X_arr = self._to_array(X)
        return self.trees_[tree_id].predict(X_arr)

    def oob_mask(self, n_rows: int) -> np.ndarray:
        """Boolean (n_rows, n_trees) matrix: True where the row is out-of-bag for the tree.

        A row is out-of-bag for a tree when that tree's bootstrap sample did not
        draw it, so the tree has never seen it. About 36.8% of rows are
        out-of-bag for any one tree. `n_rows` is the number of training rows the
        forest was fitted on.
        """
        self._require_fitted()
        mask = np.ones((n_rows, self.n_trees), dtype=bool)
        for t, boot in enumerate(self.bootstrap_indices_):
            mask[boot, t] = False
        return mask

    def predict_all_trees(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Return predictions from every tree.

        Returns
        -------
        ndarray, shape (n_samples, n_trees)
        """
        self._require_fitted()
        X_arr = self._to_array(X)
        return np.column_stack([
            self.trees_[i].predict(X_arr)
            for i in range(self.n_trees)
        ])

    def predict_subset(
        self, X: pd.DataFrame | np.ndarray, tree_indices: np.ndarray | list[int]
    ) -> np.ndarray:
        """Majority-vote prediction over an arbitrary subset of trees.

        Re-predicts each requested tree from scratch. When predictions for
        the full forest are already available (e.g. from
        `predict_all_trees()`), prefer the module-level `majority_vote()`
        to slice the existing matrix instead of calling this repeatedly.
        """
        self._require_fitted()
        tree_indices = np.asarray(tree_indices, dtype=int)
        if len(tree_indices) == 0:
            raise ValueError("tree_indices is empty")
        invalid = tree_indices[(tree_indices < 0) | (tree_indices >= self.n_trees)]
        if len(invalid) > 0:
            raise IndexError(f"Invalid tree indices: {invalid}")

        X_arr = self._to_array(X)
        preds = np.column_stack([
            self.trees_[i].predict(X_arr)
            for i in tree_indices
        ])
        return np.array([Counter(row).most_common(1)[0][0] for row in preds])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Full-forest majority-vote prediction."""
        self._require_fitted()
        return self.predict_subset(X, np.arange(self.n_trees))
