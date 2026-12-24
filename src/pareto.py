"""
Sequential Pareto front peeling for two-objective problems.

Convention: objective 0 is maximised (e.g. accuracy),
            objective 1 is minimised (e.g. a fairness violation metric).
"""

from __future__ import annotations

import time

import numpy as np


class ParetoFrontier:

    @staticmethod
    def get_all_fronts(
        scores: np.ndarray, return_times: bool = False
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[float]]:
        """
        Peel every Pareto front from `scores` until no points remain.

        Returns
        -------
        list of ndarray
            Each element holds the indices belonging to one successive
            front (front 0 is non-dominated overall, front 1 is
            non-dominated once front 0 is removed, and so on).
        list of float, only when `return_times` is True
            Wall-clock seconds spent peeling each front. The cumulative sum
            up to front L is what selecting the first L fronts costs, since
            peeling can stop there.
        """
        if scores.ndim != 2 or scores.shape[1] != 2:
            raise ValueError(
                f"scores must be shape (n_points, 2), got {scores.shape}"
            )

        remaining = np.arange(len(scores))
        fronts: list[np.ndarray] = []
        times: list[float] = []

        while len(remaining) > 0:
            t0 = time.perf_counter()
            # Pairwise dominance as two broadcast comparisons rather than a
            # nested Python loop. For the still-unassigned points S:
            #   at_least_as_good[i, j] -> j is >= i on objective 0 and <= i on objective 1
            #   strictly_better[i, j]  -> j beats i outright on at least one objective
            # j dominates i when both hold; i is dominated if any j does so.
            # The diagonal needs no masking: at_least_as_good[i, i] is True but
            # strictly_better[i, i] is False, so a point never dominates itself.
            S = scores[remaining]
            at_least_as_good = (
                (S[None, :, 0] >= S[:, None, 0]) & (S[None, :, 1] <= S[:, None, 1])
            )
            strictly_better = (
                (S[None, :, 0] > S[:, None, 0]) | (S[None, :, 1] < S[:, None, 1])
            )
            dominated = (at_least_as_good & strictly_better).any(axis=1)

            front = remaining[~dominated]
            fronts.append(front)
            remaining = remaining[dominated]
            times.append(time.perf_counter() - t0)

        if return_times:
            return fronts, times
        return fronts

    @staticmethod
    def get_front_indices(scores: np.ndarray, n_fronts: int = 1) -> np.ndarray:
        """
        Return indices of points belonging to the first `n_fronts` Pareto fronts.

        Parameters
        ----------
        scores : ndarray, shape (n_points, 2)
            Column 0 is maximised; column 1 is minimised.
        n_fronts : int >= 1
            Number of fronts to peel and include.

        Returns
        -------
        ndarray of int
            Indices of selected points (order reflects front membership).

        Raises
        ------
        ValueError
            If `scores` has the wrong shape or `n_fronts` < 1.
        """
        if n_fronts < 1:
            raise ValueError(f"n_fronts must be >= 1, got {n_fronts}")

        fronts = ParetoFrontier.get_all_fronts(scores)

        selected: list[int] = []
        for front in fronts[:n_fronts]:
            selected.extend(front.tolist())

        return np.array(selected, dtype=int)

    @staticmethod
    def count_per_front(scores: np.ndarray, max_fronts: int = 10) -> list[int]:
        """
        Return the number of points in each successive Pareto front,
        up to `max_fronts` fronts (or until no points remain).
        """
        fronts = ParetoFrontier.get_all_fronts(scores)
        return [len(front) for front in fronts[:max_fronts]]

    @staticmethod
    def maxmin_selection(
        front_indices: np.ndarray, scores: np.ndarray, n_select: int
    ) -> np.ndarray:
        """
        Max-min diversity selection of `n_select` points from one Pareto front.

        Greedily seeds the subset with the two extreme points (best on each
        normalised objective), then repeatedly adds whichever remaining
        point maximises its minimum distance to the points already
        selected — spreading the subset evenly across the front rather
        than clustering it near one end.

        Parameters
        ----------
        front_indices : ndarray
            Indices (into `scores`) of the points making up one Pareto front.
        scores : ndarray, shape (n_points, 2)
            Same convention as elsewhere: column 0 maximised, column 1
            minimised.
        n_select : int
            Number of points to pick from this front.
        """
        front_indices = np.asarray(front_indices, dtype=int)

        if n_select >= len(front_indices):
            return front_indices.copy()
        if n_select == 1:
            return np.array([front_indices[0]])

        F = scores[front_indices].astype(float).copy()
        F[:, 1] = -F[:, 1]  # both columns now "higher is better"

        mins = F.min(axis=0)
        maxs = F.max(axis=0)
        denom = maxs - mins
        denom[denom == 0] = 1
        F = (F - mins) / denom

        D = np.sqrt(np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=2))

        idx_acc = int(np.argmax(F[:, 0]))
        idx_fair = int(np.argmax(F[:, 1]))
        selected = [idx_acc]
        if idx_fair != idx_acc:
            selected.append(idx_fair)

        if len(selected) >= n_select:
            return front_indices[selected[:n_select]]

        remaining = list(set(range(len(front_indices))) - set(selected))
        while len(selected) < n_select:
            best, best_distance = None, -1.0
            for r in remaining:
                d = np.min(D[r, selected])
                if d > best_distance:
                    best_distance, best = d, r
            selected.append(best)
            remaining.remove(best)

        return front_indices[np.array(selected)]

    @staticmethod
    def select_percentage(
        fronts: list[np.ndarray], scores: np.ndarray, percentage: float, total_trees: int
    ) -> np.ndarray:
        """
        Build a subset targeting `percentage` of `total_trees`.

        Whole Pareto fronts are added in order until adding the next one
        would overshoot the target; the remainder is then filled from that
        next front using max-min diversity selection, so the final subset
        size always matches `round(percentage * total_trees)` (minimum 1).

        Parameters
        ----------
        fronts : list of ndarray
            Successive Pareto fronts, e.g. from `get_all_fronts`.
        scores : ndarray, shape (n_points, 2)
            Same convention as elsewhere.
        percentage : float in (0, 1]
            Target fraction of `total_trees` to select.
        total_trees : int
            The forest size the percentage is relative to.
        """
        target = max(int(np.round(percentage * total_trees)), 1)

        subset: list[int] = []
        for front in fronts:
            if len(subset) + len(front) <= target:
                subset.extend(front.tolist())
                continue

            missing = target - len(subset)
            if missing > 0:
                subset.extend(
                    ParetoFrontier.maxmin_selection(front, scores, missing).tolist()
                )
            break

        return np.array(subset, dtype=int)
