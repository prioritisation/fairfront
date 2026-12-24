"""Read the per-simulation values saved beside each result file.

`results_<dataset>_<ts>.json` holds means and standard deviations. The sibling
`results_<dataset>_<ts>.persim.npz` holds the individual values, one row per
aggregated row and one column per simulation, so a paired test can compare the
ensemble with the standard forest simulation by simulation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Value arrays in the file, all shaped (n_rows, n_simulations).
FIELDS = ("rf_fair", "ens_fair", "rf_fair_tr", "ens_fair_tr",
          "rf_perf", "ens_perf", "rf_perf_tr", "ens_perf_tr")


def sidecar_path(json_path: str | Path) -> Path:
    return Path(json_path).with_suffix(".persim.npz")


def load(json_path: str | Path) -> dict[tuple, dict[str, np.ndarray]]:
    """Map (n_trees, selection, n_fronts_or_percentage, performance_metric,
    fairness_metric) to {field: array of length n_simulations}.

    `selection` is "fronts" or "percentage"; the third element is the front
    count or the share of the forest. Raises FileNotFoundError when the run
    pre-dates per-simulation storage.
    """
    path = sidecar_path(json_path)
    with np.load(path, allow_pickle=False) as z:
        keys = [tuple(json.loads(k)) for k in z["keys"]]
        data = {name: z[name] for name in FIELDS}
    return {k: {name: data[name][i] for name in FIELDS} for i, k in enumerate(keys)}
