"""
One visual style for every FairFront figure.

The paper figures (src/plotting.py and scripts/) all read these values.

Series are indexed by position: the first, second and third Pareto-front
selection (or percentage target) take SERIES_COLORS[0], [1], [2].
"""

from __future__ import annotations

RF_COLOR = "#3b82f6"
SERIES_COLORS = ["#f59e0b", "#22c55e", "#ef4444", "#8b5cf6", "#0891b2"]
OTHER_TREES_COLOR = "#9ca3af"

RF_LABEL = "Full forest"


def series_label(selection: str, key: float) -> str:
    """Name of one selection level: 'Front 1', 'Fronts 1-2' style, or 'Top 30%'."""
    if selection == "percentage":
        return f"Top {key:.0%}"
    key = int(key)
    return "Front 1" if key == 1 else f"Fronts 1–{key}"


def series_color(i: int) -> str:
    return SERIES_COLORS[i % len(SERIES_COLORS)]


def as_dict() -> dict:
    """The values the web page needs, for embedding as JSON."""
    return {
        "rf_color": RF_COLOR,
        "series_colors": SERIES_COLORS,
        "other_trees_color": OTHER_TREES_COLOR,
        "rf_label": RF_LABEL,
    }
