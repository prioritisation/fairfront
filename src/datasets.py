"""
Dataset loaders for the FairFront experiments.

Each dataset is encapsulated in a loader class that inherits from
DatasetLoader.  New datasets can be added by subclassing DatasetLoader
and registering the instance in _REGISTRY.

Public API
----------
load_dataset(name, data_dir)  -> Dataset
available_datasets()          -> list[str]
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    sensitive: np.ndarray
    sensitive_name: str
    description: str = ""

    def __post_init__(self):
        if len(self.X) != len(self.y):
            raise ValueError("X and y must have the same number of rows")
        if len(self.sensitive) != len(self.y):
            raise ValueError("sensitive array length must match y")
        unique = set(np.unique(self.sensitive))
        if not unique.issubset({0.0, 1.0}):
            raise ValueError(f"sensitive must be binary (0/1), found: {unique}")


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class DatasetLoader(ABC):

    name: str = ""
    description: str = ""

    def load(self, data_dir: str | Path) -> Dataset:
        path = self._resolve_path(Path(data_dir))
        if not path.exists():
            raise FileNotFoundError(
                f"[{self.name}] Data file not found: {path}\n"
                f"Run: python scripts/fetch_data.py"
            )
        logger.info(f"Loading '{self.name}' from {path}")
        dataset = self._load(path)
        logger.info(
            f"Loaded '{self.name}': {dataset.X.shape[0]} samples, "
            f"{dataset.X.shape[1]} features, "
            f"sensitive='{dataset.sensitive_name}' "
            f"(group-1 fraction: {dataset.sensitive.mean():.2%})"
        )
        return dataset

    @abstractmethod
    def _resolve_path(self, data_dir: Path) -> Path:
        pass

    @abstractmethod
    def _load(self, path: Path) -> Dataset:
        pass


# ---------------------------------------------------------------------------
# Concrete loaders
# ---------------------------------------------------------------------------

class AdultDatasetLoader(DatasetLoader):
    name = "adult"
    description = "UCI Adult income (>50K); sensitive = gender (Female=1)"

    def _resolve_path(self, data_dir: Path) -> Path:
        return data_dir / "data_adult.csv"

    def _load(self, path: Path) -> Dataset:
        df = pd.read_csv(path, na_values="?").dropna()
        X = df.iloc[:, :-1].copy()
        X = X.drop(columns=["fnlwgt", "education"])

        X["workclass"] = np.where(X["workclass"] != "Private", "Non-private", X["workclass"])

        married = {"Married-civ-spouse", "Married-spouse-absent", "Married-AF-spouse"}
        X["marital-status"] = X["marital-status"].apply(
            lambda v: "married" if v in married
            else ("never-married" if v == "Never-married" else "other")
        )

        office  = {"Adm-clerical", "Exec-managerial"}
        heavy   = {"Craft-repair", "Farming-fishing", "Handlers-cleaners",
                   "Machine-op-inspct", "Transport-moving"}
        service = {"Other-service", "Priv-house-serv", "Protective-serv", "Tech-support"}
        X["occupation"] = X["occupation"].apply(
            lambda v: "office" if v in office
            else ("heavy-work" if v in heavy
            else ("service" if v in service else "other"))
        )

        X["race"] = np.where(X["race"] != "White", "Non-white", X["race"])
        X["native-country"] = np.where(
            X["native-country"] != "United-States", "Non-United-States", X["native-country"]
        )

        sensitive = (X["gender"] == "Female").astype(float).values
        X = X.drop(columns=["gender"])
        X = pd.get_dummies(X)
        y = (2 * (df["income"] == ">50K").astype(int) - 1).reset_index(drop=True)
        X = X.reset_index(drop=True)

        return Dataset(
            name=self.name, X=X, y=y,
            sensitive=sensitive, sensitive_name="gender",
            description=self.description,
        )


class CompasDatasetLoader(DatasetLoader):
    name = "compas"
    description = "ProPublica COMPAS recidivism; sensitive = race (African-American=1)"

    def _resolve_path(self, data_dir: Path) -> Path:
        return data_dir / "data_compas.xlsx"

    def _load(self, path: Path) -> Dataset:
        df = pd.read_excel(path, engine="openpyxl")
        X = df.iloc[:, :8].copy()
        X["race"] = X["race"].replace(
            {"Hispanic": "Other", "Asian": "Other", "Native American": "Other"}
        )
        sensitive = (X["race"] == "African-American").astype(float).values
        X = X.drop(columns=["race"])
        X = pd.get_dummies(X).reset_index(drop=True)
        y = (2 * df["score_risk"] - 1).reset_index(drop=True)

        return Dataset(
            name=self.name, X=X, y=y,
            sensitive=sensitive, sensitive_name="race",
            description=self.description,
        )


class LsacDatasetLoader(DatasetLoader):
    name = "lsac_new"
    description = "Law School Admissions (LSAC); sensitive = race (race=='1' is group 1)"

    def _resolve_path(self, data_dir: Path) -> Path:
        return data_dir / "data_lsac_new.csv"

    def _load(self, path: Path) -> Dataset:
        df = pd.read_csv(path)
        df[["fulltime", "male", "race"]] = df[["fulltime", "male", "race"]].astype(str)
        X = df.iloc[:, :-1].copy()
        sensitive = (X["race"] == "1").astype(float).values
        X = X.drop(columns=["race"])
        X = pd.get_dummies(X).reset_index(drop=True)
        y = (2 * df["pass_bar"] - 1).reset_index(drop=True)

        return Dataset(
            name=self.name, X=X, y=y,
            sensitive=sensitive, sensitive_name="race",
            description=self.description,
        )


class TcredDatasetLoader(DatasetLoader):
    name = "tcred"
    description = "Taiwanese credit default; sensitive = sex (female=1)"

    def _resolve_path(self, data_dir: Path) -> Path:
        return data_dir / "data_tcred.csv"

    def _load(self, path: Path) -> Dataset:
        df = pd.read_csv(path).iloc[:, 1:].copy()  # drop index column

        # Remove rows with unknown category codes
        df = df[
            ~df["EDUCATION"].isin([0, 4, 5, 6]) &
            ~df["MARRIAGE"].isin([0, 3])
        ].copy()

        df["SEX"]       = df["SEX"].map({1: "male", 2: "female"})
        df["EDUCATION"] = df["EDUCATION"].map({
            1: "graduate school", 2: "university",
            3: "high school",     4: "others",
        })
        df["MARRIAGE"]  = df["MARRIAGE"].map({1: "married", 2: "single", 3: "others"})

        y = (2 * df["default"].astype(float) - 1).reset_index(drop=True)
        X = df.drop(columns=["default"]).reset_index(drop=True)
        sensitive = (X["SEX"] == "female").astype(float).values
        X = X.drop(columns=["SEX"])
        X = pd.get_dummies(X)

        return Dataset(
            name=self.name, X=X, y=y,
            sensitive=sensitive, sensitive_name="sex",
            description=self.description,
        )


class HMDADatasetLoader(DatasetLoader):
    name = "hmda"
    description = "HMDA mortgage applications; sensitive = race (White = 0, non-White = 1); target = loan originated"

    def _resolve_path(self, data_dir: Path) -> Path:
        return data_dir / "hmda.csv"

    # interest_rate is excluded: it is only set after loan origination and leaks the label.
    # loan_to_value_ratio and property_value are pre-decision but partially missing for
    # denied applications; impute with median rather than dropping those rows.
    _NUMERIC_COLS = ["loan_to_value_ratio", "property_value"]
    # Low-cardinality categorical columns safe for get_dummies
    _CATEGORICAL_COLS = ["loan_type", "loan_purpose", "occupancy_type",
                         "applicant_sex", "applicant_age", "debt_to_income_ratio"]

    def _load(self, path: Path) -> Dataset:
        df = pd.read_csv(path, low_memory=False)

        keep = [
            "derived_race", "action_taken",
            "loan_amount", "income",
        ] + self._NUMERIC_COLS + self._CATEGORICAL_COLS
        df = df[[c for c in keep if c in df.columns]].copy()

        # Drop rows with unknown race
        df = df[df["derived_race"] != "Race Not Available"].copy()

        # Convert numeric-like string columns; coerce non-parseable to NaN
        for col in self._NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].fillna(df[col].median())

        # Only drop rows missing the core non-imputable fields
        required = ["loan_amount", "income", "action_taken"]
        df = df.dropna(subset=required).copy()

        sensitive = (df["derived_race"] != "White").astype(float).values

        y = (df["action_taken"].astype(int) == 1).astype(int)
        y = (2 * y - 1).reset_index(drop=True)

        X = df.drop(columns=["action_taken", "derived_race"]).reset_index(drop=True)
        X = pd.get_dummies(X)

        return Dataset(
            name=self.name, X=X, y=y,
            sensitive=sensitive, sensitive_name="race",
            description=self.description,
        )


# ---------------------------------------------------------------------------
# Registry and public API
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, DatasetLoader] = {
    loader.name: loader
    for loader in [
        AdultDatasetLoader(),
        CompasDatasetLoader(),
        LsacDatasetLoader(),
        TcredDatasetLoader(),
        HMDADatasetLoader(),
    ]
}


def available_datasets() -> list[str]:
    """Return the names of all registered datasets."""
    return list(_REGISTRY.keys())


def load_dataset(name: str, data_dir: str | Path) -> Dataset:
    """
    Load a dataset by name from *data_dir*.

    Parameters
    ----------
    name : str
        One of the values returned by available_datasets().
    data_dir : str or Path
        Directory containing the raw data files.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {available_datasets()}"
        )
    return _REGISTRY[name].load(data_dir)
