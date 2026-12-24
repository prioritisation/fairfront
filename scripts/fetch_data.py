"""
Download the five datasets used in the paper into data/ (run once after cloning).

    python scripts/fetch_data.py                 # all five
    python scripts/fetch_data.py compas hmda     # some of them
    python scripts/fetch_data.py --check         # only check the files already in data/

Each dataset comes from a public source and is prepared exactly as in the paper.
The result is compared with a fingerprint of the data the paper used, so a changed
source is reported instead of silently giving different numbers. Files that are
already in place and correct are not downloaded again.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

ADULT_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
TCRED_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
COMPAS_URL = ("https://raw.githubusercontent.com/propublica/compas-analysis/master/"
              "compas-scores-two-years.csv")
LSAC_URL = ("https://raw.githubusercontent.com/tailequy/fairness_dataset/main/"
            "Law_school/law_dataset.arff")
# All 2022 records for Rhode Island, one-year edition. The Data Browser itself now
# returns a later edition of the 2022 data, in which some records were revised.
HMDA_URL = ("https://files.ffiec.cfpb.gov/data-browser/datasets/2022/filtered-queries/"
            "one-year/f1421bee56e0c8cd40fb5cd74be91da6.csv")


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fetch_data.py)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(3)


def text_csv(source, **kwargs) -> pd.DataFrame:
    """Read a CSV with every value kept as the text in the file."""
    return pd.read_csv(source, dtype=str, keep_default_na=False, **kwargs)


# --- one function per dataset: download, prepare, return the table ---------------

def adult() -> pd.DataFrame:
    """UCI Adult: the test part followed by the training part."""
    columns = ["age", "workclass", "fnlwgt", "education", "educational-num", "marital-status",
               "occupation", "relationship", "race", "gender", "capital-gain", "capital-loss",
               "hours-per-week", "native-country", "income"]
    archive = zipfile.ZipFile(io.BytesIO(download(ADULT_URL)))

    def part(name: str, skip: int) -> pd.DataFrame:
        return text_csv(io.BytesIO(archive.read(name)), header=None, names=columns,
                        skiprows=skip, skipinitialspace=True)

    test = part("adult.test", 1)                       # its first line is a comment
    test["income"] = test["income"].str.rstrip(".")
    return pd.concat([test, part("adult.data", 0)], ignore_index=True)


def compas() -> pd.DataFrame:
    """ProPublica COMPAS: ProPublica's own filter, and rows without a charge description left out."""
    df = pd.read_csv(io.BytesIO(download(COMPAS_URL)))
    df = df[df["days_b_screening_arrest"].between(-30, 30)
            & (df["is_recid"] != -1)
            & (df["c_charge_degree"] != "O")
            & df["score_text"].isin(["Low", "Medium", "High"])
            & df["c_charge_desc"].notna()].copy()
    df["score_risk"] = (df["score_text"] != "Low").astype(int)
    return df[["sex", "age_cat", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
               "priors_count", "c_charge_degree", "score_text", "score_risk",
               "two_year_recid"]].reset_index(drop=True)


def lsac() -> pd.DataFrame:
    """LSAC law school data, from the collection of Le Quy et al. (2022)."""
    header, body = download(LSAC_URL).decode("utf-8").replace("\r", "").split("@data\n", 1)
    columns = [line.split()[1] for line in header.splitlines() if line.startswith("@attribute")]
    return text_csv(io.StringIO(body), header=None, names=columns).rename(columns={"racetxt": "race"})


def tcred() -> pd.DataFrame:
    """UCI Default of Credit Card Clients (Taiwan)."""
    archive = zipfile.ZipFile(io.BytesIO(download(TCRED_URL)))
    book = io.BytesIO(archive.read("default of credit card clients.xls"))
    df = pd.read_excel(book, header=1, engine="calamine")
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default"})
    first = ["ID", "EDUCATION", "SEX"]
    return df[first + [c for c in df.columns if c not in first]].astype(int)


def hmda() -> pd.DataFrame:
    """HMDA 2022, Rhode Island: loans originated (1) and applications denied (3)."""
    df = text_csv(io.BytesIO(download(HMDA_URL)))
    return df[df["action_taken"].isin(["1", "3"])].reset_index(drop=True)


DATASETS = {   # name: (file, function, fingerprint of the data used in the paper)
    "adult":  ("data_adult.csv", adult, "f08e2719f3f2af9f6e34616359f8d9e5dc7b6619a3451741b3700fe6e40d6e58"),
    "compas": ("data_compas.xlsx", compas, "cadb23e4fa1cdf9bdcc4e856d5e4cb01ab7d57d43ac02389a6e33f38db5db849"),
    "lsac":   ("data_lsac_new.csv", lsac, "70670f951b483f17b83b34d90de179596b46c86193ea40146eba17fb0308d6ce"),
    "tcred":  ("data_tcred.csv", tcred, "481edac594e92a8f503e02c527560a57abc3a38f21bc1b8afaa94c1b8303d445"),
    "hmda":   ("hmda.csv", hmda, "769e80712cc21e644d5acc6f5464039afaa8fa5f792adea9c3c9c4a0c8057948"),
}


def fingerprint(path: Path) -> str:
    """SHA-256 of the column names and values, independent of file format and line endings."""
    df = pd.read_excel(path, engine="openpyxl").astype(str) if path.suffix == ".xlsx" else text_csv(path)
    digest = hashlib.sha256("\x1f".join(df.columns).encode())
    for row in df.itertuples(index=False, name=None):
        digest.update(("\n" + "\x1f".join(row)).encode())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="dataset", help=f"any of: {', '.join(DATASETS)}")
    parser.add_argument("--check", action="store_true", help="only check the files in data/")
    args = parser.parse_args()
    unknown = set(args.names) - set(DATASETS)
    if unknown:
        parser.error(f"unknown dataset: {', '.join(sorted(unknown))} (choose from {', '.join(DATASETS)})")

    DATA.mkdir(exist_ok=True)
    failed = []
    for name in args.names or DATASETS:
        filename, build, expected = DATASETS[name]
        path = DATA / filename
        if path.exists() and fingerprint(path) == expected:
            print(f"{name}: in place, same data as in the paper")
            continue
        if args.check:
            print(f"{name}: {'differs from the data in the paper' if path.exists() else 'missing'}")
            failed.append(name)
            continue
        print(f"{name}: downloading ...", flush=True)
        part = path.with_name("part_" + path.name)
        try:
            df = build()
            if path.suffix == ".xlsx":
                df.to_excel(part, index=False)
            else:
                df.to_csv(part, index=False)
            if fingerprint(part) != expected:
                raise ValueError("the source no longer gives the data used in the paper; "
                                 f"the download is kept as {part.name}")
        except Exception as error:   # report it and go on with the other datasets
            print(f"{name}: FAILED: {error}")
            failed.append(name)
            continue
        part.replace(path)
        print(f"{name}: done, same data as in the paper ({len(df):,} rows)")
    if failed:
        print(f"\nNot ready: {', '.join(failed)}. See 'Datasets' in README.md for the sources.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
