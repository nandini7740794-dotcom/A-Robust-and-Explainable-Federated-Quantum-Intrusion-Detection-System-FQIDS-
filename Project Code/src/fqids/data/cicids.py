"""CICIDS2017 cleaning (I11 step 1.3, S4 §4, I6).

Order of operations (as in the plan):
1. read the 8 daily CSVs (latin-1), add ``day`` from the file name;
2. strip column names, rename ``Label`` → ``family``;
3. normalise the three Web Attack family names;
4. ±inf → NaN, drop rows with NaN;
5. drop the 8 constant columns listed in I6 and the copy ``Fwd Header Length.1``
   (``Destination Port`` is kept, E21);
6. drop duplicates over feature columns + family;
7. ``y`` = family != BENIGN.
"""
import json

import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.data.columns import feature_columns

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
CONSTANT_COLUMNS = [  # the 8 constant columns listed in I6
    "Bwd PSH Flags", "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk", "Bwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Bwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate", "Bwd Avg Bulk Rate",
]
DUPLICATE_COLUMN = "Fwd Header Length.1"  # exact copy of Fwd Header Length (E26)
WEB_ATTACKS = {  # substring -> normalised family name
    "Brute Force": "Web Attack - Brute Force",
    "XSS": "Web Attack - XSS",
    "Sql Injection": "Web Attack - Sql Injection",
}


def day_from_filename(name):
    """Return the weekday (Monday…Friday) that a CICIDS file name starts with."""
    day = name.split("-")[0]
    if day not in WEEKDAYS:
        raise ValueError(f"cannot parse weekday from {name!r}")
    return day


def read_raw(folder):
    """Read the 8 daily CSVs, add ``day``, strip column names and rename Label → family."""
    files = sorted(folder.glob("*.csv"))
    if len(files) != 8:
        raise ValueError(f"expected 8 CICIDS CSV files in {folder}, found {len(files)}")
    frames = []
    for path in files:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df["day"] = day_from_filename(path.name)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()
    return df.rename(columns={"Label": "family"})


def normalise_family(family):
    """Map the mis-encoded Web Attack labels to ``Web Attack - <type>``; others unchanged."""
    if "Web Attack" not in family:
        return family
    for key, name in WEB_ATTACKS.items():
        if key in family:
            return name
    raise ValueError(f"unknown Web Attack label {family!r}")


def check_constant(df, columns):
    """Raise if any of ``columns`` is missing or not constant in ``df``."""
    for col in columns:
        if df[col].nunique(dropna=False) != 1:
            raise ValueError(f"column {col!r} is not constant")


def clean(df):
    """Apply steps 3–7 to the raw frame; return ``(clean_df, log)``."""
    log = {"raw_rows": len(df)}
    df["family"] = df["family"].map(normalise_family)
    num = df.select_dtypes(include="number").columns
    is_inf = np.isinf(df[num]).any(axis=1)
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    log["rows_with_inf"] = int(is_inf.sum())
    df = df.dropna()
    log["after_inf_nan_drop"] = len(df)
    check_constant(df, CONSTANT_COLUMNS)
    if not df[DUPLICATE_COLUMN].equals(df["Fwd Header Length"]):
        raise ValueError(f"{DUPLICATE_COLUMN!r} is not an exact copy of 'Fwd Header Length'")
    df = df.drop(columns=CONSTANT_COLUMNS + [DUPLICATE_COLUMN])
    log["dropped_columns"] = CONSTANT_COLUMNS + [DUPLICATE_COLUMN]
    before = len(df)
    df = df.drop_duplicates(subset=feature_columns(df) + ["family"]).reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)
    log["after_dedup"] = len(df)
    df["y"] = (df["family"] != "BENIGN").astype("int64")
    log["n_features"] = len(feature_columns(df))
    log["family_counts"] = {k: int(v) for k, v in df["family"].value_counts().items()}
    log["y_counts"] = {int(k): int(v) for k, v in df["y"].value_counts().sort_index().items()}
    return df, log


def load_clean_cicids():
    """Read and clean CICIDS2017 from ``cicids.dir``; return ``(df, log)``."""
    folder = PROJECT_ROOT / load_defaults()["cicids"]["dir"]
    return clean(read_raw(folder))


def main():
    """Clean CICIDS2017; write data/interim/cicids_clean.parquet and results/data_log_cicids.json."""
    paths = load_defaults()["paths"]
    interim, results = PROJECT_ROOT / paths["interim"], PROJECT_ROOT / paths["results"]
    interim.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    df, log = load_clean_cicids()
    df.to_parquet(interim / "cicids_clean.parquet", index=False)
    (results / "data_log_cicids.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
