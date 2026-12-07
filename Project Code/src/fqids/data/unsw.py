"""UNSW-NB15 loader (I11 step 1.1, S4 §4, S2 §3).

Two variants:
  "34": dhoogla V4 parquet files in ``unsw.main_dir`` (34 features, main experiments).
  "42": mrwellsdavid official-partition CSVs in ``unsw.check42_dir`` (42 features).
        The original release has the file names swapped (I6), so train is read
        from ``UNSW_NB15_testing-set.csv`` (175,341 rows) and test from
        ``UNSW_NB15_training-set.csv`` (82,332 rows).
"""
import json

import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults

FILES = {
    "34": ("UNSW_NB15_training-set.parquet", "UNSW_NB15_testing-set.parquet"),
    "42": ("UNSW_NB15_testing-set.csv", "UNSW_NB15_training-set.csv"),
}
CATEGORICAL = ["proto", "service", "state", "attack_cat"]


def _read(path):
    """Read one UNSW file (parquet or CSV) into a DataFrame."""
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _tidy(df):
    """Categoricals to str, drop ``id``, rename attack_cat→family and label→y."""
    df = df.drop(columns=["id"], errors="ignore")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df.rename(columns={"attack_cat": "family", "label": "y"}).reset_index(drop=True)


def load_unsw(variant):
    """Return ``(train, test)`` DataFrames for UNSW variant ``"34"`` or ``"42"``."""
    if variant not in FILES:
        raise ValueError(f"variant must be '34' or '42', got {variant!r}")
    cfg = load_defaults()["unsw"]
    folder = PROJECT_ROOT / (cfg["main_dir"] if variant == "34" else cfg["check42_dir"])
    train_name, test_name = FILES[variant]
    return _tidy(_read(folder / train_name)), _tidy(_read(folder / test_name))


def dedup_unsw(train, test):
    """Remove duplicate train rows and train rows that also appear in test (S4 §4).

    1. ``train.drop_duplicates()`` over all columns.
    2. Drop train rows equal (all columns) to any row of ``test.drop_duplicates()``.
    3. ``test`` is returned unchanged.
    Returns ``(train_clean, test, log)``; ``log`` holds the counts before and after.
    """
    step1 = train.drop_duplicates()
    test_unique = test.drop_duplicates()
    merged = step1.merge(test_unique, how="left", on=list(step1.columns), indicator=True)
    clean = merged.loc[merged["_merge"] == "left_only"].drop(columns="_merge").reset_index(drop=True)
    log = {
        "train_raw": len(train),
        "train_exact_duplicates": len(train) - len(step1),
        "train_after_dedup": len(step1),
        "train_rows_in_test_removed": len(step1) - len(clean),
        "train_final": len(clean),
        "train_final_y": {int(k): int(v) for k, v in clean["y"].value_counts().sort_index().items()},
        "test_rows": len(test),
        "test_exact_duplicates": len(test) - len(test_unique),
    }
    return clean, test, log


def main():
    """Dedup both UNSW variants; write data/interim/unsw{34,42}_{train,test}.parquet and the log."""
    paths = load_defaults()["paths"]
    interim, results = PROJECT_ROOT / paths["interim"], PROJECT_ROOT / paths["results"]
    interim.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    full_log = {}
    for variant in ("34", "42"):
        train, test, log = dedup_unsw(*load_unsw(variant))
        train.to_parquet(interim / f"unsw{variant}_train.parquet", index=False)
        test.to_parquet(interim / f"unsw{variant}_test.parquet", index=False)
        full_log[f"unsw{variant}"] = log
        print(variant, log)
    (results / "data_log_unsw.json").write_text(json.dumps(full_log, indent=2) + "\n")


if __name__ == "__main__":
    main()
