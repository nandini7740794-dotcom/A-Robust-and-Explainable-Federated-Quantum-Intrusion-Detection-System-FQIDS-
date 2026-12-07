"""Table 1: dataset counts per stage (I11 step 2.2, S4 §4).

Output ``results/table1.csv`` in long format with columns
``dataset, stage, kind, name, value``. ``kind`` is one of
  rows      - number of rows in the stage
  features  - number of feature columns (``feature_columns``)
  class     - rows per binary label (name = 0 / 1)
  family    - rows per attack family
  note      - dataset-level facts (duplicate counts, benign shares, raw totals)
"""
import json

import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.data.cicids import normalise_family, read_raw
from fqids.data.columns import feature_columns
from fqids.data.unsw import dedup_unsw, load_unsw
from fqids.splits import build_splits

UNSW_RAW4_DIR = "data/raw/unsw-nb15-raw4-mrwellsdavid"  # the 4 raw UNSW files (I6, Q-o)
UNSW_RAW_TOTAL_S4 = 2540044                              # figure stated in S4 §4 (Q-o)
STAGES = ("pool", "val", "train_sub", "unused", "test")


def stage_rows(dataset, stage, frame, n_features):
    """Rows / features / class / family records for one stage (``frame`` has y and family)."""
    recs = [(dataset, stage, "rows", "", len(frame)), (dataset, stage, "features", "", n_features)]
    recs += [(dataset, stage, "class", str(k), int(v)) for k, v in frame["y"].value_counts().sort_index().items()]
    recs += [(dataset, stage, "family", k, int(v)) for k, v in frame["family"].value_counts().items()]
    return recs


def note(dataset, name, value):
    """One dataset-level note record."""
    return (dataset, "-", "note", name, value)


def unsw_records(variant, ds):
    """Raw, cleaned and split stages plus duplicate counts for one UNSW variant."""
    train, test = load_unsw(variant)
    clean, _, log = dedup_unsw(train, test)
    k = len(feature_columns(train))
    recs = stage_rows(ds, "raw", train, k) + stage_rows(ds, "cleaned", clean, k)
    splits = build_splits(ds)
    for stage in STAGES:
        frame = test if stage == "test" else clean
        recs += stage_rows(ds, stage, frame.iloc[splits[stage]], k)
    for key in ("train_exact_duplicates", "train_rows_in_test_removed", "test_exact_duplicates"):
        recs.append(note(ds, key, log[key]))
    return recs


def unsw_raw_total():
    """Rows and label counts of the 4 raw UNSW-NB15 CSVs (no header; label is the last column)."""
    files = sorted((PROJECT_ROOT / UNSW_RAW4_DIR).glob("UNSW-NB15_[1-4].csv"))
    labels = pd.concat(pd.read_csv(f, header=None, usecols=[48], encoding="latin-1")[48] for f in files)
    counts = labels.value_counts()
    return [note("unsw", "raw4_total_measured", int(len(labels))),
            note("unsw", "raw4_total_S4", UNSW_RAW_TOTAL_S4),
            note("unsw", "raw4_normal", int(counts[0])), note("unsw", "raw4_attack", int(counts[1]))]


def cicids_records(cfg):
    """Raw, cleaned, subsample, split and day-split stages for CICIDS2017."""
    raw = read_raw(PROJECT_ROOT / cfg["cicids"]["dir"])
    raw_dups = int(raw.drop(columns="day").duplicated().sum())
    raw["family"] = raw["family"].map(normalise_family)
    raw["y"] = (raw["family"] != "BENIGN").astype("int64")
    recs = stage_rows("cicids", "raw", raw, len(feature_columns(raw)))
    raw_share = float((raw["y"] == 0).mean())
    del raw
    clean = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / "cicids_clean.parquet")
    clog = json.loads((PROJECT_ROOT / cfg["paths"]["results"] / "data_log_cicids.json").read_text())
    k = len(feature_columns(clean))
    recs += stage_rows("cicids", "cleaned", clean, k)
    sub = np.load(PROJECT_ROOT / cfg["paths"]["splits"] / "cicids_subsample_idx.npy")
    recs += stage_rows("cicids", "subsample", clean.iloc[sub], k)
    splits = build_splits("cicids")
    for stage in STAGES + ("outside",):
        recs += stage_rows("cicids", stage, clean.iloc[splits[stage]], k)
    day = build_splits("cicids_day")
    recs += stage_rows("cicids_day", "day-train", clean.iloc[day["pool"]], k)
    recs += stage_rows("cicids_day", "day-test", clean.iloc[day["test"]], k)
    recs += [note("cicids", "raw_exact_duplicates", raw_dups),
             note("cicids", "rows_with_inf", clog["rows_with_inf"]),
             note("cicids", "after_inf_nan_drop", clog["after_inf_nan_drop"]),
             note("cicids", "duplicates_removed_after_cleaning", clog["duplicates_removed"]),
             note("cicids", "benign_share_raw", round(raw_share, 4)),
             note("cicids", "benign_share_cleaned", round(float((clean["y"] == 0).mean()), 4))]
    return recs


def build_table1():
    """Return Table 1 as a long DataFrame."""
    cfg = load_defaults()
    recs = unsw_records("34", "unsw") + unsw_records("42", "unsw42") + unsw_raw_total()
    recs += cicids_records(cfg)
    # dtype=object keeps counts as integers (the two benign shares are the only floats)
    return pd.DataFrame(recs, columns=["dataset", "stage", "kind", "name", "value"], dtype=object)


def main():
    """Write results/table1.csv."""
    out = PROJECT_ROOT / load_defaults()["paths"]["results"] / "table1.csv"
    table = build_table1()
    table.to_csv(out, index=False)
    print(table[table["kind"].isin(["rows", "features", "note"])].to_string(index=False))


if __name__ == "__main__":
    main()
