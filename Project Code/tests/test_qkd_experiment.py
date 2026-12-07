"""Checks on the QKD experiment output (I11 step 7.5)."""
import sys

import numpy as np
import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.privacy.qkd import bb84

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from qkd_experiment import summarize  # noqa: E402

CFG = load_defaults()


def test_csv_rows_and_columns():
    """results/qkd_experiment.csv has one row per eve_frac with the required measures."""
    df = pd.read_csv(PROJECT_ROOT / CFG["paths"]["results"] / "qkd_experiment.csv")
    assert list(df["eve_frac"]) == [0.0] + list(CFG["qkd"]["eve_fractions"])
    assert (df["sessions"] == CFG["qkd"]["sessions"]).all()
    for col in ("qber_mean", "qber_p50", "abort_rate", "sifted_rate_mean", "key_rate_mean",
                "key_time_ms_mean", "key_bytes_per_round"):
        assert col in df
    assert df["abort_rate"].is_monotonic_increasing
    assert df.loc[df["eve_frac"] == 1.0, "abort_rate"].item() >= 0.95


def test_summarize_small():
    """summarize() on 20 sessions gives consistent rates."""
    rng = np.random.default_rng(1)
    s = [bb84(1024, 0.02, 0.0, rng) for _ in range(20)]
    row = summarize(s, 0.0, 1024, 256, 10)
    assert row["abort_rate"] == row["abort_qber_rate"] + row["abort_too_short_rate"]
    assert row["key_bytes_per_round"] == 320 and 0.4 < row["sifted_rate_mean"] < 0.6
