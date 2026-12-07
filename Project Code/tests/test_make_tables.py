"""Tests for scripts/make_tables.py on synthetic run folders (I11 Phase 17)."""
import json
import sys

import numpy as np
import yaml

from fqids.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from make_tables import collect, mcnemar_table, summary_table, vs_main_table  # noqa: E402


def _run(root, exp, ds, seed, acc, y_pred):
    d = root / f"{exp}_{ds}_{seed}_20261120-000000"
    d.mkdir()
    (d / "config.yaml").write_text(yaml.safe_dump({"run": {"exp": exp, "dataset": ds, "seed": seed}}))
    (d / "metrics.json").write_text(json.dumps({"accuracy": acc, "mcc": acc / 2}))
    y = np.array([0, 1, 0, 1, 1, 0])
    np.savez(d / "predictions.npz", y_true=y, y_pred=np.array(y_pred), test_idx=np.arange(6))


def test_tables_on_synthetic_runs(tmp_path):
    for s in range(4):
        _run(tmp_path, "main", "unsw", s, 0.80 + 0.01 * s, [0, 1, 0, 1, 1, 0])
        _run(tmp_path, "clf-rf", "unsw", s, 0.90 + 0.01 * s, [0, 1, 0, 1, 0, 0])
        _run(tmp_path, "abl-none", "unsw", s, 0.80 + 0.01 * s, [0, 1, 0, 1, 1, 0])
    _run(tmp_path, "mia-nodp-sh0", "unsw", 0, 0.5, [0] * 6)  # shadow runs are excluded
    df = collect(tmp_path)
    assert set(df.exp) == {"main", "clf-rf", "abl-none"} and len(df) == 12
    rng = np.random.default_rng(0)
    s = summary_table(df, 200, rng)
    row = s[(s.exp == "main") & (s.metric == "accuracy")].iloc[0]
    assert row["n"] == 4 and np.isclose(row["mean"], 0.815) and row["ci_lo"] <= row["mean"] <= row["ci_hi"]
    v = vs_main_table(df, 200, rng, 0.05).set_index(["exp", "metric"])
    assert np.isclose(v.loc[("clf-rf", "accuracy"), "diff"], 0.10)
    assert v.loc[("abl-none", "accuracy"), "identical"] and v.loc[("abl-none", "accuracy"), "wilcoxon_p"] == 1.0
    m = mcnemar_table(df)
    assert len(m) == 4 and (m.main_only_correct == 1).all() and (m.baseline_only_correct == 0).all()
