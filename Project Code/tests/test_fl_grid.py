"""Tests for the federated grid helpers (I11 step 9.4)."""
import json
import sys

from fqids.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from fl_grid import job_args, latest_metrics  # noqa: E402


def test_job_args():
    """Every value becomes a --set run.<key>=<value>, plus eval_test=false."""
    cmd = job_args("unsw", 0, "flgrid1-lr0.01-E5", {"lr": 0.01, "local_epochs": 5, "epsilon": "null"})
    joined = " ".join(cmd)
    assert "--exp flgrid1-lr0.01-E5" in joined and "--dataset unsw" in joined
    for s in ("run.lr=0.01", "run.local_epochs=5", "run.epsilon=null", "run.eval_test=false"):
        assert s in cmd


def test_latest_metrics(tmp_path):
    """The newest run folder's metrics.json is read."""
    cfg = {"paths": {"runs": str(tmp_path)}}
    for stamp, loss in (("20261116-010000", 0.5), ("20261116-020000", 0.4)):
        d = tmp_path / f"x_unsw_0_{stamp}"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"best_val_loss": loss}))
    assert latest_metrics(cfg, "x", "unsw", 0)["best_val_loss"] == 0.4
