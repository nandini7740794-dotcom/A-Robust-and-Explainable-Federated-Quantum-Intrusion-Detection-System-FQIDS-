"""Tests for the final-config resolution (I11 step 9.5)."""
import json
import sys

import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.resolve import resolve, write_final

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_experiment import TUNED_KEYS  # noqa: E402


def write_inputs(d, fl_batch=64):
    """Fake 9.3 / 9.4 outputs."""
    (d / "qnn_x_best.json").write_text(json.dumps({"batch": 64, "ratio": 0.5}))
    (d / "fl_best_x.json").write_text(json.dumps({"lr": 0.01, "local_epochs": 5, "clip_mult": 2.0,
                                                  "batch": fl_batch, "ratio": 0.5}))


def test_resolve_combines_sources(tmp_path):
    """main block + 9.3 batch/ratio + 9.4 lr/E/C; contains every key the runner needs."""
    write_inputs(tmp_path)
    final = json.loads(write_final("x", tmp_path).read_text())
    assert {k: final[k] for k in ("batch", "ratio", "lr", "local_epochs", "clip_mult")} == \
        {"batch": 64, "ratio": 1.0, "lr": 0.01, "local_epochs": 5, "clip_mult": 1.0}  # ratio, C: headline_defaults
    for k, v in load_defaults()["main"].items():
        assert final[k] == v
    assert set(TUNED_KEYS) <= set(final)


def test_inconsistent_inputs(tmp_path):
    """A 9.4 file run with a different batch is rejected."""
    write_inputs(tmp_path, fl_batch=32)
    with pytest.raises(ValueError):
        resolve("x", tmp_path)


def test_resolve_matched_mlp(tmp_path):
    """The matched MLP gets final_mlp_matched_{ds}.json from its own tuning files, with model = mlp_matched."""
    (tmp_path / "mlp_matched_x_best.json").write_text(json.dumps({"batch": 128, "ratio": 1.0}))
    (tmp_path / "fl_best_mlp_matched_x.json").write_text(json.dumps({"lr": 0.05, "local_epochs": 1, "clip_mult": 0.5,
                                                                    "batch": 128, "ratio": 1.0}))
    path = write_final("x", tmp_path, model="mlp_matched")
    final = json.loads(path.read_text())
    assert path.name == "final_mlp_matched_x.json" and final["model"] == "mlp_matched"
    assert (final["batch"], final["ratio"], final["lr"], final["local_epochs"], final["clip_mult"]) == (128, 1.0, 0.05, 1, 0.5)
