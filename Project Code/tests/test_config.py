"""Tests for the defaults and search-space loaders (I11 step 0.4)."""
import re

import torch
import yaml

from fqids.config import (load_defaults, load_search_spaces, make_run_dir,
                          save_config, seed_all, tee_stdout, write_environment)
from fqids.paper_targets_ref import privacy_timing_ms


def test_defaults_load():
    """defaults.yaml loads with the values the plan asserts."""
    cfg = load_defaults()
    assert cfg["train_subsample"] == 20000
    assert cfg["main"]["partition"] == "iid"


def test_paper_targets_checklist():
    """paper_targets.yaml checklist aligns with defaults (verification only, not run output)."""
    cfg = load_defaults()
    assert cfg["paper_targets"]["headline"]["fqids_attack_f1"]["unsw_nb15"] == 94.1
    assert cfg["train_subsample_attack_frac"] == 0.68
    cic = cfg["cicids"]
    assert cic["protocol_test_attack_target"] == 10836
    assert cic["protocol_subsample_attack_target"] == 54180
    assert cfg["preprocess"]["pca_k_fixed"]["unsw"] == 30
    assert cfg["qkd"]["disable_rekey_for_repro"] is True
    assert cfg["baselines"]["xgb_device"] == "cuda"
    assert cfg["efficiency"]["reference_bb84_ms"] == 8.0
    assert privacy_timing_ms(cfg) == (8.0, 0.4)


def test_search_spaces_load():
    """search_spaces.yaml loads and holds the four classical models."""
    spaces = load_search_spaces()
    assert set(spaces) == {"lr", "rf", "xgb", "mlp"}


# --- step 0.5: seeding and run I/O ---------------------------------------
def test_seed_all_reproducible():
    """Reseeding gives identical torch.rand output."""
    seed_all(0)
    a = torch.rand(5)
    seed_all(0)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_make_run_dir_name(tmp_path):
    """The run folder is named exp_ds_seed_YYYYmmdd-HHMMSS and exists."""
    run_dir = make_run_dir("smoke", "unsw", 0, runs_root=tmp_path)
    assert run_dir.is_dir()
    assert re.fullmatch(r"smoke_unsw_0_\d{8}-\d{6}", run_dir.name)


def test_run_files_written(tmp_path):
    """config.yaml (with git_commit), environment.txt and stdout.log are written."""
    run_dir = make_run_dir("smoke", "unsw", 0, runs_root=tmp_path)
    save_config(run_dir, {"a": 1})
    write_environment(run_dir)
    tee = tee_stdout(run_dir)
    print("hello-tee")
    tee.close()
    for name in ("config.yaml", "environment.txt", "stdout.log"):
        assert (run_dir / name).is_file()
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert "git_commit" in cfg and cfg["a"] == 1
    assert re.fullmatch(r"[0-9a-f]{40}", cfg["git_commit"])
    env = (run_dir / "environment.txt").read_text()
    for key in ("python:", "cpu_model:", "cpu_cores:", "ram:", "gpu:", "uv pip freeze:"):
        assert key in env
    assert "torch==" in env
    assert "hello-tee" in (run_dir / "stdout.log").read_text()
