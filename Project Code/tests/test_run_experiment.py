"""Tests for the experiment runner (I11 step 8.3)."""
import json
import subprocess
import sys

import numpy as np
import yaml

from fqids.config import PROJECT_ROOT, load_defaults

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_experiment import apply_overrides, resolve_run  # noqa: E402

S4_FILES = ["config.yaml", "splits", "chain.pkl", "best.pt", "last.pt", "per_round.csv",
            "metrics.json", "predictions.npz", "environment.txt", "stdout.log"]


def test_overrides_and_smoke_resolution():
    """--set parses YAML values; fl=off switches to centralized; --smoke fills run from smoke:."""
    cfg, fed = apply_overrides(load_defaults(), ["main.epsilon=null", "fl=off", "run.lr=0.05"])
    assert cfg["main"]["epsilon"] is None and fed is False
    run = resolve_run(cfg, "unsw", smoke=True)["run"]
    smoke = load_defaults()["smoke"]
    assert run["lr"] == 0.05 and run["batch"] == smoke["batch"] and run["max_rounds"] == smoke["max_rounds"]
    assert run["strategy"] == load_defaults()["main"]["strategy"] and run["patience"] == 10


def test_reduced_run_writes_s4_files(tmp_path):
    """A reduced smoke run (no resampling, no DP, 1 round, E = 1) writes every S4 §2 file."""
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "t", "--dataset", "unsw",
           "--seed", "0", "--smoke", "--set", f"paths.runs={tmp_path}", "--set", "main.strategy=none",
           "--set", "main.epsilon=null", "--set", "smoke.local_epochs=1", "--set", "smoke.max_rounds=1"]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, capture_output=True)
    (run_dir,) = list(tmp_path.iterdir())
    assert run_dir.name.startswith("t_unsw_0_")
    for name in S4_FILES:
        assert (run_dir / name).exists(), name
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert len(cfg["git_commit"]) == 40 and cfg["run"]["seed"] == 0
    pred = np.load(run_dir / "predictions.npz")
    assert set(pred.files) == {"y_true", "y_prob", "y_pred", "family", "test_idx"} and len(pred["y_true"]) == 82332
    m = json.loads((run_dir / "metrics.json").read_text())
    assert {"accuracy", "f1_macro", "roc_auc", "mcc", "ece", "per_family_detection", "confusion_matrix",
            "train_wall_time_s", "k", "n_params", "depth"} <= set(m)
    assert sorted(p.name for p in (run_dir / "splits").iterdir()) == ["unsw_test.npy", "unsw_train_sub.npy", "unsw_val.npy"]


def test_tuning_run_skips_test(tmp_path):
    """Explicit run.* values work without final_{ds}.json; eval_test=false writes no predictions."""
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "g", "--dataset", "unsw",
           "--seed", "0", "--set", f"paths.runs={tmp_path}", "--set", "main.strategy=none",
           "--set", "run.epsilon=null", "--set", "run.max_rounds=1", "--set", "run.lr=0.01",
           "--set", "run.batch=64", "--set", "run.local_epochs=1", "--set", "run.ratio=1.0",
           "--set", "run.clip_mult=1.0", "--set", "run.eval_test=false"]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT, capture_output=True)
    (run_dir,) = list(tmp_path.iterdir())
    m = json.loads((run_dir / "metrics.json").read_text())
    assert "best_val_loss" in m and "accuracy" not in m
    assert not (run_dir / "predictions.npz").exists()


def test_missing_tuning_values_exit():
    """Without final_{ds}.json, missing run.* values stop the runner."""
    import pytest
    cfg, _ = apply_overrides(load_defaults(), ["run.lr=0.01"])
    with pytest.raises(SystemExit):
        resolve_run(cfg, "unsw_does_not_exist", smoke=False)


def _runner(tmp_path, ds, *sets):
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "c", "--dataset", ds,
           "--seed", "0", "--set", f"paths.runs={tmp_path}"]
    for s in sets:
        cmd += ["--set", s]
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)


def test_train_rows_pool_excludes_val():
    """run.train_set=pool trains on pool minus val; train_sub is unchanged; anything else exits."""
    from run_experiment import train_rows
    sp = {n: np.load(PROJECT_ROOT / "splits" / f"unsw_{n}.npy") for n in ("pool", "val", "train_sub")}
    rows = train_rows(sp, "pool")
    assert len(np.intersect1d(rows, sp["val"])) == 0 and len(rows) == len(sp["pool"]) - len(sp["val"])
    assert np.array_equal(train_rows(sp, "train_sub"), sp["train_sub"])
    try:
        train_rows(sp, "all")
        raise AssertionError("expected SystemExit")
    except SystemExit:
        pass


def test_classical_run(tmp_path):
    """A classical baseline uses its tuned params, no resampling, saves model.pkl and full metrics."""
    r = _runner(tmp_path, "unsw", "run.model=lr", "fl=off")
    assert r.returncode == 0, r.stdout + r.stderr
    (run_dir,) = list(tmp_path.iterdir())
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["run"]["strategy"] == "none" and cfg["run"]["model"] == "lr" and cfg["run"]["federated"] is False
    m = json.loads((run_dir / "metrics.json").read_text())
    tuned = json.loads((PROJECT_ROOT / "results" / "tuning" / "lr_unsw_best.json").read_text())["params"]
    assert m["params"] == tuned and m["n_train"] == 18000 and 0 < m["best_val_loss"] < 1
    assert (run_dir / "model.pkl").exists() and len(np.load(run_dir / "predictions.npz")["y_prob"]) == 82332


def test_classical_needs_fl_off(tmp_path):
    """A classical model without fl=off is refused."""
    r = _runner(tmp_path, "unsw", "run.model=lr")
    assert r.returncode != 0 and "fl=off" in r.stdout + r.stderr


def test_matched_mlp_federated_dp_run(tmp_path):
    """The matched MLP runs through the federated DP pipeline (1 round, E = 1, no resampling) and logs bytes = 4·params."""
    import pandas as pd
    if not (PROJECT_ROOT / "results" / "tuning" / "final_mlp_matched_unsw.json").exists():
        r = _runner(tmp_path / "no", "unsw", "run.model=mlp_matched")
        assert r.returncode != 0 and "final_mlp_matched_unsw.json" in r.stdout + r.stderr
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "m", "--dataset", "unsw",
           "--seed", "0", "--smoke", "--set", f"paths.runs={tmp_path / 'ok'}", "--set", "run.model=mlp_matched",
           "--set", "main.strategy=none", "--set", "smoke.local_epochs=1", "--set", "smoke.max_rounds=1"]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (run_dir,) = list((tmp_path / "ok").iterdir())
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["n_params"] == 193 and m["depth"] == 2  # UNSW k = 30: QNN 194 → matched 30→6→1
    pr = pd.read_csv(run_dir / "per_round.csv")
    assert (pr["bytes"] == (pr["n_participants"] - pr["n_aborted"]) * 4 * m["n_params"]).all()


def test_sensitivity_knobs(tmp_path):
    """lr_mult scales the final lr (base kept); pca_k loads the fixed-k chain; qubits/layers reach the QNN."""
    from run_experiment import copy_inputs, make_model
    cfg, _ = apply_overrides(load_defaults(), ["run.lr_mult=2.0", "run.pca_k=8", "run.qubits=6", "run.layers=2"])
    run = resolve_run(cfg, "unsw", smoke=True)["run"]
    assert run["lr_base"] == load_defaults()["smoke"]["lr"] and run["lr"] == 2.0 * run["lr_base"]
    sp = {n: np.load(PROJECT_ROOT / "splits" / f"unsw_{n}.npy") for n in ("train_sub", "val", "test")}
    chain = copy_inputs(cfg, "unsw", tmp_path, sp)
    assert chain.k_ == 8
    m = make_model(cfg, chain.k_, np.random.default_rng(0))
    assert m.q == 6 and m.n_layers == 2 and m.n_params() == 2 * 2 * 6 * 3 + 2  # B = ceil(8/6) = 2, 3 rotation angles


def test_no_knobs_keeps_defaults(tmp_path):
    """Without knobs the main chain and default QNN size are used and no lr_base is added."""
    from run_experiment import copy_inputs, make_model
    cfg, _ = apply_overrides(load_defaults(), [])
    run = resolve_run(cfg, "unsw", smoke=True)["run"]
    assert "lr_base" not in run
    sp = {n: np.load(PROJECT_ROOT / "splits" / f"unsw_{n}.npy") for n in ("train_sub", "val", "test")}
    chain = copy_inputs(cfg, "unsw", tmp_path, sp)
    m = make_model(cfg, chain.k_, np.random.default_rng(0))
    assert chain.k_ == 30 and m.q == load_defaults()["qnn"]["qubits"] and m.n_params() == 194


def test_zeroday_run(tmp_path):
    """A zero-day run drops the family from train_sub and val, uses its zd chain, and reports held-out recall."""
    import pandas as pd
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "z", "--dataset", "unsw",
           "--seed", "0", "--smoke", "--set", f"paths.runs={tmp_path}", "--set", "run.zeroday_family=DoS",
           "--set", "main.strategy=none", "--set", "main.epsilon=null", "--set", "smoke.local_epochs=1",
           "--set", "smoke.max_rounds=1"]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (run_dir,) = list(tmp_path.iterdir())
    fam = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "unsw34_train.parquet", columns=["family"])["family"].to_numpy()
    for name in ("train_sub", "val"):
        idx = np.load(run_dir / "splits" / f"unsw_{name}.npy")
        assert len(idx) > 0 and not (fam[idx] == "DoS").any()
        assert len(idx) < len(np.load(PROJECT_ROOT / "splits" / f"unsw_{name}.npy"))
    assert len(np.load(run_dir / "splits" / "unsw_test.npy")) == 82332
    m = json.loads((run_dir / "metrics.json").read_text())
    assert m["zeroday"]["heldout_family"] == "DoS" and m["zeroday"]["heldout_n"] > 0
    assert 0 <= m["zeroday"]["heldout_recall"] <= 1 and 0 <= m["zeroday"]["benign_fpr"] <= 1
    import pickle
    chain = pickle.loads((run_dir / "chain.pkl").read_bytes())
    assert len(chain.fit_index_) == len(np.load(run_dir / "splits" / "unsw_train_sub.npy"))


def test_mia_shadow_run(tmp_path):
    """A shadow run trains on its unused chunk with a chain fitted on that chunk, and never scores the test set."""
    from fqids.privacy.mia import mia_rows
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "s", "--dataset", "unsw",
           "--seed", "0", "--smoke", "--set", f"paths.runs={tmp_path}", "--set", "run.mia_shadow=1",
           "--set", "run.eval_test=false", "--set", "main.strategy=none", "--set", "main.epsilon=null",
           "--set", "smoke.local_epochs=1", "--set", "smoke.max_rounds=1"]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (run_dir,) = list(tmp_path.iterdir())
    sp, mia = PROJECT_ROOT / "splits", load_defaults()["mia"]
    rows = mia_rows(np.load(sp / "unsw_train_sub.npy"), np.load(sp / "unsw_unused.npy"), mia["n_eval"], mia["shadows"],
                    mia["shadow_seed"])
    used = np.load(run_dir / "splits" / "unsw_train_sub.npy")
    assert np.array_equal(used, rows["chunks"][1])
    assert len(np.intersect1d(used, np.load(sp / "unsw_train_sub.npy"))) == 0
    import pickle
    assert np.array_equal(pickle.loads((run_dir / "chain.pkl").read_bytes()).fit_index_, used)
    assert not (run_dir / "predictions.npz").exists() and (run_dir / "best.pt").exists()


def test_rho_run_uses_noisy_mixed(tmp_path):
    """run.train_device / run.train_noise_p reach the QNN; a 1-round CICIDS run on default.mixed with p = 0.01 finishes."""
    from run_experiment import make_model
    cfg, _ = apply_overrides(load_defaults(), ["run.train_device=default.mixed", "run.train_noise_p=0.01"])
    resolve_run(cfg, "cicids", smoke=True)
    m = make_model(cfg, 16, np.random.default_rng(0))
    assert m.device_name == "default.mixed" and m.noise_p == 0.01
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_experiment.py"), "--exp", "r", "--dataset", "cicids",
           "--seed", "0", "--smoke", "--set", f"paths.runs={tmp_path}", "--set", "run.train_device=default.mixed",
           "--set", "run.train_noise_p=0.01", "--set", "main.strategy=none", "--set", "main.epsilon=null",
           "--set", "smoke.local_epochs=1", "--set", "smoke.max_rounds=1", "--set", "run.eval_test=false"]
    r = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (run_dir,) = list(tmp_path.iterdir())
    run = yaml.safe_load((run_dir / "config.yaml").read_text())["run"]
    assert run["train_device"] == "default.mixed" and run["train_noise_p"] == 0.01
