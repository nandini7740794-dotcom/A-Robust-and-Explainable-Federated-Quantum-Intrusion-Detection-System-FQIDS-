"""Tests for make_jobs.py and job_queue.py (I11 step 9.6)."""
import sys

import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from job_queue import command, is_done, order_blocks, pending, run_queue, running_keys  # noqa: E402
from make_jobs import build_jobs  # noqa: E402

CFG = load_defaults()


def test_block_counts():
    """Main = 2 datasets × 10 seeds; ablations = 6 × 2 × 10; MIA shadows = 7 targets × 8 × 2 = 112 (manuscript 5.4)."""
    df = build_jobs(CFG)
    n = df.groupby("block").size()
    assert n[1] == 20 and n[3] == 120 and n[11] == 112 and n[12] == 10
    assert n[4] == 5 * 2 * 5 and n[5] == 5 * 2 * 5  # main has no DP, so all five ε are DP-grid jobs
    assert n[16] == 2 * (5 + 3 + 2) * 5  # MLP columns of Tables 11–12
    assert df["job_id"].is_unique


def test_command_and_done(tmp_path):
    """The command carries every --set; a run folder with metrics.json marks the job done."""
    row = {"job_id": 0, "exp": "abl-nodp", "dataset": "unsw", "seed": 3, "sets": "run.epsilon=null;run.qkd=false",
           "requires": ""}
    cmd = command(row)
    assert cmd[-4:] == ["--set", "run.epsilon=null", "--set", "run.qkd=false"] and "--seed" in cmd
    assert not is_done(tmp_path, row)
    d = tmp_path / "abl-nodp_unsw_3_20261116-000000"
    d.mkdir()
    (d / "metrics.json").write_text("{}")
    assert is_done(tmp_path, row)


def test_pending_skips_done_and_unsupported(tmp_path):
    """pending() drops finished jobs and jobs that need a missing runner feature."""
    df = pd.DataFrame([{"job_id": 0, "exp": "a", "dataset": "unsw", "seed": 0, "sets": "", "requires": ""},
                       {"job_id": 1, "exp": "b", "dataset": "unsw", "seed": 0, "sets": "", "requires": "x"},
                       {"job_id": 2, "exp": "c", "dataset": "unsw", "seed": 0, "sets": "", "requires": ""}])
    d = tmp_path / "c_unsw_0_20261116-000000"
    d.mkdir()
    (d / "metrics.json").write_text("{}")
    assert list(pending(df, tmp_path)["job_id"]) == [0]


def test_running_jobs_are_skipped(tmp_path):
    """A job with a live run_experiment.py process is not started again."""
    ps = ["/x/python /x/scripts/run_experiment.py --exp a --dataset unsw --seed 0 --set run.qkd=false", "bash"]
    keys = running_keys(ps)
    assert keys == {("a", "unsw", "0")}
    df = pd.DataFrame([{"job_id": 0, "exp": "a", "dataset": "unsw", "seed": 0, "sets": "", "requires": ""},
                       {"job_id": 1, "exp": "a", "dataset": "unsw", "seed": 1, "sets": "", "requires": ""}])
    assert list(pending(df, tmp_path, keys)["job_id"]) == [1]


def test_order_blocks():
    """Listed blocks come first in the given order; the rest keep their original order."""
    df = pd.DataFrame({"job_id": range(6), "block": [5, 8, 8, 11, 12, 6]})
    assert list(order_blocks(df, [11, 12, 5])["job_id"]) == [3, 4, 0, 1, 2, 5]


def _rows(n):
    return pd.DataFrame([{"job_id": i, "exp": "x", "dataset": "unsw", "seed": i, "sets": "", "requires": ""}
                         for i in range(n)])


def test_run_queue_counts_external_and_skips(monkeypatch, tmp_path):
    """External live jobs use up slots; rows running elsewhere or finished meanwhile are not started."""
    started = []

    class P:
        def __init__(self, cmd, **kw):
            started.append(cmd[cmd.index("--seed") + 1])
            self.returncode = 0

        def poll(self):
            return 0
    monkeypatch.setattr("job_queue.subprocess.Popen", P)
    monkeypatch.setattr("job_queue.PROJECT_ROOT", tmp_path)
    d = tmp_path / "x_unsw_2_20261118-000000"
    d.mkdir()
    (d / "metrics.json").write_text("{}")
    calls = []

    def live():
        calls.append(len(started))
        return {("x", "unsw", "1"), ("other", "unsw", "9")}
    assert run_queue(_rows(4), 3, tmp_path, live=live, poll=0) == 0
    assert started == ["0", "3"]  # 1 is running elsewhere, 2 is finished
    assert calls[0] == 0


def test_run_queue_memory_guard(monkeypatch, tmp_path):
    """With too little free memory no job starts until memory is available again."""
    started, mem = [], iter([1.0, 1.0, 50.0, 50.0, 50.0])

    class P:
        def __init__(self, cmd, **kw):
            started.append(cmd[cmd.index("--seed") + 1])
            self.returncode = 0

        def poll(self):
            return 0
    monkeypatch.setattr("job_queue.subprocess.Popen", P)
    monkeypatch.setattr("job_queue.PROJECT_ROOT", tmp_path)
    run_queue(_rows(2), 5, tmp_path, min_free_gb=6, live=set, free=lambda: next(mem), settle=0, poll=0)
    assert started == ["0", "1"]


def test_sensitivity_seeds_deferred():
    """Sensitivity seeds 0–2 stay in block 7; seeds 3–4 move to deferred block 13; no job is lost."""
    df = build_jobs(CFG)
    sens = df[df.exp.str.startswith("sens-")]
    assert set(sens[sens.block == 7].seed) == {0, 1, 2} and set(sens[sens.block == 13].seed) == {3, 4}
    assert len(sens) == 170


def test_fedavg_mlp_without_dp_block():
    """S4 §12 FedAvg-MLP without DP: 2 datasets × 10 seeds, matched MLP with ε = null."""
    df = build_jobs(CFG)
    b = df[df.block == 14]
    assert len(b) == 20 and set(b.exp) == {"fedavg-mlp-nodp"}
    assert all("run.model=mlp_matched" in s and "run.epsilon=null" in s for s in b.sets)


def test_vqc_baseline_block():
    """Block 15: VQC-style baseline, 2 datasets × 10 seeds, centralized."""
    df = build_jobs(CFG)
    b = df[df.block == 15]
    assert len(b) == 20 and set(b.exp) == {"qbase-vqc"} and all("fl=off" in s for s in b.sets)
