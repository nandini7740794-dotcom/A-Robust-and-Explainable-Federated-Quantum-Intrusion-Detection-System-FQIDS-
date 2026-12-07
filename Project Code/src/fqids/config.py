"""Configuration loading for FQIDS.

``configs/defaults.yaml`` holds all training settings (paper Table 2 protocol, always on).
``configs/paper_targets.yaml`` lists published headline numbers used only by
``verify_paper_protocol.py --check-headline`` to compare against measured ``runs/``.
"""
import datetime as _dt
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _load_yaml(path):
    """Read one YAML file and return its contents as a dict."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_defaults():
    """Return defaults plus ``paper_targets`` (verification checklist, not run output)."""
    base = _load_yaml(CONFIG_DIR / "defaults.yaml")
    pt_path = CONFIG_DIR / "paper_targets.yaml"
    if not pt_path.is_file():
        raise FileNotFoundError("configs/paper_targets.yaml is required for headline verification")
    base["paper_targets"] = _load_yaml(pt_path)
    return base


def load_paper_targets(cfg=None):
    """Published headline numbers for ``verify_paper_protocol --check-headline``."""
    cfg = cfg or load_defaults()
    return cfg["paper_targets"]


def load_search_spaces():
    """Return the classical-model search spaces from ``configs/search_spaces.yaml``."""
    return _load_yaml(CONFIG_DIR / "search_spaces.yaml")


# ---------------------------------------------------------------------------
# Seeding and run I/O (I11 step 0.5)
# ---------------------------------------------------------------------------
def seed_all(seed):
    """Seed Python ``random``, NumPy and torch, and turn on deterministic torch algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_run_dir(exp, ds, seed, runs_root=None):
    """Create and return ``runs/{exp}_{ds}_{seed}_{YYYYmmdd-HHMMSS}/``."""
    if runs_root is None:
        runs_root = PROJECT_ROOT / load_defaults()["paths"]["runs"]
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(runs_root) / f"{exp}_{ds}_{seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def git_commit():
    """Return COMMIT file hash, git HEAD, or ``unknown``."""
    released = PROJECT_ROOT / "COMMIT"
    if released.is_file():
        return released.read_text().strip()
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_config(run_dir, cfg):
    """Write ``cfg`` plus ``git_commit`` to ``run_dir/config.yaml``."""
    data = dict(cfg)
    data["git_commit"] = git_commit()
    path = Path(run_dir) / "config.yaml"
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    return path


def _run_text(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _proc_field(path, key):
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.split(":")[0].strip() == key:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def write_environment(run_dir):
    """Write Python version, ``uv pip freeze``, CPU model, cores, RAM and GPU to environment.txt."""
    freeze = _run_text(["uv", "pip", "freeze", "--python", sys.executable])
    gpu = _run_text(["nvidia-smi"])
    lines = [
        f"python: {sys.version}",
        f"platform: {platform.platform()}",
        f"cpu_model: {_proc_field('/proc/cpuinfo', 'model name')}",
        f"cpu_cores: {os.cpu_count()}",
        f"ram: {_proc_field('/proc/meminfo', 'MemTotal')}",
        "gpu:",
        gpu if gpu else "unavailable",
        "",
        "uv pip freeze:",
        freeze if freeze is not None else "unavailable",
    ]
    path = Path(run_dir) / "environment.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def close(self):
        if sys.stdout is self:
            sys.stdout = self.stream
        self.log.close()


def tee_stdout(run_dir):
    """Copy stdout to ``run_dir/stdout.log``."""
    log = open(Path(run_dir) / "stdout.log", "a", encoding="utf-8")
    tee = _Tee(sys.stdout, log)
    sys.stdout = tee
    return tee