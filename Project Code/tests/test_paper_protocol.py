"""Paper protocol checks (Table 2 data rules, QNN geometry, split manifest)."""
import json

import numpy as np
import pytest

from fqids.config import PROJECT_ROOT, load_defaults
from fqids.models.mlp import matched_mlp
from fqids.models.qnn import QNN
from fqids.paper_protocol import verify_matched_mlp_table10, verify_protocol, verify_qnn_geometry
from fqids.splits import npy_sha256


def test_protocol_config_and_geometry():
    errs = verify_qnn_geometry(load_defaults()) + verify_matched_mlp_table10(load_defaults())
    assert not errs, errs


def test_paper_qnn_depth_and_p():
    ms = load_defaults()["paper_targets"]["circuit"]
    for k, ds in ((30, "unsw_nb15"), (16, "cicids2017")):
        m = QNN(k, rng=np.random.default_rng(0))
        assert m.n_params() == ms["trainable_parameters_P"][ds]
        assert m.depth() == ms["depth"][ds]


def test_cicids_mlp_override():
    m = matched_mlp(16, QNN(16, rng=np.random.default_rng(0)).n_params())
    assert m["hidden"] == (5, 2)
    assert m["n_params"] == 100


def test_manifest_matches_rebuild():
    cfg = load_defaults()
    errs = [e for e in verify_protocol(cfg) if "SHA-256" in e or "manifest" in e or "bytes differ" in e]
    assert not errs, errs


def test_subsample_idx_in_manifest():
    cfg = load_defaults()
    manifest = json.loads((PROJECT_ROOT / cfg["paths"]["splits"] / "manifest.json").read_text())
    sub = np.load(PROJECT_ROOT / cfg["paths"]["splits"] / "cicids_subsample_idx.npy")
    assert manifest["cicids_subsample_idx.npy"]["sha256"] == npy_sha256(sub)
    assert len(sub) == cfg["cicids"]["subsample_rows_target"]