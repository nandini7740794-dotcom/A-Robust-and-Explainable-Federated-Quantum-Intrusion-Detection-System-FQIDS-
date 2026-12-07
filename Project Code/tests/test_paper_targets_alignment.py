"""defaults.yaml matches paper_targets verification checklist (not run output)."""
from fqids.config import load_defaults, load_paper_targets


def test_protocol_loaded_with_defaults():
    cfg = load_defaults()
    ms = cfg["paper_targets"]
    assert ms["headline"]["fqids_attack_f1"]["unsw_nb15"] == 94.1
    assert ms["headline"]["fqids_attack_f1"]["cicids2017"] == 97.7
    assert ms["class_balance"]["cicids2017_test"]["attack_flows"] == 10836
    assert ms["experimental_design"]["held_out_family_seeds"] == 10
    assert load_paper_targets() is ms
    dp_ms = ms["dp_clip_bound_table_2"]
    dp_cfg = cfg["dp"]["clip_bound"]
    assert dp_cfg["unsw"] == dp_ms["unsw"]
    assert dp_cfg["cicids"] == dp_ms["cicids"]
    assert cfg["zeroday"]["seeds"] == cfg["seeds"]["main"]


def test_fig14_cicids_features_in_targets():
    rows = load_paper_targets()["figures"]["fig14_shap"]["CICIDS2017"]
    features = [r["feature"] for r in sorted(rows, key=lambda x: x["rank"])]
    assert features == [
        "Destination Port", "Flow IAT Mean", "Fwd Packet Length Max", "Packet Length Variance",
        "Init_Win_bytes_forward", "Average Packet Size", "Bwd Packet Length Mean", "Flow Duration",
        "Fwd IAT Total", "Flow Bytes/s",
    ]