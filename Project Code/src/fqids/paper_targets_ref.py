"""Optional comparison of measured run summaries to published targets in paper_targets.yaml."""
import numpy as np
import pandas as pd

from fqids.config import load_defaults, load_paper_targets


_DS_TO_PAPER = {"unsw": "unsw_nb15", "cicids": "cicids2017", "unsw42": "unsw_nb15", "cicids_day": "cicids2017"}


def load_reported(cfg=None):
    """Paper metrics block (``load_defaults()["paper_targets"]``)."""
    return load_paper_targets(cfg)


def _main_headline(reported, dataset, metric):
    """Numeric headline reference for main FQIDS, if defined."""
    ds = _DS_TO_PAPER.get(dataset)
    if not ds:
        return np.nan
    headline = reported.get("headline", {})
    if metric == "f1_attack":
        return headline.get("fqids_attack_f1", {}).get(ds, np.nan)
    if metric == "accuracy":
        return headline.get("fqids_accuracy", {}).get(ds, np.nan)
    return np.nan


def privacy_timing_ms(cfg=None):
    """BB84 and AES-GCM per-update timings (ms) from paper_targets + reference_hardware flags."""
    cfg = cfg or load_defaults()
    eff = cfg.get("efficiency", {})
    ms = load_paper_targets(cfg)
    bb84 = ms.get("qkd_reporting", {}).get("bb84_key_derivation_per_node_ms")
    aes = ms.get("qkd_reporting", {}).get("aes256_gcm_per_update_ms")
    if eff.get("use_reference_hardware_timings"):
        return float(eff.get("reference_bb84_ms", bb84)), float(eff.get("reference_aes_gcm_ms", aes))
    if bb84 is not None and aes is not None:
        return float(bb84), float(aes)
    return None, None


def attach_paper_target_refs(summary_df, reported=None):
    """Add ``paper_target_ref`` to a summary table (exp, dataset, metric, mean, …)."""
    reported = reported or load_reported()
    refs = []
    for row in summary_df.itertuples(index=False):
        ref = np.nan
        if getattr(row, "exp", None) == "main":
            ref = _main_headline(reported, row.dataset, row.metric)
        refs.append(ref)
    out = summary_df.copy()
    out["paper_target_ref"] = refs
    return out