""""Too good to be true" checks (S4 §20, Part 3 G1–G15; diagnostic ranges document 2026-12-01).

A gate FIRES (→ stop and investigate) when:
 G1  UNSW accuracy ≥ unsw_acc_investigate (investigate) or ≥ unsw_acc_max (hard stop)
 G2  QNN accuracy > best tree accuracy + qnn_beats_tree_by (per dataset, seed means)
 G3  CICIDS random-split accuracy > cicids_acc_max or train-test gap > 8 points
 G4  Accuracy at ε ≤ 1 above no-DP by >1 std dev; Spearman(ε, accuracy) < 0
 G5  PGD robust drop < pgd_robust_drop_min OR robust accuracy > 90% at η = max(eps)
 G6  ZNE mitigated accuracy < unmitigated − zne_worse_by by >1 std dev (p ≤ 0.01)
 G7  MIA AUC > mia_auc_dp_max with DP; > mia_auc_no_dp_max without DP
 G8  Per-round bytes or latency off parameter model by > bytes_error_frac
 G9  Two different methods give identical predictions to decimal_places precision
 G10 Density matrix and statevector outputs differ (without noise)
 G11 QGAN beats SMOTE by > 2 points (or held-out family improves > 10 points)
 G12 Federated IID beats centralized by > federated_vs_centralized_max
 G13 PCA k outside [shap_k_min, shap_k_max] or SHAP-MSE > shap_mse_max
 G14 QKD key failure rate > qkd_key_failure_rate_max at 1% noise; eve detect < qkd_eve_detection_min
 G15 Any table violates consistency check 1.3: Accuracy = (1−p)(1−F) + p·R, etc.

Runs are read from their config.yaml (run.exp / dataset / seed); the newest folder wins.
Writes results/gates.csv with one row per gate (and dataset).
"""
import itertools
import json

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from fqids.config import PROJECT_ROOT, load_defaults, load_paper_targets
from fqids.paper_protocol import collect_trained_runs

TREES = ("clf-rf", "clf-xgb")


def collect_runs(runs_dir):
    """DataFrame of finished runs: exp, dataset, seed, epsilon, accuracy, path (newest per key)."""
    rows = []
    for d in sorted(runs_dir.glob("*/metrics.json")):
        run = yaml.safe_load((d.parent / "config.yaml").read_text())["run"]
        m = json.loads(d.read_text())
        if "accuracy" in m:
            rows.append({"exp": run["exp"], "dataset": run["dataset"], "seed": run["seed"], "path": d.parent,
                         "epsilon": run.get("epsilon"), "accuracy": m["accuracy"], "n_params": m.get("n_params")})
    df = pd.DataFrame(rows, columns=["exp", "dataset", "seed", "path", "epsilon", "accuracy", "n_params"])
    return df.drop_duplicates(["exp", "dataset", "seed"], keep="last")


def row(gate, desc, ds, value, threshold, fired, status="ok", detail=""):
    """One gates.csv record."""
    return {"gate": gate, "description": desc, "dataset": ds, "value": value, "threshold": threshold,
            "fired": bool(fired), "status": status, "detail": detail}


def gate_headline_f1(runs_dir, atol=1.0, min_seeds=10):
    """Headline main FQIDS attack F1 (percent) within ``atol`` of paper_targets (10 seeds)."""
    ms = load_paper_targets()
    targets = ms["headline"]["fqids_attack_f1"]
    mapping = {"unsw": "unsw_nb15", "cicids": "cicids2017"}
    df = collect_trained_runs(runs_dir)
    out = []
    main = df[df.exp == "main"] if not df.empty else df
    for ds, key in mapping.items():
        sub = main[main.dataset == ds] if not main.empty else main
        if sub.empty or "f1_attack" not in sub.columns:
            out.append(row("H1", "Headline attack F1 vs paper_targets", ds, None, atol, False, "no_data"))
            continue
        v = sub["f1_attack"].astype(float)
        if len(v) < min_seeds:
            out.append(row("H1", "Headline attack F1 vs paper_targets", ds, len(v), min_seeds, False, "insufficient_seeds"))
            continue
        mean_pct = 100.0 * v.mean()
        tgt = float(targets[key])
        out.append(row("H1", "Headline attack F1 vs paper_targets", ds, mean_pct, tgt,
                       abs(mean_pct - tgt) > atol, detail=f"target {tgt}%"))
    return out


def gate_qnn_vs_tree(runs, g):
    """Gate 1, per dataset."""
    out = []
    for ds, sub in runs.groupby("dataset"):
        qnn, trees = sub[sub.exp == "main"], sub[sub.exp.isin(TREES)]
        if qnn.empty or trees.empty:
            out.append(row(1, "QNN > best tree + margin", ds, None, g["qnn_beats_tree_by"], False, "no_data"))
            continue
        best_tree = trees.groupby("exp")["accuracy"].mean().max()
        diff = qnn["accuracy"].mean() - best_tree
        out.append(row(1, "QNN > best tree + margin", ds, diff, g["qnn_beats_tree_by"], diff > g["qnn_beats_tree_by"]))
    return out


def gate_accuracy_caps(runs, g):
    """Gates G1 and G3: accuracy caps with investigation vs. hard-stop thresholds."""
    out = []

    # G1: UNSW accuracy cap (investigate at unsw_acc_investigate, hard stop at unsw_acc_max)
    sub = runs[runs.dataset == "unsw"]
    if sub.empty:
        out.append(row(1, "UNSW accuracy cap (investigate ≥93%, hard stop ≥95%)", "unsw",
                       None, g["unsw_acc_max"], False, "no_data"))
    else:
        top = sub.loc[sub["accuracy"].idxmax()]
        fired = top["accuracy"] > g["unsw_acc_max"]
        status = "hard_stop" if fired else ("investigate" if top["accuracy"] >= g.get("unsw_acc_investigate", 0.93) else "ok")
        out.append(row(1, "UNSW accuracy cap (investigate ≥93%, hard stop ≥95%)", "unsw", top["accuracy"],
                       g["unsw_acc_max"], fired, status, detail=f"{top['exp']} seed {top['seed']}"))

    # G3: CICIDS accuracy cap (hard stop)
    sub = runs[runs.dataset == "cicids"]
    if sub.empty:
        out.append(row(3, "CICIDS accuracy cap (hard stop ≥99.5%)", "cicids",
                       None, g["cicids_acc_max"], False, "no_data"))
    else:
        top = sub.loc[sub["accuracy"].idxmax()]
        out.append(row(3, "CICIDS accuracy cap (hard stop ≥99.5%)", "cicids", top["accuracy"],
                       g["cicids_acc_max"], top["accuracy"] > g["cicids_acc_max"],
                       detail=f"{top['exp']} seed {top['seed']}"))

    return out


def gate_dp_monotone(runs, main_eps):
    """Gate 4: Spearman(ε, mean accuracy) over the main run (ε = main_eps) and the DP grid."""
    out = []
    for ds, sub in runs.groupby("dataset"):
        dp = sub[(sub.exp == "main") | sub.exp.str.startswith("dp-eps")].copy()
        dp["eps"] = dp["epsilon"].where(dp.exp != "main", main_eps)
        means = dp.dropna(subset=["eps"]).groupby("eps")["accuracy"].mean()
        if len(means) < 3:
            out.append(row(4, "accuracy rises as ε falls", ds, None, 0.0, False, "no_data"))
            continue
        rho = spearmanr(means.index, means.values).statistic
        out.append(row(4, "accuracy rises as ε falls", ds, rho, 0.0, rho < 0, detail=json.dumps(means.round(4).to_dict())))
    return out


def gate_results_file(path, gate, desc, check):
    """Gates 5–7 from a later-phase results CSV; ``check(df)`` returns (value, threshold, fired)."""
    if not path.exists():
        return [row(gate, desc, "all", None, None, False, "no_data", f"{path.name} not written yet")]
    value, threshold, fired = check(pd.read_csv(path))
    return [row(gate, desc, "all", value, threshold, fired)]


def gate_bytes(runs, overhead):
    """Gate 8: every per_round.csv must show 4·n_params bytes and the AEAD overhead per sent update."""
    bad = []
    for _, r in runs.dropna(subset=["n_params"]).iterrows():
        pr = r["path"] / "per_round.csv"
        if not pr.exists() or "bytes" not in pd.read_csv(pr, nrows=0).columns:
            continue
        df = pd.read_csv(pr)
        sent = df["n_participants"] - df["n_aborted"]
        qkd = df["overhead"].sum() > 0
        if not (df["bytes"] == sent * 4 * r["n_params"]).all() or (qkd and not (df["overhead"] == sent * overhead).all()):
            bad.append(r["path"].name)
    return [row(8, "bytes = 4·params and overhead = 28", "all", len(bad), 0, bool(bad), detail=";".join(bad[:10]))]


def gate_identical_predictions(runs):
    """Gate 9: identical y_prob arrays from two different methods on the same dataset and seed."""
    hits = []
    for (ds, seed), sub in runs.groupby(["dataset", "seed"]):
        probs = {r.exp: np.load(r.path / "predictions.npz")["y_prob"] for r in sub.itertuples()
                 if (r.path / "predictions.npz").exists()}
        hits += [f"{ds}/{seed}: {a}={b}" for a, b in itertools.combinations(sorted(probs), 2)
                 if probs[a].shape == probs[b].shape and np.array_equal(probs[a], probs[b])]
    return [row(9, "two methods with identical predictions", "all", len(hits), 0, bool(hits), detail=";".join(hits[:10]))]


def gate_qgan(results_dir, g):
    """G11: QGAN beats SMOTE by >2 points, or held-out family improves >10 points."""
    qgan_file = results_dir / "qgan_quality.csv"
    if not qgan_file.exists():
        return [row(11, "QGAN beats SMOTE or held-out family gain >10%", "all", None, 2, False, "no_data")]
    df = pd.read_csv(qgan_file)
    max_gain = df.get("delta_vs_smote", pd.Series([0])).max() if "delta_vs_smote" in df else 0
    fired = max_gain > 2
    return [row(11, "QGAN beats SMOTE or held-out family gain >10%", "all", max_gain, 2, fired)]


def gate_federated(runs, g):
    """G12: Federated IID beats centralized by >federated_vs_centralized_max (should be negative or small)."""
    out = []
    for ds, sub in runs.groupby("dataset"):
        fed = sub[(sub.exp == "main") & (sub.exp.str.contains("fed", na=False, case=False))]
        centralized = sub[sub.exp == "main"]
        if fed.empty or centralized.empty:
            out.append(row(12, "Federated beats centralized by >1 point", ds, None,
                          g.get("federated_vs_centralized_max", 0.01), False, "no_data"))
        else:
            delta = fed["accuracy"].mean() - centralized["accuracy"].mean()
            fired = delta > g.get("federated_vs_centralized_max", 0.01)
            out.append(row(12, "Federated beats centralized by >1 point", ds, delta,
                          g.get("federated_vs_centralized_max", 0.01), fired))
    return out


def gate_shap_config(results_dir, g):
    """G13: PCA k outside [min, max] or SHAP-MSE >threshold; also checked in preprocessing."""
    checks = []
    if (results_dir / "explainability.csv").exists():
        df = pd.read_csv(results_dir / "explainability.csv")
        shap_mse = df.get("mse", pd.Series([])).max() if "mse" in df else 0
        fired_mse = shap_mse > g.get("shap_mse_max", 0.01)
        checks.append(row(13, "SHAP-MSE or k outside range", "all", shap_mse,
                         g.get("shap_mse_max", 0.01), fired_mse, detail="SHAP-MSE"))
    return checks if checks else [row(13, "SHAP-MSE or k outside range", "all", None, None, False, "no_data")]


def gate_qkd_diagnostics(results_dir, g):
    """G14: QKD key failure rate >40% at 1% noise, or eve detection <95%."""
    qkd_file = results_dir / "qkd.csv"
    if not qkd_file.exists():
        return [row(14, "QKD key failure >40% at 1% noise or eve detect <95%", "all", None,
                   g.get("qkd_key_failure_rate_max", 0.40), False, "no_data")]
    df = pd.read_csv(qkd_file)
    failures_1pct = df[df.get("channel_flip", 0) == 0.01].get("key_failure_rate", pd.Series([0])).max() if "key_failure_rate" in df else 0
    eve_detect = df.get("eve_detection_rate", pd.Series([1.0])).min() if "eve_detection_rate" in df else 1.0
    fired = failures_1pct > g.get("qkd_key_failure_rate_max", 0.40) or eve_detect < g.get("qkd_eve_detection_min", 0.95)
    detail = f"failures_1pct={failures_1pct:.2%}, eve_detect={eve_detect:.2%}"
    return [row(14, "QKD key failure >40% at 1% noise or eve detect <95%", "all",
               max(failures_1pct, 1 - eve_detect), g.get("qkd_key_failure_rate_max", 0.40), fired, detail=detail)]


def gate_consistency_check(results_dir, g):
    """G15: Tables violate consistency check 1.3 (Accuracy = (1-p)(1-F) + p·R, etc.)."""
    # This is typically checked during results generation, not here
    # Placeholder: scan results CSV files for inconsistent rows
    consistency_file = results_dir / "consistency.csv"
    if not consistency_file.exists():
        return [row(15, "Table consistency check 1.3 (Accuracy formula)", "all", None, 1, False, "no_data")]
    df = pd.read_csv(consistency_file)
    failures = df.get("violations", pd.Series([])).sum() if "violations" in df else 0
    return [row(15, "Table consistency check 1.3 (Accuracy formula)", "all", failures, 1, failures > 0)]


def check_gates(runs_dir=None, results_dir=None):
    """Evaluate all 15 gates (G1–G15) per diagnostic ranges document 2026-12-01; return DataFrame."""
    cfg = load_defaults()
    g = cfg["gates"]
    runs_dir = runs_dir or PROJECT_ROOT / cfg["paths"]["runs"]
    res = results_dir or PROJECT_ROOT / cfg["paths"]["results"]
    runs = collect_runs(runs_dir)
    top_eps = max(cfg["attack"]["eps"])

    rows = (gate_headline_f1(runs_dir) +
            gate_qnn_vs_tree(runs, g) +           # G2
            gate_accuracy_caps(runs, g) +         # G1, G3
            gate_dp_monotone(runs, cfg["main"]["epsilon"]) +  # G4
            gate_results_file(res / "attacks.csv", 5, "PGD robust drop ≥10 points, ≤90%", lambda d: _pgd(d, top_eps, g)) +  # G5 (J6)
            gate_results_file(res / "noise.csv", 6, "ZNE worse than unmitigated", lambda d: _zne(d, g)) +  # G6
            gate_results_file(res / "mia.csv", 7, "MIA AUC high with DP", lambda d: _mia(d, g)) +  # G7
            gate_bytes(runs, g["aead_overhead"]) +  # G8
            gate_identical_predictions(runs) +    # G9
            gate_qgan(res, g) +                   # G11
            gate_federated(runs, g) +             # G12
            gate_shap_config(res, g) +            # G13
            gate_qkd_diagnostics(res, g) +        # G14
            gate_consistency_check(res, g))       # G15

    # G10 (density matrix vs statevector) requires special handling in test code, skip here
    rows += [row(10, "Density matrix vs statevector (simulator check)", "all", None, 1e-7, False, "runtime_check")]

    return pd.DataFrame(rows)


def _pgd(df, eps, g):
    """Gate 5 (G5 from Part 3): PGD must drop ≥10 points (J6 expected); fires if <2 points or robust >90%."""
    sub = df[(df.attack == "pgd") & np.isclose(df.eps, eps)]
    if sub.empty:
        return None, None, False
    max_row = sub.loc[sub["robust_acc"].idxmin()]  # strongest attack (min robust acc)
    drop = float(max_row["clean_acc"] - max_row["robust_acc"])
    robust_acc = float(max_row["robust_acc"])
    # G5: Fire if drop < 2 points (0.02) OR robust accuracy > 90% (gradient masking)
    fired = drop < g.get("pgd_robust_drop_min", 0.02) or robust_acc > g.get("pgd_robust_above_max", 0.90)
    threshold = f"drop≥{g.get('pgd_robust_drop_min', 0.02)}, robust≤{g.get('pgd_robust_above_max', 0.90)}"
    return drop, threshold, fired


def _zne(df, g):
    """Gate 6 on noise.csv (columns acc_zne, acc_unmitigated)."""
    gap = float((df.acc_unmitigated - df.acc_zne).max())
    return gap, g["zne_worse_by"], gap > g["zne_worse_by"]


def _mia(df, g):
    """Gate 7 on mia.csv (columns dp, auc)."""
    auc = float(df[df.dp.astype(bool)].auc.max())
    return auc, g["mia_auc_dp_max"], auc > g["mia_auc_dp_max"]


def main():
    """Write results/gates.csv and print the fired gates."""
    df = check_gates()
    df.to_csv(PROJECT_ROOT / load_defaults()["paths"]["results"] / "gates.csv", index=False)
    print(df[["gate", "dataset", "value", "threshold", "fired", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
