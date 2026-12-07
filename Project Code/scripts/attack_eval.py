"""Adversarial robustness of the main FQIDS models (I11 Phase 13, S4 §14) → results/attacks/*.csv, results/attacks.csv.

  .venv/bin/python scripts/attack_eval.py --dataset unsw --seed 0
  .venv/bin/python scripts/attack_eval.py --merge

Per (dataset, seed in ``attack.seeds``): ``attack.n_samples`` correctly classified test rows (label-stratified),
white-box FGSM and PGD (``attack.pgd_steps`` steps of ε/4, random start, ``attack.restarts``) in the standardized
feature space for each ε in ``attack.eps``, then the validity projection. Gradient-masking checks: PGD crafted on
the parameter-matched MLP of the same seed (black-box transfer), and robust accuracy with finite shots
(``noise.shots_low`` and ``noise.shots``) instead of exact expectations.
Reported per row: survival (= robust accuracy on the attacked, originally correct rows), robust accuracy on the
test set (test accuracy × survival), malicious→benign evasion rate, ‖δ‖∞ before and after projection.
"""
import argparse
import glob
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fqids.attacks.gradient import ChainTorch, fgsm, pgd, predict_angles, project
from fqids.attacks.qgan_evasion import generate, train_evasion
from fqids.config import PROJECT_ROOT, load_defaults
from fqids.noise.zne import sample_shots
from fqids.preprocess import Chain

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from noise_eval import stratified_rows  # noqa: E402
from run_experiment import FRAMES, make_model  # noqa: E402


def load_run(cfg, exp, ds, seed):
    """(model, chain, run folder) of the newest finished run, or None."""
    runs = sorted(glob.glob(str(PROJECT_ROOT / cfg["paths"]["runs"] / f"{exp}_{ds}_{seed}_*/metrics.json")))
    if not runs:
        return None
    rd = PROJECT_ROOT / cfg["paths"]["runs"] / runs[-1].split("/")[-2]
    rcfg = yaml.safe_load((rd / "config.yaml").read_text())
    chain = Chain.load(rd / "chain.pkl")
    model = make_model(rcfg, chain.k_, np.random.default_rng(0))
    model.load_state_dict(torch.load(rd / "best.pt"))
    model.eval()
    return model, chain, rd


def outcome(p, y, thr):
    """(survival, evasion rate, n malicious) for predictions on originally correct rows."""
    pred = (p > thr).astype(int)
    mal = y == 1
    return float((pred == y).mean()), float((pred[mal] == 0).mean()) if mal.any() else float("nan"), int(mal.sum())


def shot_probs(model, ct, s, shots, rng):
    """P(attack) from a finite-shot estimate of ⟨Z₀⟩."""
    with torch.no_grad():
        z = model.expval(ct.angles(torch.as_tensor(s, dtype=torch.float64))).numpy()
    zh = sample_shots(z, shots, rng)
    return 1.0 / (1.0 + np.exp(-(model.a.item() * zh + model.c.item())))


def evaluate(cfg, ds, seed, exp="main"):
    """All attack rows for one (dataset, seed). ``exp`` other than main (the matched MLP and the Table 10 controls):
    white-box FGSM / PGD on that model only, same rows and budgets; no transfer or finite-shot rows."""
    a, thr = cfg["attack"], cfg["metrics"]["threshold"]
    model, chain, rd = load_run(cfg, exp, ds, seed)
    ct = ChainTorch(chain)
    pred = np.load(rd / "predictions.npz")
    test_acc = float((pred["y_pred"] == pred["y_true"]).mean())
    correct = np.flatnonzero(pred["y_pred"] == pred["y_true"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13]).generate_state(1)[0])
    pos = correct[stratified_rows(pred["y_true"][correct], a["n_samples"], rng)]
    test = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["interim"] / f"{FRAMES[ds][1]}.parquet")
    s0 = ct.standardized(test.iloc[pred["test_idx"][pos]])
    y = pred["y_true"][pos].astype(float)
    clean = (predict_angles(model, ct, s0) > thr).astype(int)
    assert (clean == y).all(), "selected rows must be classified correctly"
    mlp = load_run(cfg, "abl-mlp", ds, seed) if exp == "main" else None
    base = {"dataset": ds, "seed": seed, "exp": exp, "run": rd.name, "n": len(y), "clean_acc": test_acc}
    out = []
    for eps in a["eps"]:
        adv = {"fgsm": fgsm(model, ct, s0, y, eps), "pgd": pgd(model, ct, s0, y, eps, a["pgd_steps"], rng, a["restarts"])}
        if mlp is not None:
            adv["pgd_transfer_mlp"] = pgd(mlp[0], ChainTorch(mlp[1]), s0, y, eps, a["pgd_steps"], rng, a["restarts"])
        for name, s_adv in adv.items():
            s_val = project(ct, s_adv)
            surv, evas, n_mal = outcome(predict_angles(model, ct, s_val), y, thr)
            d_pre, d_post = np.abs(s_adv - s0), np.abs(s_val - s0)
            out.append({**base, "attack": name, "eps": eps, "survival": surv, "robust_acc": test_acc * surv,
                        "evasion_rate": evas, "n_malicious": n_mal, "linf_pre_max": float(d_pre.max()),
                        "linf_post_max": float(d_post.max()), "linf_post_mean": float(d_post.max(axis=1).mean())})
            if name == "pgd" and exp == "main":
                for shots in (cfg["noise"]["shots_low"], cfg["noise"]["shots"]):
                    surv, evas, _ = outcome(shot_probs(model, ct, s_val, shots, rng), y, thr)
                    c_surv, _, _ = outcome(shot_probs(model, ct, s0, shots, rng), y, thr)
                    out.append({**base, "attack": f"pgd_shots{shots}", "eps": eps, "survival": surv / c_surv,
                                "robust_acc": test_acc * surv / c_surv, "evasion_rate": evas, "n_malicious": n_mal,
                                "clean_survival_shots": c_surv})
        print(f"{ds} seed {seed} eps {eps} done", flush=True)
    return out


def evaluate_qgan(cfg, ds, seed):
    """QGAN evasion attack (E23) on the same attacked test rows as FGSM / PGD (malicious rows only)."""
    a, thr = cfg["attack"], cfg["metrics"]["threshold"]
    model, chain, rd = load_run(cfg, "main", ds, seed)
    ct = ChainTorch(chain)
    pred = np.load(rd / "predictions.npz")
    test_acc = float((pred["y_pred"] == pred["y_true"]).mean())
    correct = np.flatnonzero(pred["y_pred"] == pred["y_true"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13]).generate_state(1)[0])  # same rows as evaluate()
    pos = correct[stratified_rows(pred["y_true"][correct], a["n_samples"], rng)]
    it = PROJECT_ROOT / cfg["paths"]["interim"]
    test = pd.read_parquet(it / f"{FRAMES[ds][1]}.parquet")
    mal = pos[pred["y_true"][pos] == 1]
    s_test = ct.standardized(test.iloc[pred["test_idx"][mal]])
    # attacker's training rows: malicious train_sub rows (never test rows)
    train = test if FRAMES[ds][0] == FRAMES[ds][1] else pd.read_parquet(it / f"{FRAMES[ds][0]}.parquet")
    sub = np.load(PROJECT_ROOT / cfg["paths"]["splits"] / f"{ds}_train_sub.npy")
    sub_mal = sub[train["y"].to_numpy()[sub] == 1]
    g_rng = np.random.default_rng(np.random.SeedSequence([seed, 23]).generate_state(1)[0])
    pick = np.sort(g_rng.choice(sub_mal, size=min(a["n_samples"], len(sub_mal)), replace=False))
    s_train = ct.standardized(train.iloc[pick])
    del train, test
    eps = max(a["eps"])
    t = time.perf_counter()
    G, hist = train_evasion(model, ct, s_train, cfg["qgan_evasion"], cfg["qnn"]["init_std"], eps, g_rng)
    t_train = time.perf_counter() - t
    s_adv = generate(G, ct, s_test, g_rng)
    s_val = project(ct, s_adv)
    p_val = predict_angles(model, ct, s_val)
    evas = float((p_val <= thr).mean())
    d_post = np.abs(s_val - s_test)
    print(f"{ds} seed {seed} qgan: evasion {evas:.3f}, final loss {hist[-1]['loss']:.4f}, {t_train:.0f}s", flush=True)
    return [{"dataset": ds, "seed": seed, "run": rd.name, "n": len(mal), "clean_acc": test_acc, "attack": "qgan_evasion",
             "eps": eps, "survival": 1 - evas, "robust_acc": float("nan"), "evasion_rate": evas, "n_malicious": len(mal),
             "linf_pre_max": float(np.abs(s_adv - s_test).max()), "linf_post_max": float(d_post.max()),
             "linf_post_mean": float(d_post.max(axis=1).mean()), "gen_train_rows": len(pick),
             "gen_final_loss": hist[-1]["loss"], "gen_train_s": t_train}]


def merge(cfg):
    """results/attacks/*.csv → results/attacks.csv."""
    res = PROJECT_ROOT / cfg["paths"]["results"]
    df = pd.concat([pd.read_csv(f) for f in sorted((res / "attacks").glob("*.csv"))], ignore_index=True)
    df.to_csv(res / "attacks.csv", index=False)
    print(f"{len(df)} rows → {res / 'attacks.csv'}")


def main():
    """One (dataset, seed), or --merge."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["unsw", "cicids"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--qgan", action="store_true", help="QGAN evasion attack instead of FGSM / PGD")
    ap.add_argument("--exp", default="main", help="experiment whose runs are attacked (default main)")
    args = ap.parse_args()
    cfg = load_defaults()
    if args.merge:
        return merge(cfg)
    out = PROJECT_ROOT / cfg["paths"]["results"] / "attacks"
    out.mkdir(parents=True, exist_ok=True)
    if args.qgan:
        pd.DataFrame(evaluate_qgan(cfg, args.dataset, args.seed)).to_csv(out / f"{args.dataset}_{args.seed}_qgan.csv", index=False)
    else:
        if args.exp != "main":  # other models (Table 10): results/attacks_models/, kept out of the FQIDS merge
            out = out.parent / "attacks_models"
            out.mkdir(exist_ok=True)
        tag = "" if args.exp == "main" else f"{args.exp}_"
        pd.DataFrame(evaluate(cfg, args.dataset, args.seed, args.exp)).to_csv(out / f"{tag}{args.dataset}_{args.seed}.csv",
                                                                              index=False)


if __name__ == "__main__":
    main()
