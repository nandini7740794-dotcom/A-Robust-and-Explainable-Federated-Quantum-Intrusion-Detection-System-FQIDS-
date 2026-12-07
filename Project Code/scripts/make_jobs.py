"""Write jobs.csv from the Phase 10 list (I11 step 9.6, §10).

Columns: job_id, block, exp, dataset, seed, sets (';'-separated ``key=value`` runner
overrides), requires (runner feature still to be built, empty if the runner supports it).
The imbalance strategies (block 6) need the ratio-selection runs first: until their
metrics.json exist, only the selection runs are listed for that block (rerun this script).
Run from the project root: .venv/bin/python scripts/make_jobs.py [--out jobs.csv]
"""
import argparse
import json

import pandas as pd

from fqids.config import PROJECT_ROOT, load_defaults

DATASETS = ("unsw", "cicids")


def job(block, exp, ds, seed, sets=(), requires=""):
    """One job record."""
    return {"block": block, "exp": exp, "dataset": ds, "seed": seed, "sets": ";".join(sets), "requires": requires}


def main_and_classical(cfg):
    """Blocks 1–2: main FQIDS and classical baselines (10 seeds; plus one full-pool run, D7)."""
    out = [job(1, "main", ds, s) for ds in DATASETS for s in cfg["seeds"]["main"]]
    for m in ("lr", "rf", "xgb", "mlp"):
        out += [job(2, f"clf-{m}", ds, s, [f"run.model={m}", "fl=off"])
                for ds in DATASETS for s in cfg["seeds"]["main"]]
        out += [job(2, f"clf-{m}-fullpool", ds, cfg["seeds"]["main"][0], [f"run.model={m}", "fl=off", "run.train_set=pool"]) for ds in DATASETS]
    return out


def ablations(cfg):
    """Block 3: ablations, 10 seeds."""
    specs = [("abl-smote", ["run.strategy=smote"], ""), ("abl-none", ["run.strategy=none"], ""),
             ("abl-dp1", ["run.epsilon=1.0"], ""),  # main has no DP (manuscript Table 8); was abl-nodp
             ("abl-noqkd", ["run.qkd=false"], ""),
             ("abl-central", ["fl=off"], "")]
    out = [job(3, e, ds, s, sets, req) for e, sets, req in specs for ds in DATASETS for s in cfg["seeds"]["main"]]
    for ds in DATASETS:  # the matched MLP needs its own tuned final config (step 10.x2)
        final = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"final_mlp_matched_{ds}.json"
        req = "" if final.exists() else f"{final.name} (matched-MLP tuning)"
        out += [job(3, "abl-mlp", ds, s, ["run.model=mlp_matched"], req) for s in cfg["seeds"]["main"]]
        # Block 14: S4 §12 "FedAvg-MLP (parameter-matched), with and without DP" — the without-DP half (added 2026-11-22)
        out += [job(14, "fedavg-mlp-nodp", ds, s, ["run.model=mlp_matched", "run.epsilon=null"], req)
                for s in cfg["seeds"]["main"]]
        # Block 15: VQC-style quantum baseline, our configuration (I15; user decision 2026-11-23), centralized
        vq = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"final_vqc_{ds}.json"
        vreq = "" if vq.exists() else f"tune.py --model vqc --dataset {ds} + resolve --central"
        out += [job(15, "qbase-vqc", ds, s, ["run.model=vqc", "fl=off"], vreq) for s in cfg["seeds"]["main"]]
    return out


def dp_partitions(cfg):
    """Blocks 4–5: DP grid and partitions/dropout, seeds 0–4."""
    small, out = cfg["seeds"]["small"], []
    for eps in cfg["dp"]["epsilons"]:
        if eps != cfg["main"]["epsilon"]:
            out += [job(4, f"dp-eps{eps}", ds, s, [f"run.epsilon={eps}"]) for ds in DATASETS for s in small]
    schemes = [f"dir{a}" for a in cfg["fl"]["dirichlet_alpha"]] + [f"qty{cfg['fl']['quantity_beta']}"]
    out += [job(5, f"part-{p}", ds, s, [f"run.partition={p}"]) for p in schemes for ds in DATASETS for s in small]
    out += [job(5, f"drop-{d}", ds, s, [f"run.dropout={d}"]) for d in cfg["fl"]["dropout"] for ds in DATASETS for s in small]
    return out


def chosen_ratio(cfg, strategy, ds):
    """Ratio with the lower best val loss from the seed-0 selection runs, or None if not run yet."""
    losses = {}
    for r in cfg["resample"]["target_ratios"]:
        runs = sorted((PROJECT_ROOT / cfg["paths"]["runs"]).glob(f"ratio-{strategy}-r{r}_{ds}_0_*/metrics.json"))
        if not runs:
            return None
        losses[r] = json.loads(runs[-1].read_text())["best_val_loss"]
    return min(losses, key=losses.get)


def imbalance(cfg):
    """Block 6: ratio-selection runs (seed 0), then class weights / ADASYN / CTGAN at the chosen ratio."""
    out = [job(6, f"ratio-{st}-r{r}", ds, 0, [f"run.strategy={st}", f"run.ratio={r}", "run.eval_test=false"])
           for st in ("smote", "adasyn", "ctgan") for r in cfg["resample"]["target_ratios"] for ds in DATASETS]
    for ds in DATASETS:
        out += [job(6, "imb-classweights", ds, s, ["run.strategy=class_weights"]) for s in cfg["seeds"]["small"]]
        for st in ("adasyn", "ctgan"):
            r = chosen_ratio(cfg, st, ds)
            if r is not None:
                out += [job(6, f"imb-{st}", ds, s, [f"run.strategy={st}", f"run.ratio={r}"]) for s in cfg["seeds"]["small"]]
    return out


def sensitivity(cfg):
    """Block 7: one-at-a-time sensitivity, seeds 0–4.

    Seeds beyond ``sensitivity_core_seeds`` go to block 13 (deferred, run last; user 2026-11-20).
    """
    core = cfg.get("sensitivity_core_seeds", len(cfg["seeds"]["small"]))
    knobs = {"qubits": "run.qubits", "layers": "run.layers", "pca_k": "run.pca_k", "local_epochs": "run.local_epochs",
             "clip_mult": "run.clip_mult", "lr_mult": "run.lr_mult", "clients": "fl.clients"}
    supported = {"local_epochs", "clip_mult", "clients", "qubits", "layers", "pca_k", "lr_mult"}
    out = []
    for name, values in cfg["sensitivity"].items():
        for v in values:
            req = "" if name in supported else f"sensitivity knob {name} in runner"
            out += [job(7 if i < core else 13, f"sens-{name}{v}", ds, s, [f"{knobs[name]}={v}"], req)
                    for ds in DATASETS for i, s in enumerate(cfg["seeds"]["small"])]
    return out


def other_blocks(cfg):
    """Blocks 8–12: zero-day (seeds ``zeroday.seeds``), day split, UNSW-42 check, MIA shadows, ρ ablation."""
    small, out = cfg["seeds"]["small"], []
    z = cfg["zeroday"]
    for ds in DATASETS:
        for fam in z[ds]:
            out += [job(8, f"zd-{m}-{fam.replace(' ', '')}", ds, s, [f"run.zeroday_family={fam}", f"run.strategy={m}"])
                    for m in z["methods"] for s in cfg["seeds"][z["seeds"]]]
    out += [job(9, e, "cicids_day", s, sets, req) for s in small for e, sets, req in
            (("main", [], ""), ("clf-rf", ["run.model=rf", "fl=off"], ""),
             ("clf-xgb", ["run.model=xgb", "fl=off"], ""))]
    for m in cfg["check42"]["models"]:
        sets, req = ([], "") if m == "fqids_main" else ([f"run.model={m}", "fl=off"], "")
        out += [job(10, "main" if m == "fqids_main" else f"clf-{m}", "unsw42", s, sets, req) for s in small]
    targets = [("nodp", ["run.epsilon=null"])] + [(f"eps{e}", [f"run.epsilon={e}"]) for e in cfg["dp"]["epsilons"]] + \
        [("central", ["fl=off"])]
    out += [job(11, f"mia-{t}-sh{i}", ds, cfg["mia"]["shadow_seed"], sets + [f"run.mia_shadow={i}", "run.eval_test=false"])
            for t, sets in targets for i in range(cfg["mia"]["shadows"]) for ds in DATASETS]
    rho = ["run.train_device=default.mixed", f"run.train_noise_p={cfg['noise']['rho_ablation_p']}"]
    out += [job(12, "rho", ds, s, rho) for ds in DATASETS for s in small]
    return out


def mlp_counterparts(cfg):
    """Block 16: FedAvg-MLP (parameter-matched) columns of manuscript Tables 11 and 12, seeds 0–4.

    Table 11: "FedAvg-MLP + QGAN" under every partition / dropout setting (no DP, as FQIDS there);
    Table 12: "DP-FedAvg-MLP" at every target ε. Uses final_mlp_matched_{ds}.json like abl-mlp.
    """
    small, out = cfg["seeds"]["small"], []
    schemes = [f"dir{a}" for a in cfg["fl"]["dirichlet_alpha"]] + [f"qty{cfg['fl']['quantity_beta']}"]
    for ds in DATASETS:
        final = PROJECT_ROOT / cfg["paths"]["results"] / "tuning" / f"final_mlp_matched_{ds}.json"
        req = "" if final.exists() else f"{final.name} (matched-MLP tuning)"
        base = ["run.model=mlp_matched"]
        out += [job(16, f"mlp-dp-eps{e}", ds, s, base + [f"run.epsilon={e}"], req) for e in cfg["dp"]["epsilons"] for s in small]
        out += [job(16, f"mlp-part-{p}", ds, s, base + ["run.epsilon=null", f"run.partition={p}"], req)
                for p in schemes for s in small]
        out += [job(16, f"mlp-drop-{d}", ds, s, base + ["run.epsilon=null", f"run.dropout={d}"], req)
                for d in cfg["fl"]["dropout"] for s in small]
    return out


def mu_choice(cfg, ds):
    """FedProx mu with the lowest best val loss over the seed-0 selection runs, or None if not all have run."""
    losses = {}
    for mu in cfg["fedprox"]["mu_grid"]:
        runs = sorted((PROJECT_ROOT / cfg["paths"]["runs"]).glob(f"fedprox-sel-mu{mu}_{ds}_0_*/metrics.json"))
        if not runs:
            return None
        losses[mu] = json.loads(runs[-1].read_text())["best_val_loss"]
    return min(losses, key=losses.get)


def paper_protocol_jobs(cfg):
    """Blocks 17-19 (client request 2026-12-05: implementation consistent with the updated manuscript).

    17: held-out families for XGBoost and FedAvg-MLP (manuscript 5.8, Fig. 13), and the rare CICIDS2017 families
        Heartbleed / Infiltration held out for every model (Fig. 13b); seeds ``zeroday.seeds`` (as block 8).
    18: FedProx-MLP (4.3): mu selected on validation loss with seed 0, then 10 seeds with the chosen mu.
    19: Table 10 controls (4.3, 5.12): sinusoidal-feature and bounded-output MLP, IID / label skew 0.1 / DP, seeds 0-4.
    """
    z, small, out = cfg["zeroday"], cfg["seeds"]["small"], []
    zseeds = cfg["seeds"][z["seeds"]]
    nodp_mlp = ["run.model=mlp_matched", "run.epsilon=null"]
    for ds in DATASETS:
        rare = z.get("rare", {}).get(ds, [])
        for fam in z[ds] + rare:
            sets, tag = [f"run.zeroday_family={fam}"], fam.replace(" ", "")
            for b in z["baselines"]:  # xgb: centralised, no resampling; mlp_matched: FedAvg-MLP without DP
                bsets, short = (["run.model=xgb", "fl=off"], "xgb") if b == "xgb" else (nodp_mlp, "mlp")
                out += [job(17, f"zd-{short}-{tag}", ds, s, sets + bsets) for s in zseeds]
            if fam in rare:  # the FQIDS variants of block 8 for the rare families
                out += [job(17, f"zd-{m}-{tag}", ds, s, sets + [f"run.strategy={m}"]) for m in z["methods"] for s in zseeds]
        out += [job(18, f"fedprox-sel-mu{mu}", ds, 0, nodp_mlp + [f"run.prox_mu={mu}", "run.eval_test=false"])
                for mu in cfg["fedprox"]["mu_grid"]]
        mu = mu_choice(cfg, ds)
        req = "" if mu is not None else "FedProx mu selection runs (block 18, seed 0)"
        out += [job(18, "fedprox-mlp", ds, s, nodp_mlp + [f"run.prox_mu={mu}"], req) for s in cfg["seeds"]["main"]]
        c = cfg["controls"]
        for m in c["models"]:
            short = m.replace("mlp_", "mlp")
            for p in c["partitions"]:
                name = f"ctl-{short}" if p == "iid" else f"ctl-{short}-{p}"
                out += [job(19, name, ds, s, [f"run.model={m}", "run.epsilon=null", f"run.partition={p}"]) for s in small]
            out += [job(19, f"ctl-{short}-dp{c['epsilon']:g}", ds, s, [f"run.model={m}", f"run.epsilon={c['epsilon']}"])
                    for s in small]
    return out


def build_jobs(cfg):
    """All Phase 10 jobs as a DataFrame with job ids (new blocks are appended, so earlier ids stay the same)."""
    rows = (main_and_classical(cfg) + ablations(cfg) + dp_partitions(cfg) + imbalance(cfg) + sensitivity(cfg)
            + other_blocks(cfg) + mlp_counterparts(cfg) + paper_protocol_jobs(cfg))
    df = pd.DataFrame(rows)
    df.insert(0, "job_id", range(len(df)))
    return df


def main():
    """Write jobs.csv and print the count per block."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="jobs.csv")
    args = ap.parse_args()
    df = build_jobs(load_defaults())
    df.to_csv(PROJECT_ROOT / args.out, index=False)
    print(df.groupby("block").size().to_string())
    print(f"total {len(df)}; runnable now {int((df['requires'] == '').sum())}")


if __name__ == "__main__":
    main()
