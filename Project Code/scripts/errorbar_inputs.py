"""Per-seed F1 inputs for error bars of Tables 11–12 (local re-training only).

  .venv/bin/python scripts/errorbar_inputs.py        → results/errorbars_table{11,12,15}.csv (setting, seed, f1)

Output is gitignored. Reads newest measured training run per (exp, dataset, seed).

f1 = attack-class F1 in % on the test set, seeds 0–4 (Table 4), newest finished run per (exp, dataset, seed).
Table 11: FQIDS (main, part-*, drop-*) and FedAvg-MLP + QGAN (fedavg-mlp-nodp, mlp-part-*, mlp-drop-*).
Table 12: FQIDS (dp-eps*, main = no DP) and DP-FedAvg-MLP (mlp-dp-eps*, fedavg-mlp-nodp = no DP).
Table 15: noise sweep channel "table15" (results/noise_long.csv): unmitigated, ZNE Richardson, ZNE linear.
Settings with fewer than 2 finished seeds are listed with what exists.
"""
import json

import pandas as pd
import yaml

from fqids.config import PROJECT_ROOT, load_defaults

CFG = load_defaults()
RUNS, RES = PROJECT_ROOT / CFG["paths"]["runs"], PROJECT_ROOT / CFG["paths"]["results"]
DS = {"unsw": "UNSW-NB15", "cicids": "CICIDS2017"}


def f1(exp, ds, seed):
    hits = sorted(RUNS.glob(f"{exp}_{ds}_{seed}_*/metrics.json"))
    for p in reversed(hits):
        cfg_doc = yaml.safe_load((p.parent / "config.yaml").read_text())
        met = json.loads(p.read_text())
        return 100 * met["f1_attack"]
    return None


def collect(spec):
    rows = []
    for setting, exp in spec:
        for ds, name in DS.items():
            for s in CFG["seeds"]["small"]:
                v = f1(exp, ds, s)
                if v is not None:
                    rows.append({"setting": f"{name} | {setting}", "seed": s, "f1": v})
    return pd.DataFrame(rows, columns=["setting", "seed", "f1"])


def main():
    parts = [("IID", ""), ("Label skew α_D = 0.5", "part-dir0.5"), ("Label skew α_D = 0.1", "part-dir0.1"),
             ("Quantity skew α_D = 0.5", "part-qty0.5"), ("Dropout 10%", "drop-0.1"), ("Dropout 30%", "drop-0.3")]
    t11 = [(f"FQIDS | {s}", e or "main") for s, e in parts] + \
          [(f"FedAvg-MLP + QGAN | {s}", f"mlp-{e}" if e else "fedavg-mlp-nodp") for s, e in parts]
    eps = CFG["dp"]["epsilons"]
    t12 = [(f"FQIDS | ε {e:g}", f"dp-eps{e:g}") for e in eps] + [("FQIDS | no DP", "main")] + \
          [(f"DP-FedAvg-MLP | ε {e:g}", f"mlp-dp-eps{e:g}") for e in eps] + [("FedAvg-MLP | no DP", "fedavg-mlp-nodp")]
    for name, spec in (("table11", t11), ("table12", t12)):
        collect(spec).to_csv(RES / f"errorbars_{name}.csv", index=False)
    nl = RES / "noise_long.csv"
    d = pd.read_csv(nl) if nl.exists() else pd.DataFrame()
    if {"channel", "f1_attack"} <= set(d.columns):  # sweeps before 2026-12-04 have neither table15 nor f1_attack
        d = d[(d.channel == "table15") & d.seed.isin(CFG["seeds"]["small"])]
        lab = {"unmitigated": "noisy", "zne_richardson": "ZNE Richardson", "zne_linear": "ZNE linear"}
        t15 = pd.DataFrame({"setting": d.dataset.map(DS) + " | p = " + d.level.map("{:g}".format) + " | " + d.method.map(lab),
                            "seed": d.seed, "f1": 100 * d.f1_attack})
        t15.to_csv(RES / "errorbars_table15.csv", index=False)
    print("written: errorbars_table11.csv, errorbars_table12.csv" + (", errorbars_table15.csv" if "f1_attack" in d else ""))


if __name__ == "__main__":
    main()
