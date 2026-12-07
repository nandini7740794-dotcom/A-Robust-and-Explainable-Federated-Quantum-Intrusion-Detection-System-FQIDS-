"""Paper figures from aggregated run tables (I11 Phase 18, S4 §22) → figures/*.png, *.pdf, *_source.csv.

  .venv/bin/python scripts/make_figures.py

Run scripts/make_tables.py on measured training runs first. Figures plot values from summary.csv only.

Reads results/tables/summary.csv, vs_main.csv, results/attacks.csv, results/mia.csv, results/noise_long.csv and
results/xai_features.csv; a figure whose input is missing is skipped with a note. Every figure writes the exact numbers
it plots next to it (``*_source.csv``). Error bars are the 95% bootstrap CI of the mean over seeds (S4 §19).
Palette: validated categorical slots (blue, orange, aqua, yellow; dataviz reference palette, CVD-checked); identity is
never colour-alone (markers, hatching or direct labels).
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fqids.config import PROJECT_ROOT, load_defaults  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e6e3"
DS = {"unsw": ("UNSW-NB15", BLUE, "o"), "cicids": ("CICIDS2017", ORANGE, "s")}
NAMES = {"main": "FQIDS", "clf-lr": "Logistic regression", "clf-rf": "Random forest", "clf-xgb": "XGBoost",
         "clf-mlp": "MLP (centralized)", "abl-mlp": "FedAvg-MLP, DP ε=1", "fedavg-mlp-nodp": "FedAvg-MLP, no DP",
         "qganids": "QGAN-IDS [6]", "qbase-vqc": "VQC-style (our config.)", "abl-nodp": "without DP", "abl-noqkd": "without QKD",
         "abl-central": "centralized (no FL)", "abl-smote": "QGAN → SMOTE", "abl-none": "QGAN → none"}


def style():
    """Recessive axes and grid, thin marks."""
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, out, name, source):
    """PNG + PDF + the plotted numbers."""
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    source.to_csv(out / f"{name}_source.csv", index=False)
    plt.close(fig)
    print(f"  {name}")


def fig_main(summary, out):
    """Accuracy and MCC of FQIDS vs the baselines, both datasets (horizontal grouped bars, 95% CI)."""
    exps = [e for e in ["main", "clf-lr", "clf-rf", "clf-xgb", "clf-mlp", "abl-mlp", "fedavg-mlp-nodp", "qganids", "qbase-vqc"]
            if (summary.exp == e).any()]
    src = summary[summary.exp.isin(exps) & summary.metric.isin(["accuracy", "mcc"]) & summary.dataset.isin(DS)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(exps) + 1.2), sharey=True)
    y = np.arange(len(exps))
    for ax, metric in zip(axes, ["accuracy", "mcc"]):
        for j, (ds, (label, color, _)) in enumerate(DS.items()):
            d = src[(src.metric == metric) & (src.dataset == ds)].set_index("exp").reindex(exps)
            off = (j - 0.5) * 0.38
            err = np.vstack([d["mean"] - d["ci_lo"], d["ci_hi"] - d["mean"]]).clip(min=0)
            ax.barh(y + off, d["mean"], height=0.34, color=color, hatch=None if j == 0 else "////",
                    edgecolor="white", linewidth=0.8, label=label)
            ax.errorbar(d["mean"], y + off, xerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.set_xlabel(metric.upper() if metric == "mcc" else "Accuracy")
        ax.set_xlim(0, 1.0)
    axes[0].set_yticks(y, [NAMES.get(e, e) for e in exps])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 0.99))
    fig.subplots_adjust(top=0.9)
    save(fig, out, "fig_main_comparison", src)


def fig_dp(summary, out, cfg):
    """Accuracy vs ε (log scale), FQIDS at ε = 1 and the DP grid; no-DP as a dashed reference."""
    rows = []
    for ds in DS:
        for e in cfg["dp"]["epsilons"]:
            exp = "main" if e == cfg["main"]["epsilon"] else f"dp-eps{e:g}"
            r = summary[(summary.dataset == ds) & (summary.exp == exp) & (summary.metric == "accuracy")]
            if len(r):
                rows.append({"dataset": ds, "epsilon": e, **r.iloc[0][["n", "mean", "ci_lo", "ci_hi"]].to_dict()})
    src = pd.DataFrame(rows)
    if src.empty:
        return
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for ds, (label, color, marker) in DS.items():
        d = src[src.dataset == ds].sort_values("epsilon")
        ax.fill_between(d.epsilon, d.ci_lo, d.ci_hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(d.epsilon, d["mean"], color=color, marker=marker, markersize=5, linewidth=2, label=label)
        nd = summary[(summary.dataset == ds) & (summary.exp == "abl-nodp") & (summary.metric == "accuracy")]
        if len(nd):
            ax.axhline(nd["mean"].iloc[0], color=color, linestyle="--", linewidth=1)
            ax.text(d.epsilon.min(), nd["mean"].iloc[0], "no DP", color=MUTED, va="bottom", fontsize=8)
            src = pd.concat([src, pd.DataFrame([{"dataset": ds, "epsilon": np.inf, **nd.iloc[0][["n", "mean", "ci_lo", "ci_hi"]].to_dict()}])])
    ax.set_xscale("log")
    ax.set_xticks(cfg["dp"]["epsilons"], [f"{e:g}" for e in cfg["dp"]["epsilons"]])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Privacy budget ε (δ = 1e-5)")
    ax.set_ylabel("Test accuracy")
    ax.legend(loc="lower right")
    save(fig, out, "fig_utility_vs_epsilon", src)


def fig_ablation(vs, out):
    """Paired accuracy difference (ablation − FQIDS) with 95% CI, both datasets (forest plot)."""
    exps = ["abl-nodp", "abl-central", "abl-noqkd", "abl-smote", "abl-none", "abl-mlp"]
    src = vs[vs.exp.isin(exps) & (vs.metric == "accuracy") & vs.dataset.isin(DS)]
    if src.empty:
        return
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    y = np.arange(len(exps))
    for j, (ds, (label, color, marker)) in enumerate(DS.items()):
        d = src[src.dataset == ds].set_index("exp").reindex(exps)
        off = (j - 0.5) * 0.3
        ax.errorbar(d["diff"], y + off, xerr=np.vstack([d["diff"] - d.diff_ci_lo, d.diff_ci_hi - d["diff"]]).clip(min=0),
                    fmt=marker, color=color, markersize=5, elinewidth=1, capsize=2, label=label)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(y, [NAMES[e] for e in exps])
    ax.invert_yaxis()
    ax.set_xlabel("Δ accuracy vs FQIDS (paired by seed)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.legend(loc="lower right")
    save(fig, out, "fig_ablation_deltas", src)


def fig_attacks(att, out):
    """Survival of correctly classified rows vs ε for FGSM, PGD and transferred PGD, per dataset."""
    kinds = [("fgsm", "FGSM (hollow; PGD coincides)", BLUE, "o", "-"), ("pgd", "PGD (20 steps)", ORANGE, "s", "--"),
             ("pgd_transfer_mlp", "PGD transferred from MLP", AQUA, "^", ":")]
    src = att[att.attack.isin([k[0] for k in kinds])].groupby(["dataset", "attack", "eps"]).agg(
        survival_mean=("survival", "mean"), survival_std=("survival", "std"), evasion_mean=("evasion_rate", "mean"),
        n_seeds=("seed", "nunique")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, ds in zip(axes, DS):
        for key, label, color, marker, ls in kinds:
            d = src[(src.dataset == ds) & (src.attack == key)].sort_values("eps")
            hollow = key == "fgsm"
            ax.errorbar(d.eps, d.survival_mean, yerr=d.survival_std, color=color, marker=marker,
                        markersize=9 if hollow else 5, markerfacecolor="white" if hollow else color,
                        linestyle=ls, linewidth=3.5 if hollow else 1.6, capsize=2, label=label, zorder=1 if hollow else 2)
        ax.set_title(DS[ds][0], fontsize=9, color=INK)
        ax.set_xlabel("ε (L∞, standardized features)")
        ax.set_xticks(sorted(src.eps.unique()))
    axes[0].set_ylabel("Survival (robust acc. on attacked rows)")
    axes[0].legend(loc="lower left")
    save(fig, out, "fig_attack_survival", src)


def fig_mia(mia, out):
    """Membership-inference AUC per target configuration (mean ± std over seeds), 0.5 = chance."""
    order = ["nodp", "eps0.5", "eps1", "eps2", "eps4", "eps8", "central"]
    src = mia.groupby(["dataset", "target", "attack"]).auc.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, ds in zip(axes, DS):
        x = np.arange(len(order))
        for j, (atk, color, marker) in enumerate([("loss", BLUE, "o"), ("shadow", ORANGE, "s")]):
            d = src[(src.dataset == ds) & (src.attack == atk)].set_index("target").reindex(order)
            ax.errorbar(x + (j - 0.5) * 0.2, d["mean"], yerr=d["std"], fmt=marker, color=color, markersize=5,
                        capsize=2, label=f"{atk}-based attack")
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xticks(x, ["no DP", "ε 0.5", "ε 1", "ε 2", "ε 4", "ε 8", "central"], rotation=30)
        ax.set_title(DS[ds][0], fontsize=9, color=INK)
        ax.set_ylim(0.4, 0.6)
    axes[0].set_ylabel("Attack ROC AUC")
    axes[0].legend(loc="upper left")
    save(fig, out, "fig_mia_auc", src)


def fig_noise(noise, out):
    """Accuracy vs noise strength, unmitigated vs ZNE, per channel and dataset (mean ± std over seeds)."""
    chans = [("depolarizing", "Depolarizing p"), ("amplitude_damping", "Amplitude damping γ"), ("readout", "Readout flip r")]
    src = noise.groupby(["dataset", "channel", "level", "method"]).accuracy.agg(["mean", "std", "count"]).reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharey="row")
    meths = [("unmitigated", "unmitigated", BLUE, "o", "-"), ("zne_linear", "ZNE linear", ORANGE, "s", "--"),
             ("zne_richardson", "ZNE Richardson", AQUA, "^", ":")]
    for r, ds in enumerate(DS):
        ideal = src[(src.dataset == ds) & (src.method == "ideal_exact")]["mean"]
        for c, (ch, label) in enumerate(chans):
            ax = axes[r, c]
            for key, name, color, marker, ls in meths:
                d = src[(src.dataset == ds) & (src.channel == ch) & (src.method == key)].sort_values("level")
                ax.errorbar(d.level, d["mean"], yerr=d["std"], color=color, marker=marker, markersize=4,
                            linestyle=ls, linewidth=1.6, capsize=2, label=name)
            if len(ideal):
                ax.axhline(ideal.iloc[0], color=MUTED, linewidth=1, linestyle="--")
            ax.set_xlabel(label)
            if c == 0:
                ax.set_ylabel(f"{DS[ds][0]}\naccuracy")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.subplots_adjust(hspace=0.45, wspace=0.15)
    save(fig, out, "fig_noise_zne", src)


def fig_shap(feats, out, top=10):
    """Top features by mean |SHAP| (mapped back to network features), mean ± std over seeds."""
    src = feats.groupby("dataset").head(top)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, ds in zip(axes, DS):
        d = src[src.dataset == ds]
        y = np.arange(len(d))
        ax.barh(y, d.mean_abs_phi, xerr=d.std_over_seeds.fillna(0), color=DS[ds][1], height=0.6, capsize=2,
                error_kw={"elinewidth": 0.8})
        ax.set_yticks(y, d.feature, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(DS[ds][0], fontsize=9, color=INK)
        ax.set_xlabel("mean |SHAP| (mapped back)")
    save(fig, out, "fig_shap_top_features", src)


def main():
    """Build every figure whose inputs exist."""
    cfg = load_defaults()
    res = PROJECT_ROOT / cfg["paths"]["results"]
    out = PROJECT_ROOT / "figures"
    out.mkdir(exist_ok=True)
    style()
    read = lambda p: pd.read_csv(p) if p.exists() else None  # noqa: E731
    summary, vs = read(res / "tables" / "summary.csv"), read(res / "tables" / "vs_main.csv")
    jobs = [(summary, lambda: fig_main(summary, out)), (summary, lambda: fig_dp(summary, out, cfg)),
            (vs, lambda: fig_ablation(vs, out))]
    for name, fn in (("attacks.csv", fig_attacks), ("mia.csv", fig_mia), ("noise_long.csv", fig_noise),
                     ("xai_features.csv", fig_shap)):
        df = read(res / name)
        jobs.append((df, (lambda f, d: lambda: f(d, out))(fn, df)))
    print("figures:")
    for data, fn in jobs:
        if data is None:
            continue
        fn()


if __name__ == "__main__":
    main()
