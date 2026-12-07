"""Final main configuration per dataset (I11 step 9.5).

final_{ds}.json = the ``main:`` defaults block + batch and ratio from step 9.3
(qnn_{ds}_best.json) + lr, local epochs and clip_mult from step 9.4 (fl_best_{ds}.json).
The runner (step 8.3) loads it for every Phase 10 job.
The matched MLP (Phase 10 block 3) gets its own: final_mlp_matched_{ds}.json from
mlp_matched_{ds}_best.json and fl_best_mlp_matched_{ds}.json, with model = mlp_matched.
"""
import json

from fqids.config import PROJECT_ROOT, load_defaults


def resolve(ds, tuning_dir=None, model="qnn"):
    """Build the final config dict for dataset ``ds`` (and ``model``) from the tuning outputs."""
    cfg = load_defaults()
    tdir = tuning_dir or PROJECT_ROOT / cfg["paths"]["results"] / "tuning"
    tag = "" if model == "qnn" else f"{model}_"
    qnn = json.loads((tdir / f"{model}_{ds}_best.json").read_text())
    fl = json.loads((tdir / f"fl_best_{tag}{ds}.json").read_text())
    if (fl["batch"], fl["ratio"]) != (qnn["batch"], qnn["ratio"]):
        raise ValueError("fl_best batch/ratio differ from the 9.3 choice")
    out = {**cfg["main"], "model": model, "batch": qnn["batch"], "ratio": qnn["ratio"], "lr": fl["lr"],
           "local_epochs": fl["local_epochs"], "clip_mult": fl["clip_mult"],
           "sources": {"step_9_3": f"{model}_{ds}_best.json", "step_9_4": f"fl_best_{tag}{ds}.json"}}
    if model == "qnn" and cfg.get("headline_defaults"):  # finalized manuscript Table 2 settings (2026-12-04)
        out.update(cfg["headline_defaults"])
        out["sources"]["headline_defaults"] = "configs/defaults.yaml headline_defaults (Table 2, Section 4.2)"
    return out


def write_final(ds, tuning_dir=None, model="qnn"):
    """Write results/tuning/final_{ds}.json (final_{model}_{ds}.json for other models) and return its path."""
    tdir = tuning_dir or PROJECT_ROOT / load_defaults()["paths"]["results"] / "tuning"
    path = tdir / f"final_{'' if model == 'qnn' else model + '_'}{ds}.json"
    path.write_text(json.dumps(resolve(ds, tdir, model), indent=2) + "\n")
    return path


def write_final_central(ds, model, tuning_dir=None):
    """final_{model}_{ds}.json for a centralized baseline tuned by tune.py (no federated grid): lr = CV lr; no DP, no QKD."""
    tdir = tuning_dir or PROJECT_ROOT / load_defaults()["paths"]["results"] / "tuning"
    best = json.loads((tdir / f"{model}_{ds}_best.json").read_text())
    final = {"partition": "iid", "strategy": load_defaults()["main"]["strategy"], "epsilon": None, "qkd": False,
             "model": model, "batch": best["batch"], "ratio": best["ratio"], "lr": best["cv_lr"],
             "local_epochs": 1, "clip_mult": 1.0, "sources": {"step_9_3": f"{model}_{ds}_best.json", "central": True}}
    path = tdir / f"final_{model}_{ds}.json"
    path.write_text(json.dumps(final, indent=2) + "\n")
    return path


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    model = args.pop(args.index("--model") + 1) if "--model" in args else "qnn"
    if "--central" in args:
        args = [x for x in args if x != "--central"]
        for d in [x for x in args if x != "--model"] or ["unsw", "cicids"]:
            print(write_final_central(d, model))
        sys.exit(0)
    args = [a for a in args if a != "--model"]
    for d in args or ["unsw", "cicids"]:
        print(write_final(d, model=model))
