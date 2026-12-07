"""Classical baselines on the PCA output of the same chain (I11 step 9.2, S4 §12).

Models: lr (LogisticRegression), rf (RandomForest), xgb (XGBoost; device from ``baselines.xgb_device``),
mlp (sklearn MLPClassifier). Hyperparameters are drawn from ``configs/search_spaces.yaml``:
a list is a choice, ``[loguniform, a, b]`` / ``[uniform, a, b]`` are distributions,
and a scalar is fixed.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from fqids.config import load_defaults
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

MODELS = ("lr", "rf", "xgb", "mlp")
DISTRIBUTIONS = ("loguniform", "uniform")


def _draw(spec, rng):
    """One value from a search-space entry."""
    if not isinstance(spec, list):
        return spec
    if spec and spec[0] in DISTRIBUTIONS:
        kind, lo, hi = spec
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if kind == "loguniform" else float(rng.uniform(lo, hi))
    return spec[int(rng.integers(len(spec)))]


def sample_params(space, rng):
    """Draw one configuration from a model's search space."""
    return {name: _draw(spec, rng) for name, spec in space.items()}


def make_classical(name, params, seed):
    """Build the estimator ``name`` with ``params`` and an integer seed."""
    if name == "lr":
        return LogisticRegression(C=params["C"], max_iter=params["max_iter"], random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                      min_samples_leaf=params["min_samples_leaf"],
                                      max_features=params["max_features"], random_state=seed, n_jobs=-1)
    if name == "xgb":
        device = load_defaults().get("baselines", {}).get("xgb_device", "cpu")
        return XGBClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                             learning_rate=params["learning_rate"], subsample=params["subsample"],
                             colsample_bytree=params["colsample_bytree"], random_state=seed,
                             device=device, tree_method="hist", eval_metric="logloss")
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=tuple(params["hidden"]), alpha=params["alpha"],
                             learning_rate_init=params["learning_rate_init"], max_iter=params["max_iter"],
                             random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def prob_attack(model, X):
    """P(attack) from a fitted binary classifier."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]
