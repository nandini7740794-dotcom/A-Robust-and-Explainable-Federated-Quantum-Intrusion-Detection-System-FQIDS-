"""Explainability metrics (I11 Phase 15, S4 §16, E10).

All functions are plain numpy on attribution arrays φ of shape (n_rows, n_features).
- ``shap_mse``: S4 §16 local-accuracy gap, mean (f(x) − (base + Σφ))².
- ``map_back``: PCA-space φ_c → original features, φ_j = Σ_c φ_c · W_cj² (manuscript Eq. 26; the loadings of a
  component are orthonormal, so Σ_j W_cj² = 1; normalised anyway); keeps Σφ.
- ``group_onehot``: sum one-hot columns back to their categorical feature (proto, service, state, …).
- ``topk_jaccard``, ``sparsity``: stability and sparsity on |φ|.
- ``deletion_insertion`` and ``comp_suff``: fidelity by replacing features with a baseline value.
"""
import numpy as np
from scipy.stats import spearmanr


def shap_mse(fx, base, phi):
    """Mean squared local-accuracy gap."""
    return float(np.mean((np.asarray(fx) - (base + np.asarray(phi).sum(axis=1))) ** 2))


def map_back(phi_pca, components):
    """Attributions on the chain's encoded features from PCA-space attributions (Eq. 26: squared loadings)."""
    W = np.asarray(components) ** 2                        # (k, F)
    share = W / W.sum(axis=1, keepdims=True)
    return np.asarray(phi_pca) @ share                     # (n, F)


def group_onehot(phi, feature_names, onehot_groups):
    """(φ grouped, names): one-hot columns summed into their source categorical column."""
    idx = {n: i for i, n in enumerate(feature_names)}
    grouped_names, cols = [], []
    in_group = {n for names in onehot_groups.values() for n in names}
    for n in feature_names:
        if n not in in_group:
            grouped_names.append(n)
            cols.append(phi[:, idx[n]])
    for c, names in onehot_groups.items():
        grouped_names.append(c)
        cols.append(phi[:, [idx[n] for n in names]].sum(axis=1))
    return np.column_stack(cols), grouped_names


def topk_sets(phi, k):
    """Per-row set of the k features with the largest |φ|."""
    order = np.argsort(-np.abs(phi), axis=1)[:, :k]
    return [set(r) for r in order]


def topk_jaccard(phi_a, phi_b, k):
    """Mean per-row Jaccard overlap of the top-k |φ| features."""
    a, b = topk_sets(phi_a, k), topk_sets(phi_b, k)
    return float(np.mean([len(x & y) / len(x | y) for x, y in zip(a, b)]))


def sparsity(phi, mass):
    """Mean per-row number of features carrying ``mass`` of the |φ| total."""
    a = np.sort(np.abs(phi), axis=1)[:, ::-1]
    tot = a.sum(axis=1, keepdims=True)
    tot[tot == 0] = 1.0
    return float(np.mean((np.cumsum(a, axis=1) / tot < mass).sum(axis=1) + 1))


def rank_corr(phi_a, phi_b):
    """Mean per-row Spearman correlation of |φ| (robustness: clean vs adversarial)."""
    r = [spearmanr(np.abs(x), np.abs(y)).statistic for x, y in zip(phi_a, phi_b)]
    return float(np.nanmean(r))


def _class_prob(f, X, cls):
    """Probability of each row's reference class (1 = attack)."""
    p = f(X)
    return np.where(cls == 1, p, 1 - p)


def deletion_insertion(f, X, phi, baseline):
    """AUC of the predicted-class probability when the top-|φ| features are deleted (→ baseline) or inserted.

    Curves have k + 1 points (0..k features changed), x axis normalised to [0, 1]; trapezoidal AUC.
    Lower deletion AUC and higher insertion AUC mean higher fidelity.
    """
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    cls = (f(X) > 0.5).astype(int)
    order = np.argsort(-np.abs(phi), axis=1)
    rows = np.arange(n)[:, None]
    dele, ins = [X.copy()], [np.tile(baseline, (n, 1))]
    for j in range(k):
        d, i = dele[-1].copy(), ins[-1].copy()
        d[rows[:, 0], order[:, j]] = baseline[order[:, j]]
        i[rows[:, 0], order[:, j]] = X[rows[:, 0], order[:, j]]
        dele.append(d)
        ins.append(i)
    xs = np.linspace(0, 1, k + 1)
    cd = np.stack([_class_prob(f, Z, cls) for Z in dele], axis=1)
    ci = np.stack([_class_prob(f, Z, cls) for Z in ins], axis=1)
    return float(np.trapezoid(cd, xs, axis=1).mean()), float(np.trapezoid(ci, xs, axis=1).mean())


def comp_suff(f, X, phi, baseline, k):
    """Comprehensiveness (drop when the top-k are removed) and sufficiency (drop when only the top-k are kept)."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    cls = (f(X) > 0.5).astype(int)
    top = np.argsort(-np.abs(phi), axis=1)[:, :k]
    mask = np.zeros_like(X, dtype=bool)
    mask[np.arange(n)[:, None], top] = True
    removed, kept = np.where(mask, baseline, X), np.where(mask, X, baseline)
    p = _class_prob(f, X, cls)
    return float(np.mean(p - _class_prob(f, removed, cls))), float(np.mean(p - _class_prob(f, kept, cls)))
