"""White-box FGSM / PGD on the standardized feature space (I11 Phase 13, S4 §14).

Attack space: the chain's standardized features (after impute → one-hot → log1p → percentile clip →
StandardScaler, before PCA). The differentiable path is standardized s → PCA → [0, π] rescale → model.
Only numeric columns are perturbed; one-hot columns are frozen. ‖δ‖∞ ≤ ε is asserted before the validity
projection. Validity projection (``project``): inverse scale → inverse log1p → clip to the train min/max →
non-negative columns ≥ 0 → round integer columns → forward through log1p, percentile clip and scaler again.
The norm after projection is reported separately (it can exceed ε through rounding).
"""
import numpy as np
import torch


class ChainTorch:
    """Torch view of a fitted ``fqids.preprocess.Chain`` from the standardized space onward."""

    def __init__(self, chain):
        """Copy the fitted constants as float64 tensors."""
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=torch.float64)  # noqa: E731
        self.chain = chain
        self.pca_mean, self.components = t(chain.pca_.mean_), t(chain.pca_.components_)
        self.z_min = t(chain.z_min_)
        span = np.where(chain.z_max_ > chain.z_min_, chain.z_max_ - chain.z_min_, 1.0)
        self.span = t(span)
        names = chain.feature_names_
        self.n_numeric = len(chain.numeric_)
        # Freeze: one-hot (after numeric) AND port fields per J10
        port_names = {"Source Port", "Destination Port"}
        self.mask = t([1.0 if (i < self.n_numeric and names[i] not in port_names) else 0.0
                       for i in range(len(names))])

    def standardized(self, df):
        """Standardized features of DataFrame rows (numpy, (n, F))."""
        c = self.chain
        X = c._apply_clip(c._apply_log(c._encode(c._impute(df[c.input_columns_]))))
        return c.scaler_.transform(X)

    def angles(self, s):
        """[0, π] PCA angles for standardized s (torch, differentiable)."""
        z = (s - self.pca_mean) @ self.components.T
        return torch.clamp((z - self.z_min) / self.span * np.pi, 0.0, np.pi)


def bce(p, y):
    """Per-row binary cross-entropy (torch)."""
    p = torch.clamp(p, 1e-12, 1 - 1e-12)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p))


def _grad(model, ct, s, y):
    s = s.detach().requires_grad_(True)
    loss = bce(model(ct.angles(s)), y).sum()
    (g,) = torch.autograd.grad(loss, s)
    return g


def fgsm(model, ct, s, y, eps):
    """δ = ε · sign(∇_s BCE) on the numeric columns."""
    s, y = torch.as_tensor(s, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    delta = eps * torch.sign(_grad(model, ct, s, y)) * ct.mask
    assert float(delta.abs().max()) <= eps + 1e-12
    return (s + delta).detach().numpy()


def pgd(model, ct, s, y, eps, steps, rng, restarts=1):
    """PGD (L∞): random start U(−ε, ε), ``steps`` steps of size ε/4, projected to the ε-ball; best restart per row."""
    s, y = torch.as_tensor(s, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    best, best_loss = s.clone(), torch.full((len(s),), -np.inf, dtype=torch.float64)
    for _ in range(restarts):
        delta = torch.as_tensor(rng.uniform(-eps, eps, size=tuple(s.shape))) * ct.mask
        for _ in range(steps):
            g = _grad(model, ct, s + delta, y)
            delta = torch.clamp(delta + (eps / 4) * torch.sign(g) * ct.mask, -eps, eps)
        assert float(delta.abs().max()) <= eps + 1e-12
        with torch.no_grad():
            loss = bce(model(ct.angles(s + delta)), y)
        better = loss > best_loss
        best[better], best_loss[better] = (s + delta)[better], loss[better]
    return best.detach().numpy()


def project(ct, s_adv):
    """Validity projection of standardized rows; returns standardized valid rows (numpy)."""
    c = ct.chain
    n = ct.n_numeric
    x = np.asarray(s_adv, dtype=float).copy()
    num = x[:, :n] * c.scaler_.scale_[:n] + c.scaler_.mean_[:n]
    cols = list(c.numeric_)
    for j, col in enumerate(cols):
        if col in c.log_columns_:
            num[:, j] = np.expm1(num[:, j])
        num[:, j] = np.clip(num[:, j], c.orig_min_[col], c.orig_max_[col])
        if col in c.nonneg_columns_:
            num[:, j] = np.maximum(num[:, j], 0.0)
        if col in c.integer_columns_:
            num[:, j] = np.round(num[:, j])
        if col in c.log_columns_:
            num[:, j] = np.log1p(num[:, j])
        num[:, j] = np.clip(num[:, j], c.clip_low_[col], c.clip_high_[col])
    x[:, :n] = (num - c.scaler_.mean_[:n]) / c.scaler_.scale_[:n]
    return x


def predict_angles(model, ct, s):
    """P(attack) for standardized rows (numpy)."""
    with torch.no_grad():
        return model(ct.angles(torch.as_tensor(s, dtype=torch.float64))).numpy()
