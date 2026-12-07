"""Client partitions for federated learning (I11 step 4.1, S4 §9).

Schemes: ``iid`` (stratified, equal sizes), ``dir{α}`` (per-class Dirichlet label skew,
α in ``fl.dirichlet_alpha``) and ``qty{β}`` (Dirichlet client sizes, β = ``fl.quantity_beta``).
Non-IID schemes are redrawn until every client has at least ``fl.min_client`` rows.
"""
import numpy as np
import pandas as pd

from fqids.config import load_defaults


def _cut(rows, shares):
    """Split ``rows`` into consecutive parts with sizes proportional to ``shares``."""
    cuts = (np.cumsum(shares) * len(rows)).astype(int)[:-1]
    return np.split(rows, cuts)


def _iid(y, n_clients, rng):
    """Stratified equal split: shuffle within each class, then deal rows round-robin."""
    order = np.concatenate([rng.permutation(np.flatnonzero(y == c)) for c in np.unique(y)])
    return [np.sort(order[j::n_clients]) for j in range(n_clients)]


def _dirichlet(y, n_clients, alpha, rng):
    """For each class, split its rows by shares ~ Dirichlet(α·1)."""
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        for j, piece in enumerate(_cut(rows, rng.dirichlet(alpha * np.ones(n_clients)))):
            parts[j].append(piece)
    return [np.sort(np.concatenate(p)) for p in parts]


def _quantity(y, n_clients, beta, rng):
    """Client sizes ~ Dirichlet(β·1)·N; rows assigned at random."""
    rows = rng.permutation(len(y))
    return [np.sort(p) for p in _cut(rows, rng.dirichlet(beta * np.ones(n_clients)))]


def parse_scheme(scheme, fl):
    """Return (kind, parameter) for 'iid', 'dir<α>' or 'qty<β>'; α/β must be in the defaults."""
    if scheme == "iid":
        return "iid", None
    for kind, allowed in (("dir", fl["dirichlet_alpha"]), ("qty", [fl["quantity_beta"]])):
        if scheme.startswith(kind):
            value = float(scheme[len(kind):])
            if value not in allowed:
                raise ValueError(f"{scheme!r}: {kind} parameter must be one of {allowed}")
            return kind, value
    raise ValueError(f"unknown scheme {scheme!r}")


def partition(y, scheme, n_clients, rng, return_draws=False):
    """Split positions 0..len(y)−1 into ``n_clients`` disjoint index arrays.

    Non-IID schemes are redrawn until every client has ≥ ``fl.min_client`` rows.
    With ``return_draws`` the number of draws is returned as well.
    """
    fl = load_defaults()["fl"]
    y = np.asarray(y)
    kind, value = parse_scheme(scheme, fl)
    if kind == "iid":
        parts, draws = _iid(y, n_clients, rng), 1
    else:
        draw = _dirichlet if kind == "dir" else _quantity
        draws = 0
        while True:
            draws += 1
            parts = draw(y, n_clients, value, rng)
            if min(len(p) for p in parts) >= fl["min_client"]:
                break
    return (parts, draws) if return_draws else parts


def client_counts(parts, y):
    """Per-client row and class counts as a DataFrame."""
    y = np.asarray(y)
    classes = np.unique(y)
    rows = [{"client": j, "n": len(p), **{f"n_class{c}": int((y[p] == c).sum()) for c in classes}}
            for j, p in enumerate(parts)]
    return pd.DataFrame(rows)


def write_counts(parts, y, path):
    """Write the per-client counts CSV to ``path``."""
    client_counts(parts, y).to_csv(path, index=False)
