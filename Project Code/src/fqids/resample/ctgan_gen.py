"""CTGAN oversampling of a client's minority class in PCA space (I11 step 6.2, S4 §7, E7, E13).

Rules 1–3 of ``resample.classical`` apply, with the minimum ``resample.min_rows_generator``
minority rows. CTGAN (``ctgan.epochs``) is fitted on the minority rows only; it samples
int(ratio·n_majority) − n_minority rows, clipped to [0, π]. Returns ``(X2, y2, None, log)``
with the original rows first.
"""
import numpy as np
import pandas as pd
from ctgan import CTGAN

from fqids.config import load_defaults
from fqids.resample.classical import minority_info


def _log(ratio, status, n_min, n_maj, n_synth=0):
    """Per-client log record."""
    return {"strategy": "ctgan", "ratio": ratio, "status": status,
            "n_minority": n_min, "n_majority": n_maj, "n_synthetic": n_synth}


def n_to_generate(n_min, n_maj, ratio):
    """Synthetic rows needed to reach minority/majority = ratio (imblearn convention)."""
    return int(ratio * n_maj) - n_min


def fit_sample_ctgan(X_min, n, seed, epochs):
    """Fit CTGAN on ``X_min`` (continuous columns) and return ``n`` samples clipped to [0, π]."""
    cols = [f"c{i}" for i in range(X_min.shape[1])]
    model = CTGAN(epochs=epochs, enable_gpu=False)
    model.set_random_state(seed)
    model.fit(pd.DataFrame(X_min, columns=cols), discrete_columns=[])
    return np.clip(model.sample(n)[cols].to_numpy(dtype=float), 0.0, np.pi)


def ctgan_resample(X, y, ratio, rng):
    """Oversample the client's minority class with CTGAN; see the module docstring."""
    d = load_defaults()
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    minority, n_min, n_maj = minority_info(y)
    if n_min == 0:
        return X, y, None, _log(ratio, "no_minority", n_min, n_maj)
    if minority is None:
        return X, y, None, _log(ratio, "equal_classes", n_min, n_maj)
    if n_min / n_maj >= ratio:
        return X, y, None, _log(ratio, "already_balanced", n_min, n_maj)
    if n_min < d["resample"]["min_rows_generator"]:
        return X, y, None, _log(ratio, "too_few", n_min, n_maj)
    n = n_to_generate(n_min, n_maj, ratio)
    synth = fit_sample_ctgan(X[y == minority], n, int(rng.integers(2**31 - 1)), d["ctgan"]["epochs"])
    X2 = np.vstack([X, synth])
    y2 = np.concatenate([y, np.full(n, minority, dtype=y.dtype)])
    return X2, y2, None, _log(ratio, "resampled", n_min, n_maj, n)
