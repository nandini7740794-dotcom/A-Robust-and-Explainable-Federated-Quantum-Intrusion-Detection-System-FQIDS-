"""Preprocessing chain, fitted on training rows only (I11 step 3.1, S4 §6).

Order: impute (median / most frequent) → one-hot (top-10 + other) → log1p on
non-negative heavy-tailed columns → clip to the 0.5th/99.5th train percentiles
(one-hot columns never clipped, E25) → StandardScaler → PCA → rescale each
component to [0, π] with the train min/max (other data clipped into that range).
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from fqids.config import load_defaults
from fqids.data.columns import feature_columns


class Chain:
    """Train-only preprocessing chain mapping a DataFrame to (n, k) values in [0, π]."""

    def __init__(self, n_components=None, params=None):
        """``n_components``: float (variance share) or int (k); default ``preprocess.pca_var``.

        ``params`` defaults to the ``preprocess`` block of configs/defaults.yaml.
        """
        self.params = params if params is not None else load_defaults()["preprocess"]
        self.n_components = self.params["pca_var"] if n_components is None else n_components

    # ---- fitting -----------------------------------------------------------
    def fit(self, df, idx):
        """Fit every stage on ``df.iloc[idx]`` only; store ``fit_index_ = idx``."""
        self.fit_index_ = np.asarray(idx).copy()
        train = df.iloc[self.fit_index_][feature_columns(df)]
        self._fit_columns(train)
        X = self._encode(self._impute(train))
        self._fit_log(X)
        X = self._apply_log(X)
        self._fit_clip(X)
        self.scaler_ = StandardScaler()
        X = self.scaler_.fit_transform(self._apply_clip(X))
        self._fit_pca(X)
        Z = self.pca_.transform(X)
        self.z_min_, self.z_max_ = Z.min(axis=0), Z.max(axis=0)
        return self

    def _fit_columns(self, train):
        """Record column roles and original train statistics; fit impute values and categories."""
        self.input_columns_ = list(train.columns)
        self.categorical_ = [c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
        self.numeric_ = [c for c in train.columns if c not in self.categorical_]
        num = train[self.numeric_].astype("float64")
        self.medians_ = num.median()
        self.modes_ = {c: train[c].mode().sort_values().iloc[0] for c in self.categorical_}
        self.orig_min_, self.orig_max_ = num.min(), num.max()
        self.nonneg_columns_ = [c for c in self.numeric_ if self.orig_min_[c] >= 0]
        self.integer_columns_ = [c for c in self.numeric_ if np.all(np.mod(num[c].dropna(), 1) == 0)]
        top_k = self.params["topk_categories"]
        self.categories_ = {}
        for c in self.categorical_:
            counts = train[c].fillna(self.modes_[c]).value_counts()
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))  # ties by name
            self.categories_[c] = [v for v, _ in ranked[:top_k]]
        self.onehot_groups_ = {c: [f"{c}={v}" for v in self.categories_[c]] + [f"{c}=other"]
                               for c in self.categorical_}
        self.feature_names_ = self.numeric_ + [n for c in self.categorical_ for n in self.onehot_groups_[c]]

    def _fit_log(self, X):
        """log1p columns: numeric, train min ≥ 0 and train skew > heavy_tail_skew (E1)."""
        skew = X[self.numeric_].skew()
        thr = self.params["heavy_tail_skew"]
        self.log_columns_ = [c for c in self.nonneg_columns_ if skew[c] > thr]

    def _fit_clip(self, X):
        """Store the 0.5th / 99.5th train percentiles of the numeric (non-one-hot) columns."""
        lo, hi = self.params["clip_low"], self.params["clip_high"]
        self.clip_low_ = X[self.numeric_].quantile(lo / 100)
        self.clip_high_ = X[self.numeric_].quantile(hi / 100)

    def _fit_pca(self, X):
        """Fit the PCA and the full explained-variance curve (svd_solver='full', deterministic).

        When ``n_components`` is an int (from ``preprocess.pca_k_fixed`` via fit_chains), k is fixed per
        manuscript Table 2 even if that retains more than ``preprocess.pca_var`` (e.g. k=30 on UNSW fit
        keeps ~95.9% variance; the 94% rule would give k=28 — see load_defaults()["paper_targets"]).
        """
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full").fit(X)
        self.k_ = int(self.pca_.n_components_)
        self.variance_curve_ = PCA(svd_solver="full").fit(X).explained_variance_ratio_.cumsum()

    # ---- transforms --------------------------------------------------------
    def _impute(self, X):
        """Fill NaN with the train median (numeric) or train mode (categorical)."""
        X = X.copy()
        X[self.numeric_] = X[self.numeric_].astype("float64").fillna(self.medians_)
        for c in self.categorical_:
            X[c] = X[c].fillna(self.modes_[c])
        return X

    def _encode(self, X):
        """One-hot the categorical columns (top-10 train values + other); numeric first."""
        parts = [X[self.numeric_]]
        for c in self.categorical_:
            known = X[c].where(X[c].isin(self.categories_[c]), other="__other__")
            cols = {name: (known == v).astype("float64")
                    for name, v in zip(self.onehot_groups_[c], self.categories_[c] + ["__other__"])}
            parts.append(pd.DataFrame(cols, index=X.index))
        return pd.concat(parts, axis=1)[self.feature_names_]

    def _apply_log(self, X):
        """log1p on the log columns (values first floored at 0, the train minimum bound)."""
        X = X.copy()
        X[self.log_columns_] = np.log1p(X[self.log_columns_].clip(lower=0))
        return X

    def _apply_clip(self, X):
        """Clip numeric columns to the train percentiles; one-hot columns untouched."""
        X = X.copy()
        X[self.numeric_] = X[self.numeric_].clip(self.clip_low_, self.clip_high_, axis=1)
        return X.to_numpy(dtype="float64")

    def transform(self, df):
        """Map ``df`` to an (n, k) array in [0, π] with the fitted chain."""
        X = df[self.input_columns_]
        X = self._apply_clip(self._apply_log(self._encode(self._impute(X))))
        Z = self.pca_.transform(self.scaler_.transform(X))
        span = np.where(self.z_max_ > self.z_min_, self.z_max_ - self.z_min_, 1.0)
        return np.clip((Z - self.z_min_) / span * np.pi, 0.0, np.pi)

    # ---- persistence -------------------------------------------------------
    def save(self, path):
        """Pickle the fitted chain to ``path``."""
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        """Load a chain written by ``save``."""
        with open(path, "rb") as fh:
            return pickle.load(fh)
