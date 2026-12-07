"""Leave-one-family-out zero-day evaluation (I11 Phase 10 block 8, S4 §17, R3.4).

The held-out family is removed from train_sub and val (and therefore from every client's
data and the QGAN/CTGAN/SMOTE input); the preprocessing chain is the one fitted on train_sub
without that family (step 3.2, ``{ds}_zd_{family}_chain.pkl``); the test set is unchanged.
Reported: recall on the held-out family and FPR on benign rows (y = 0). For CICIDS2017 the runner also scores
every flow of the held-out family in the cleaned data (``zeroday_all``; manuscript 3.9: "every flow of the
held-out family is then tested"), since none of them was used for training.
"""
import numpy as np


def drop_family(idx, family, fam, required=True):
    """Row indices ``idx`` without the rows of family ``fam`` (which must occur in ``idx`` if ``required``)."""
    idx = np.asarray(idx)
    keep = idx[np.asarray(family)[idx] != fam]
    if required and len(keep) == len(idx):
        raise ValueError(f"family {fam!r} not present in these rows")
    return keep


def all_family_recall(prob, fam, threshold):
    """Recall over every flow of the held-out family: {heldout_family, heldout_n, heldout_k, heldout_recall}."""
    k = int((np.asarray(prob) > threshold).sum())
    return {"heldout_family": fam, "heldout_n": int(len(prob)), "heldout_k": k, "heldout_recall": k / len(prob)}


def zeroday_metrics(y_true, y_prob, family, fam, threshold):
    """Recall on the held-out family and benign FPR at ``threshold`` (prediction = prob > threshold)."""
    y_true, family = np.asarray(y_true), np.asarray(family).astype(str)
    pred = np.asarray(y_prob) > threshold
    held, benign = family == fam, y_true == 0
    if not held.any():
        raise ValueError(f"family {fam!r} not in the test set")
    return {"heldout_family": fam, "heldout_n": int(held.sum()), "heldout_recall": float(pred[held].mean()),
            "benign_n": int(benign.sum()), "benign_fpr": float(pred[benign].mean())}
