"""Membership-inference row sets (I11 Phase 14 / E24; shadow training in Phase 10 block 11).

From one rng seeded with ``mia.shadow_seed``:
  members      = ``n_eval`` random train_sub rows (the target's training data);
  non-members  = ``n_eval`` random ``unused`` rows, reserved (never used for shadows);
  shadow chunk i = the i-th disjoint block of ``chunk`` rows from the rest of ``unused``
                   (chunk = len(train_sub), so a shadow trains on as many rows as the target);
                   when the rest holds fewer disjoint blocks than ``shadows`` (8 shadows × 18,000 rows do not fit),
                   the remaining shadows train on random ``chunk``-row subsets of the rest (overlapping shadow
                   sets, as in Shokri et al. 2017). The first blocks do not depend on ``shadows``.
Shadow i's "in" rows are chunk i; its "out" rows come from the other chunks, minus chunk i's rows.
"""
import numpy as np


def mia_rows(train_sub, unused, n_eval, shadows, seed):
    """Dict with members, nonmembers and the list of shadow chunks (all sorted index arrays)."""
    rng = np.random.default_rng(seed)
    train_sub, unused = np.asarray(train_sub), np.asarray(unused)
    chunk = len(train_sub)
    if n_eval > len(train_sub) or n_eval + chunk > len(unused):
        raise ValueError(f"not enough rows: unused {len(unused)} < {n_eval} + {chunk}")
    members = np.sort(rng.choice(train_sub, n_eval, replace=False))
    perm = rng.permutation(unused)
    nonmembers = np.sort(perm[:n_eval])
    rest = perm[n_eval:]
    n_disjoint = min(shadows, len(rest) // chunk)
    chunks = [np.sort(rest[i * chunk:(i + 1) * chunk]) for i in range(n_disjoint)]
    chunks += [np.sort(rng.choice(rest, chunk, replace=False)) for _ in range(shadows - n_disjoint)]
    return {"members": members, "nonmembers": nonmembers, "chunks": chunks}
