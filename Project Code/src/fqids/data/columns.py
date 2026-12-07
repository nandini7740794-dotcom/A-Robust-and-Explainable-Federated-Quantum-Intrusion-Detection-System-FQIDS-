"""Single source of truth for which columns may reach a model (I11 step 1.0)."""

EXCLUDED = frozenset({"family", "y", "day", "id", "label", "Label", "attack_cat"})


def feature_columns(df):
    """Return every column of ``df`` except the label/identifier columns, in original order.

    Excluded: family, y, day, id, label, Label, attack_cat. Every later step must
    call this instead of writing its own column list.
    """
    return [c for c in df.columns if c not in EXCLUDED]
