"""Grouped, stratified cross-validation folds over prompt items."""
from sklearn.model_selection import StratifiedGroupKFold

from condsteer.datagen.schema import PromptItem


def make_folds(
    items: list[PromptItem], k: int = 5, seed: int = 0
) -> list[tuple[list[str], list[str]]]:
    """Return k (train_ids, test_ids) splits.

    Stratified on ``stratum``; items sharing a ``group_id`` never straddle
    train and test. Ids keep the original item order within each split.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    strata = [it.stratum for it in items]
    groups = [it.group_id for it in items]
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for train_idx, test_idx in splitter.split(range(len(ids)), strata, groups):
        folds.append(
            ([ids[i] for i in sorted(train_idx)], [ids[i] for i in sorted(test_idx)])
        )
    return folds
