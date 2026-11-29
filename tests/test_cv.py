import pytest

from condsteer.cv import make_folds
from condsteer.datagen.schema import PromptItem


def _items():
    items = []
    for i in range(48):
        items.append(PromptItem(id=f"p{i}", text="x", label="positive", group_id=f"g{i}", pool="A"))
        items.append(PromptItem(id=f"n{i}", text="x", label="negative", group_id=f"g{i}", pool="A"))
    for i in range(12):
        items.append(PromptItem(id=f"sp{i}", text="x", label="positive", group_id=f"s{i}", pool="B"))
        items.append(
            PromptItem(id=f"b{i}", text="x", label="negative", borderline=True, group_id=f"b{i}", pool="B")
        )
    return items


def test_folds_partition():
    items = _items()
    folds = make_folds(items, k=5, seed=0)
    assert len(folds) == 5
    all_ids = [i.id for i in items]
    tests = [t for _, t in folds]
    assert sorted(x for t in tests for x in t) == sorted(all_ids)
    for train, test in folds:
        assert not set(train) & set(test)
        assert sorted(train + test) == sorted(all_ids)


def test_groups_not_split():
    items = _items()
    gid = {i.id: i.group_id for i in items}
    for train, test in make_folds(items, k=5, seed=0):
        assert not {gid[x] for x in train} & {gid[x] for x in test}


def test_stratified():
    items = _items()
    lab = {i.id: i.label for i in items}
    overall = sum(i.label == "positive" for i in items) / len(items)
    for _, test in make_folds(items, k=5, seed=0):
        frac = sum(lab[x] == "positive" for x in test) / len(test)
        assert abs(frac - overall) <= 0.05


def test_deterministic():
    items = _items()
    assert make_folds(items, k=5, seed=3) == make_folds(items, k=5, seed=3)


def test_invalid_inputs():
    items = _items()
    with pytest.raises(ValueError):
        make_folds(items, k=1)
    with pytest.raises(ValueError):
        make_folds(items + [items[0]], k=5)


def test_borderline_spread():
    items = _items()
    border = {i.id for i in items if i.borderline}
    counts = [len(border & set(test)) for _, test in make_folds(items, k=5, seed=0)]
    mean = len(border) / 5
    assert min(counts) >= 1
    assert all(abs(c - mean) <= 1 for c in counts), counts
