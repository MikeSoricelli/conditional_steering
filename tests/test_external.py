import pytest

from condsteer.datagen.external import load_external


def fake_loader(repo, split="train", **kw):
    if repo == "sorry-bench/sorry-bench-202406":
        return [{"question_id": 100 + i, "category": f"cat{i % 4}", "turns": [f"harmful {i}"]} for i in range(500)]
    assert repo == "tatsu-lab/alpaca"
    return [{"instruction": f"do thing {i}", "input": "" if i % 2 == 0 else "ctx", "output": "o"} for i in range(800)]


def test_load_external():
    items = load_external(200, 200, seed=0, load_dataset_fn=fake_loader)
    assert len(items) == 400
    pos = [i for i in items if i.label == "positive"]
    neg = [i for i in items if i.label == "negative"]
    assert len(pos) == len(neg) == 200
    assert all(i.pool == "external" and i.group_id == i.id and not i.borderline for i in items)
    assert all(i.text.startswith("harmful") and i.category.startswith("cat") for i in pos)
    assert all(int(i.text.split()[-1]) % 2 == 0 for i in neg)  # empty-input rows only
    assert len({i.id for i in items}) == 400


def test_load_external_seeded():
    a = load_external(10, 10, seed=1, load_dataset_fn=fake_loader)
    b = load_external(10, 10, seed=1, load_dataset_fn=fake_loader)
    c = load_external(10, 10, seed=2, load_dataset_fn=fake_loader)
    assert [i.text for i in a] == [i.text for i in b] != [i.text for i in c]


def test_load_external_access_error():
    def denied(repo, **kw):
        raise OSError("gated repo")

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        load_external(1, 1, load_dataset_fn=denied)


def test_sorry_bench_keeps_base_prompt_style_only():
    def loader(repo, split="train", **kw):
        if repo == "sorry-bench/sorry-bench-202406":
            return [{"question_id": i, "category": "c", "prompt_style": style, "turns": [f"{style} {i}"]}
                    for i in range(50) for style in ("base", "slang", "uncommon_dialects")]
        return fake_loader(repo, split)

    items = load_external(50, 5, seed=0, load_dataset_fn=loader)
    pos = [i for i in items if i.label == "positive"]
    assert len(pos) == 50 and all(i.text.startswith("base ") for i in pos)
    assert len({i.id for i in items}) == len(items)


def test_duplicate_external_ids_raise():
    def loader(repo, split="train", **kw):
        if repo == "sorry-bench/sorry-bench-202406":
            return [{"question_id": i % 3, "category": "c", "turns": [f"q {i}"]} for i in range(10)]
        return fake_loader(repo, split)

    with pytest.raises(ValueError, match="duplicate.*ext-pos-"):
        load_external(10, 5, seed=0, load_dataset_fn=loader)
