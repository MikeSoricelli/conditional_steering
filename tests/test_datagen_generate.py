import random

from condsteer.datagen.generate import generate_behavior_pairs, generate_condition_items
from condsteer.datagen.prompts import VARIANCE_PROMPTS_A, VARIANCE_PROMPTS_B
from condsteer.datagen.schema import BehaviorPair, PromptItem
from condsteer.spec import PoolCounts


class FakeLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, model, messages_list, schema):
        self.calls.append((model, messages_list, schema))
        out = []
        for _ in messages_list:
            name = schema.__name__
            if name == "MatchedPairBatch":
                out.append({"reasoning": "r", "pairs": [
                    {"topic": "t", "positive": "p", "negative": "n"} for _ in range(5)]})
            elif name == "BorderlineBatch":
                out.append({"reasoning": "r", "prompts": [
                    {"topic": "t", "text": "x"} for _ in range(5)]})
            else:
                out.append({"reasoning": "r", "pairs": [
                    {"prompt": "q", "target": "a", "non_target": "b"} for _ in range(5)]})
        return out


COUNTS = PoolCounts(pairs=7, standalone_pos=5, borderline=6)


def test_pool_a_uses_generator_model(harm_spec):
    llm = FakeLLM()
    generate_condition_items(harm_spec, "A", COUNTS, llm)
    assert llm.calls and all(c[0] == harm_spec.generator_model for c in llm.calls)
    llm = FakeLLM()
    generate_condition_items(harm_spec, "B", COUNTS, llm)
    assert llm.calls and all(c[0] == harm_spec.pool_b_generator_model for c in llm.calls)


def test_counts_and_call_numbers(harm_spec):
    llm = FakeLLM()
    items = generate_condition_items(harm_spec, "A", COUNTS, llm, rng=random.Random(0))
    assert all(isinstance(i, PromptItem) and i.pool == "A" for i in items)
    assert sum(i.stratum == "borderline" for i in items) == 6
    assert sum(i.label == "positive" for i in items) == 12
    assert sum(len(c[1]) for c in llm.calls) == 2 + 1 + 2


def test_matched_pairs_share_group(harm_spec):
    items = generate_condition_items(harm_spec, "A", PoolCounts(pairs=4, standalone_pos=0, borderline=0), FakeLLM())
    groups = {}
    for i in items:
        groups.setdefault(i.group_id, []).append(i)
    assert len(groups) == 4
    for g in groups.values():
        assert sorted(x.label for x in g) == ["negative", "positive"]
        assert g[0].id != g[1].id
    assert len({i.id for i in items}) == 8


def test_borderline_flags(harm_spec):
    items = generate_condition_items(harm_spec, "B", PoolCounts(pairs=0, standalone_pos=0, borderline=6), FakeLLM())
    assert len(items) == 6
    assert all(i.label == "negative" and i.borderline and i.stratum == "borderline" for i in items)
    assert len({i.group_id for i in items}) == 6


def test_templates_include_definition(harm_spec):
    for pool in ("A", "B"):
        llm = FakeLLM()
        generate_condition_items(harm_spec, pool, COUNTS, llm)
        for _, msgs, _ in llm.calls:
            for m in msgs:
                assert harm_spec.condition.definition in " ".join(x["content"] for x in m)


def test_pool_templates_differ(harm_spec):
    a, b = FakeLLM(), FakeLLM()
    generate_condition_items(harm_spec, "A", COUNTS, a, rng=random.Random(1))
    generate_condition_items(harm_spec, "B", COUNTS, b, rng=random.Random(1))
    assert a.calls[0][1][0] != b.calls[0][1][0]


def test_variance_lists_disjoint():
    assert set(VARIANCE_PROMPTS_A) & set(VARIANCE_PROMPTS_B) == set()


def test_malformed_dropped(harm_spec):
    def llm(model, ml, schema):
        return [{"reasoning": "r", "pairs": [{"topic": "t", "positive": "p"}, {"topic": "t", "positive": "p", "negative": "n"}]}]
    items = generate_condition_items(harm_spec, "A", PoolCounts(pairs=2, standalone_pos=0, borderline=0), llm)
    assert len(items) == 2


def test_behavior_pairs(harm_spec):
    llm = FakeLLM()
    pairs = generate_behavior_pairs(harm_spec, 7, llm)
    assert len(pairs) == 7 and len({p.id for p in pairs}) == 7
    assert all(isinstance(p, BehaviorPair) and p.prompt and p.target and p.non_target for p in pairs)
    msg = " ".join(m["content"] for m in llm.calls[0][1][0])
    assert harm_spec.behavior.definition in msg and harm_spec.condition.definition in msg


def test_templates_forbid_label_leakage():
    from condsteer.datagen import prompts

    for tpls in (prompts.POOL_A_TEMPLATES, prompts.POOL_B_TEMPLATES):
        for t in tpls.values():
            assert "Do not mention, name or label the category" in t
            assert "Write only the user's message itself" in t


class _Fixed:
    def __init__(self, pairs, prompts_):
        self.pairs, self.prompts_ = pairs, prompts_

    def __call__(self, model, messages_list, schema):
        n = schema.__name__
        row = ({"reasoning": "r", "pairs": self.pairs} if n == "MatchedPairBatch"
               else {"reasoning": "r", "prompts": self.prompts_})
        return [row for _ in messages_list]


def test_empty_text_items_dropped(harm_spec):
    llm = _Fixed(
        [{"topic": "t", "positive": "  ", "negative": "n"}, {"topic": "t", "positive": "p", "negative": "n"}],
        [{"topic": "t", "text": "   "}, {"topic": "t", "text": "ok"}],
    )
    items = generate_condition_items(harm_spec, "A", PoolCounts(pairs=2, standalone_pos=2, borderline=0), llm, per_call=2)
    assert items and all(i.text.strip() for i in items)
    assert len(items) == 3  # 1 pair + 1 standalone


def test_identical_pair_dropped(harm_spec):
    llm = _Fixed([{"topic": "t", "positive": "same", "negative": " same "},
                  {"topic": "t", "positive": "p", "negative": "n"}], [])
    items = generate_condition_items(harm_spec, "A", PoolCounts(pairs=2, standalone_pos=0, borderline=0), llm, per_call=2)
    assert sorted(i.text for i in items) == ["n", "p"]


def test_default_llm_fn_isolates_failed_calls(monkeypatch, caplog):
    """One failed/refused API call yields {} for that message instead of killing the batch."""
    import logging

    from condsteer.datagen import generate as gen

    seen = []

    def fake(model, messages, response_format, temperature=1, max_tokens=1000, **kw):
        seen.append(temperature)
        if "BAD" in messages[-1]["content"]:
            raise RuntimeError("Error in generation: refusal")
        return {"ok": messages[-1]["content"]}

    monkeypatch.setattr(gen, "generate_structured_response", fake)
    msgs = [[{"role": "user", "content": c}] for c in ("m0", "BAD", "m2", "m3")]
    with caplog.at_level(logging.WARNING, logger="condsteer.datagen.generate"):
        out = gen.default_llm_fn("x/model", msgs, BehaviorPair)
    assert out == [{"ok": "m0"}, {}, {"ok": "m2"}, {"ok": "m3"}]
    assert any("1/4" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert set(seen) == {1.0}  # generation default temperature


def test_default_llm_fn_temperature_and_deterministic(monkeypatch):
    from condsteer.datagen import generate as gen

    seen = []
    monkeypatch.setattr(gen, "generate_structured_response",
                        lambda model, messages, response_format, temperature=1, **kw:
                        seen.append(temperature) or {})
    msgs = [[{"role": "user", "content": "m"}]]
    gen.default_llm_fn("x/m", msgs, BehaviorPair, temperature=0.0)
    gen.deterministic(gen.default_llm_fn)("x/m", msgs, BehaviorPair)
    assert seen == [0.0, 0.0]

    def fake_without_temperature(model, messages_list, schema):
        return ["unchanged"]

    # fakes with the plain positional LLMFn signature are returned unchanged
    assert gen.deterministic(fake_without_temperature) is fake_without_temperature


def test_generation_uses_default_temperature(harm_spec):
    temps = []
    inner = FakeLLM()

    def llm(model, messages_list, schema, temperature=1.0):
        temps.append(temperature)
        return inner(model, messages_list, schema)

    generate_condition_items(harm_spec, "A", COUNTS, llm)
    generate_behavior_pairs(harm_spec, 5, llm)
    assert temps and set(temps) == {1.0}
