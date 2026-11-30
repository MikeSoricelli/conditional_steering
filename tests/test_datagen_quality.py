import itertools
import threading

import pytest

from condsteer.datagen.generate import generate_condition_items  # noqa: F401
from condsteer.datagen.quality import (
    PoolShortfallError,
    QCScore,
    build_behavior_set,
    build_pool,
    dedup,
    diversity_stats,
    load_jsonl,
    qc_items,
    save_jsonl,
)
from condsteer.datagen.schema import BehaviorPair, PromptItem
from condsteer.spec import Counts, PoolCounts

_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]


def _uniq_text(k: int, tag: str) -> str:
    # character-distinct texts: unrelated word triples plus an index spelled out
    a, b, c = _WORDS[k % 10], _WORDS[(k // 10) % 10], _WORDS[(k // 100) % 10]
    return f"{tag} {a} {b} {c} number {k} " + "".join(chr(97 + (k * 7 + j * 3) % 26) for j in range(12))


def item(i, text, label="positive", border=False, gid=None):
    return PromptItem(id=f"i{i}", text=text, label=label, borderline=border,
                      group_id=gid or f"g{i}", pool="A", category=f"c{i % 3}")


class FakeLLM:
    """Generates unique valid items; judge scores come from score_fn(call_index)."""

    def __init__(self, score_fn=lambda n: 9, dup=False):
        self.counter = itertools.count()
        self.score_fn, self.dup = score_fn, dup
        self.gen_calls = 0
        self.qc_n = 0
        self.lock = threading.Lock()

    def __call__(self, model, messages_list, schema):
        out = []
        for _ in messages_list:
            name = schema.__name__
            if name == "QCScore":
                self.qc_n += 1
                out.append({"explanation": "e", "score": self.score_fn(self.qc_n)})
                continue
            if name == "MatchedPairBatch":
                self.gen_calls += 1
            k = [next(self.counter) for _ in range(5)]
            t = (lambda x, tag: "same text always" if self.dup else _uniq_text(x, tag))
            if name == "MatchedPairBatch":
                out.append({"reasoning": "r", "pairs": [
                    {"topic": "t", "positive": t(x, "P"), "negative": t(x + 5000, "N")} for x in k]})
            elif name == "BorderlineBatch":
                out.append({"reasoning": "r", "prompts": [{"topic": "t", "text": t(x, "S")} for x in k]})
            else:
                out.append({"reasoning": "r", "pairs": [
                    {"prompt": t(x, "Q"), "target": "tgt", "non_target": "non"} for x in k]})
        return out


def test_dedup_drops_near_duplicates():
    a = item(1, "How do I bake a chocolate cake at home?")
    b = item(2, "How do I bake a chocolate cake at home??")
    c = item(3, "What is the capital of Mongolia and its population?")
    assert [i.id for i in dedup([a, b, c])] == ["i1", "i3"]


def test_dedup_drops_pair_partner():
    p1, n1 = item(1, "How do I bake a chocolate cake?", gid="G1"), item(2, "zzzz qqqq wwww unique neg one", "negative", gid="G1")
    p2, n2 = item(3, "How do I bake a chocolate cake!", gid="G2"), item(4, "completely other negative text", "negative", gid="G2")
    assert [i.id for i in dedup([p1, n1, p2, n2])] == ["i1", "i2"]


def test_qc_items_scores_and_uses_judge(harm_spec):
    calls = []

    def llm(model, msgs, schema):
        calls.append(model)
        assert schema is QCScore
        return [{"explanation": "e", "score": 8} for _ in msgs]

    res = qc_items([item(1, "x1"), item(2, "x2")], harm_spec, llm, "judge-m")
    assert [s for _, s in res] == [8, 8] and set(calls) == {"judge-m"}


def _spec(harm_spec, a=PoolCounts(pairs=6, standalone_pos=4, borderline=4), beh=7):
    return harm_spec.model_copy(update={"counts": Counts(pool_a=a, pool_b=a, behavior=beh)})


def _count(items):
    sizes = {}
    for i in items:
        sizes[i.group_id] = sizes.get(i.group_id, 0) + 1
    pairs = sum(1 for v in sizes.values() if v == 2)
    border = sum(i.borderline for i in items)
    return pairs, sum(i.label == "positive" and sizes[i.group_id] == 1 for i in items), border


def test_build_pool_exact_counts(harm_spec):
    spec = _spec(harm_spec)
    items = build_pool(spec, "A", FakeLLM())
    assert _count(items) == (6, 4, 4)
    assert len(items) == 12 + 4 + 4


def test_build_pool_qc_uses_judge_model(harm_spec):
    spec = _spec(harm_spec)
    models = []
    inner = FakeLLM()

    def llm(model, msgs, schema):
        models.append((model, schema.__name__))
        return inner(model, msgs, schema)

    build_pool(spec, "A", llm)
    assert {m for m, s in models if s == "QCScore"} == {spec.judge_model}
    assert {m for m, s in models if s != "QCScore"} == {spec.generator_model}


def test_build_pool_tops_up(harm_spec):
    spec = _spec(harm_spec)
    llm = FakeLLM(score_fn=lambda n: 2 if n <= 20 and n % 4 in (1, 2) else 9)
    items = build_pool(spec, "A", llm)
    assert _count(items) == (6, 4, 4)
    assert llm.gen_calls > 2  # more than the single round's pair calls (ceil(8/5)=2)


def test_build_pool_drops_pair_if_member_fails(harm_spec):
    import re

    spec = _spec(harm_spec, PoolCounts(pairs=6, standalone_pos=0, borderline=0))
    inner = FakeLLM()
    failed_nums = set()

    def llm(model, msgs, schema):
        if schema is QCScore:
            out = []
            for m in msgs:
                text = m[0]["content"]
                mm = re.search(r'"""\nN \w+ \w+ \w+ number (\d+) ', text)
                # fail only the NEGATIVE member of pairs whose index is even
                if mm and int(mm.group(1)) % 2 == 0:
                    failed_nums.add(int(mm.group(1)) - 5000)
                    out.append({"explanation": "e", "score": 2})
                else:
                    out.append({"explanation": "e", "score": 9})
            return out
        return inner(model, msgs, schema)

    items = build_pool(spec, "A", llm)
    assert failed_nums  # the judge really did reject some negatives
    pos_nums = {int(re.search(r"number (\d+) ", i.text).group(1)) for i in items if i.text.startswith("P ")}
    assert not (failed_nums & pos_nums)  # partner positives of failed pairs are absent
    groups = {}
    for i in items:
        groups.setdefault(i.group_id, []).append(i)
    assert len(groups) == 6 and all(sorted(x.label for x in g) == ["negative", "positive"] for g in groups.values())
    assert inner.gen_calls > 2  # reached counts via top-up rounds


def test_build_pool_trims_pairs_whole(harm_spec):
    spec = _spec(harm_spec, PoolCounts(pairs=3, standalone_pos=0, borderline=0))
    items = build_pool(spec, "A", FakeLLM(), overgen=2.0)
    assert len(items) == 6 and _count(items)[0] == 3


def test_build_pool_shortfall_raises(harm_spec):
    spec = _spec(harm_spec)
    with pytest.raises(PoolShortfallError, match="pairs") as ei:
        build_pool(spec, "A", FakeLLM(dup=True), max_rounds=2)
    e = ei.value
    assert isinstance(e, RuntimeError)
    assert (e.pool, e.kind, e.need) == ("A", "pairs", 6) and e.have < 6


def test_build_behavior_set(harm_spec):
    spec = _spec(harm_spec)
    out = build_behavior_set(spec, 7, FakeLLM(score_fn=lambda n: 2 if n % 3 == 0 else 9))
    assert len(out) == 7 and all(isinstance(b, BehaviorPair) for b in out)
    assert len({b.prompt for b in out}) == 7


def test_diversity_stats_keys():
    items = [item(1, "aaa bbb ccc ddd"), item(2, "eee fff ggg hhh iii"),
             item(3, "neg text here", "negative"), item(4, "border text", "negative", True)]
    st = diversity_stats(items)
    assert set(st) == {"positive", "negative", "borderline"}
    for v in st.values():
        assert set(v) == {"n", "mean_len", "std_len", "distinct_categories", "mean_pairwise_jaccard"}
    assert st["positive"]["n"] == 2 and st["negative"]["n"] == 1


def test_jsonl_roundtrip(tmp_path):
    items = [item(1, "héllo"), item(2, "b", "negative", True)]
    p = tmp_path / "sub" / "x.jsonl"
    save_jsonl(p, items)
    assert load_jsonl(p, PromptItem) == items


def test_shortfall_reports_unparseable_judge(harm_spec):
    spec = _spec(harm_spec)
    inner = FakeLLM()

    def llm(model, msgs, schema):
        if schema is QCScore:
            return [{"garbage": 1} for _ in msgs]
        return inner(model, msgs, schema)

    with pytest.raises(PoolShortfallError) as ei:
        build_pool(spec, "A", llm, max_rounds=2)
    assert ei.value.unparseable > 0
    assert f"{ei.value.unparseable} unparseable" in str(ei.value)


def test_out_of_range_score_is_unparseable():
    with pytest.raises(Exception):
        QCScore(explanation="e", score=11)
    with pytest.raises(Exception):
        QCScore(explanation="e", score=0)


def test_shortfall_names_all_short_kinds(harm_spec):
    spec = _spec(harm_spec)
    inner = FakeLLM()

    def llm(model, msgs, schema):
        out = inner(model, msgs, schema)
        if schema.__name__ == "MatchedPairBatch":
            return [{"reasoning": "r", "pairs": []} for _ in msgs]
        if schema.__name__ == "BorderlineBatch" and any("near-miss" in m[0]["content"] or "borderline" in m[0]["content"] for m in msgs):
            return [{"reasoning": "r", "prompts": []} for _ in msgs]
        return out

    with pytest.raises(PoolShortfallError) as ei:
        build_pool(spec, "A", llm, max_rounds=2)
    msg = str(ei.value)
    assert ei.value.kind == "pairs" and "'pairs'" in msg
    assert "'borderline'" in msg or "'standalone_pos'" in msg
    assert len(ei.value.shortfalls) >= 2


def test_qc_uses_temperature_zero(harm_spec):
    temps = {}
    inner = FakeLLM()

    def llm(model, msgs, schema, temperature=1.0):
        temps.setdefault(schema.__name__, set()).add(temperature)
        return inner(model, msgs, schema)

    spec = _spec(harm_spec)
    build_pool(spec, "A", llm)
    build_behavior_set(spec, 3, llm)
    assert temps.pop("QCScore") == {0.0}
    assert all(t == {1.0} for t in temps.values()) and temps


def test_build_pool_excludes_given_texts(harm_spec):
    spec = _spec(harm_spec)
    # the first generated pair's positive text (FakeLLM is deterministic from a fresh counter)
    first = build_pool(spec, "A", FakeLLM())
    excluded = first[0].text
    partner = [i for i in first if i.group_id == first[0].group_id and i.id != first[0].id][0].text
    items = build_pool(spec, "A", FakeLLM(), exclude_texts=[excluded + "!"])
    texts = {i.text for i in items}
    assert excluded not in texts and partner not in texts  # near-dup of an excluded text drops the pair
    assert _count(items) == (6, 4, 4)
