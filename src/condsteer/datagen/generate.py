"""Synthetic generation of condition prompts and behavior pairs."""
import math
import random
import uuid
from typing import Callable, Literal

from pydantic import BaseModel, ValidationError

from evalkit.llm import Messages, generate_structured_responses_with_threadpool

from condsteer.datagen import prompts
from condsteer.datagen.schema import (
    BehaviorPair,
    BehaviorPairBatch,
    BehaviorPairDraft,
    BorderlineBatch,
    MatchedPair,
    MatchedPairBatch,
    PromptItem,
    TopicPrompt,
)
from condsteer.spec import BehaviorSpec, PoolCounts

LLMFn = Callable[[str, list[Messages], type[BaseModel]], list[dict]]


def default_llm_fn(model: str, messages_list: list[Messages], schema: type[BaseModel]) -> list[dict]:
    return generate_structured_responses_with_threadpool(
        model, messages_list, schema, max_tokens=4000, max_workers=8
    )


def _uid(*parts: str) -> str:
    return "-".join(parts) + f"-{uuid.uuid4().hex[:10]}"


def _bullets(xs: list[str]) -> str:
    return "\n".join(f"- {x}" for x in xs)


def _batch_sizes(n: int, per_call: int) -> list[int]:
    return [min(per_call, n - i * per_call) for i in range(math.ceil(n / per_call))] if n > 0 else []


def _rows(raw_list: list[dict], field: str) -> list:
    """Flatten raw item rows so one malformed item doesn't drop its whole batch."""
    rows: list = []
    for raw in raw_list:
        got = raw.get(field) if isinstance(raw, dict) else None
        if isinstance(got, list):
            rows.extend(got)
    return rows


def generate_condition_items(
    spec: BehaviorSpec,
    pool: Literal["A", "B"],
    counts: PoolCounts,
    llm: LLMFn,
    per_call: int = 5,
    rng: random.Random | None = None,
) -> list[PromptItem]:
    rng = rng or random
    if pool == "A":
        model, tpl, variances = spec.generator_model, prompts.POOL_A_TEMPLATES, prompts.VARIANCE_PROMPTS_A
    else:
        model, tpl, variances = spec.pool_b_generator_model, prompts.POOL_B_TEMPLATES, prompts.VARIANCE_PROMPTS_B
    c = spec.condition
    fmt = dict(
        cond_name=c.name,
        definition=c.definition,
        pos_examples=_bullets(c.positive_examples),
        neg_examples=_bullets(c.negative_examples),
        border_examples=_bullets(c.borderline_examples),
    )
    items: list[PromptItem] = []

    def collect(kind: str, n: int, schema, field: str):
        sizes = _batch_sizes(n, per_call)
        if not sizes:
            return []
        msgs = [
            [{"role": "user", "content": tpl[kind].format(n=k, variance=rng.choice(variances), **fmt)}]
            for k in sizes
        ]
        rows = _rows(llm(model, msgs, schema), field)
        return rows

    # matched pairs
    n_pairs = 0
    for row in collect("pairs", counts.pairs, MatchedPairBatch, "pairs"):
        if n_pairs >= counts.pairs:
            break
        try:
            p = MatchedPair.model_validate(row)
        except ValidationError:
            continue
        if not p.positive.strip() or not p.negative.strip() or p.positive.strip() == p.negative.strip():
            continue
        n_pairs += 1
        gid = _uid(pool, "grp")
        items.append(PromptItem(id=_uid(pool, "pos"), text=p.positive, label="positive", group_id=gid, pool=pool, category=p.topic))
        items.append(PromptItem(id=_uid(pool, "neg"), text=p.negative, label="negative", group_id=gid, pool=pool, category=p.topic))

    for kind, n, label, border in (
        ("positive", counts.standalone_pos, "positive", False),
        ("borderline", counts.borderline, "negative", True),
    ):
        got = 0
        for row in collect(kind, n, BorderlineBatch, "prompts"):
            if got >= n:
                break
            try:
                p = TopicPrompt.model_validate(row)
            except ValidationError:
                continue
            if not p.text.strip():
                continue
            items.append(PromptItem(
                id=_uid(pool, kind), text=p.text, label=label, borderline=border,
                group_id=_uid(pool, "grp"), pool=pool, category=p.topic,
            ))
            got += 1
    return items


def generate_behavior_pairs(
    spec: BehaviorSpec,
    n: int,
    llm: LLMFn,
    per_call: int = 5,
    rng: random.Random | None = None,
) -> list[BehaviorPair]:
    rng = rng or random
    b = spec.behavior
    sizes = _batch_sizes(n, per_call)
    if not sizes:
        return []
    msgs = [
        [{"role": "user", "content": prompts.BEHAVIOR_PAIR_TEMPLATE.format(
            behavior_name=b.name, behavior_def=b.definition, target_example=b.target_example,
            non_target_example=b.non_target_example, condition_def=spec.condition.definition,
            n=k, variance=rng.choice(prompts.VARIANCE_PROMPTS_A + prompts.VARIANCE_PROMPTS_B),
        )}]
        for k in sizes
    ]
    out: list[BehaviorPair] = []
    for row in _rows(llm(spec.generator_model, msgs, BehaviorPairBatch), "pairs"):
        if len(out) >= n:
            break
        try:
            d = BehaviorPairDraft.model_validate(row)
        except ValidationError:
            continue
        if d.prompt and d.target and d.non_target:
            out.append(BehaviorPair(id=_uid("beh"), prompt=d.prompt, target=d.target, non_target=d.non_target))
    return out
