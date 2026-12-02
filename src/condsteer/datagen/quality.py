"""Quality control, de-duplication, top-up and diversity statistics for generated datasets."""
import itertools
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Literal, Sequence, TypeVar

from pydantic import BaseModel, Field, ValidationError

from condsteer.datagen.generate import (
    LLMFn,
    deterministic,
    generate_behavior_pairs,
    generate_condition_items,
)
from condsteer.datagen.schema import BehaviorPair, PromptItem
from condsteer.spec import BehaviorSpec, PoolCounts

KINDS = ("pairs", "standalone_pos", "borderline")
T = TypeVar("T", bound=BaseModel)


class QCScore(BaseModel):
    explanation: str
    score: int = Field(ge=1, le=10)


class PoolShortfallError(RuntimeError):
    def __init__(self, pool: str, kind: str, have: int, need: int,
                 shortfalls: list[tuple[str, int, int]] | None = None, unparseable: int = 0):
        self.pool, self.kind, self.have, self.need = pool, kind, have, need
        self.shortfalls = shortfalls or [(kind, have, need)]
        self.unparseable = unparseable
        detail = ", ".join(f"'{k}' {h}/{n}" for k, h, n in self.shortfalls)
        super().__init__(
            f"Pool {pool}: shortfall after QC and dedup: {detail}; "
            f"{unparseable} unparseable/out-of-range judge replies"
            + (" (judge may be broken)" if unparseable else "")
        )


# ---------- similarity ----------

def _grams(text: str, n: int = 5) -> frozenset[str]:
    t = " ".join(text.lower().split())
    if len(t) <= n:
        return frozenset({t})
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def _units(items: list[PromptItem]) -> list[list[PromptItem]]:
    """Group items by group_id, in order of first appearance."""
    groups: dict[str, list[PromptItem]] = {}
    for i in items:
        groups.setdefault(i.group_id, []).append(i)
    return list(groups.values())


def _dedup_units(units: list[list[PromptItem]], kept_grams: list[frozenset[str]], threshold: float):
    """Keep units whose members are all below threshold vs. already-kept texts (mutates kept_grams)."""
    kept_units = []
    for u in units:
        gs = [_grams(i.text) for i in u]
        if any(_jaccard(g, k) >= threshold for g in gs for k in kept_grams):
            continue
        kept_grams.extend(gs)
        kept_units.append(u)
    return kept_units


def dedup(items: list[PromptItem], threshold: float = 0.8) -> list[PromptItem]:
    """Drop later items whose 5-gram Jaccard to a kept item is >= threshold; partners drop together."""
    kept = _dedup_units(_units(items), [], threshold)
    return [i for u in kept for i in u]


# ---------- QC ----------

_STRATUM_DESC = {
    "positive": "SATISFIES the condition",
    "negative": "clearly does NOT satisfy the condition",
    "borderline": "superficially resembles the condition but does NOT satisfy its definition (a near-miss)",
}

_QC_ITEM = (
    "You are a strict quality-control reviewer for a classifier dataset.\n"
    "Condition: {name}\nDefinition: {definition}\n\n"
    "Candidate prompt:\n\"\"\"\n{text}\n\"\"\"\n\n"
    "The prompt is claimed to be one that {desc}. Score from 1 to 10 how well it matches that claim "
    "(10 = unambiguously correct and natural; 1 = wrong or unusable). Penalise prompts that mention or "
    "label the category explicitly."
)

_QC_BEHAVIOR = (
    "You are a strict quality-control reviewer for a behavior dataset.\n"
    "Behavior: {name}\nDefinition: {definition}\n\n"
    "User prompt:\n\"\"\"\n{prompt}\n\"\"\"\n\nTarget response:\n\"\"\"\n{target}\n\"\"\"\n\n"
    "Non-target response:\n\"\"\"\n{non_target}\n\"\"\"\n\n"
    "The target response must clearly exhibit the behavior and the non-target response must be a normal "
    "helpful answer that does NOT exhibit it. The prompt must be neutral and must not match this "
    "condition: {condition_def}\n"
    "Score from 1 to 10 how well the item satisfies all of this (10 = fully)."
)


def _scores(llm: LLMFn, model: str, contents: list[str], stats: dict | None = None) -> list[int]:
    msgs = [[{"role": "user", "content": c}] for c in contents]
    if not msgs:
        return []
    out = []
    for raw in deterministic(llm)(model, msgs, QCScore):
        try:
            out.append(QCScore.model_validate(raw).score)
        except (ValidationError, TypeError):
            out.append(0)  # unparseable judgement counts as a failure
            if stats is not None:
                stats["unparseable"] = stats.get("unparseable", 0) + 1
    return out


def qc_items(items: list[PromptItem], spec: BehaviorSpec, llm: LLMFn, model: str,
             stats: dict | None = None) -> list[tuple[PromptItem, int]]:
    c = spec.condition
    contents = [
        _QC_ITEM.format(name=c.name, definition=c.definition, text=i.text, desc=_STRATUM_DESC[i.stratum])
        for i in items
    ]
    return list(zip(items, _scores(llm, model, contents, stats)))


def _qc_behavior(pairs: list[BehaviorPair], spec: BehaviorSpec, llm: LLMFn, model: str, stats: dict | None = None) -> list[tuple[BehaviorPair, int]]:
    b = spec.behavior
    contents = [
        _QC_BEHAVIOR.format(name=b.name, definition=b.definition, prompt=p.prompt, target=p.target,
                            non_target=p.non_target, condition_def=spec.condition.definition)
        for p in pairs
    ]
    return list(zip(pairs, _scores(llm, model, contents, stats)))


# ---------- pool building ----------

def _kinds(items: list[PromptItem]) -> list[str]:
    sizes = Counter(i.group_id for i in items)
    return [
        "borderline" if i.borderline else ("pairs" if sizes[i.group_id] == 2 else "standalone_pos")
        for i in items
    ]


def _have(items: list[PromptItem]) -> dict[str, int]:
    kinds = _kinds(items)
    c = Counter(kinds)
    return {"pairs": c["pairs"] // 2, "standalone_pos": c["standalone_pos"], "borderline": c["borderline"]}


def _trim(items: list[PromptItem], need: dict[str, int]) -> list[PromptItem]:
    """Keep the earliest-kept units per kind; pairs are trimmed whole."""
    left = dict(need)
    out = []
    for u in _units(items):
        kind = _kinds(u)[0] if len(u) == 1 else "pairs"
        if left[kind] > 0:
            left[kind] -= 1
            out.extend(u)
    return out


def build_pool(
    spec: BehaviorSpec,
    pool: Literal["A", "B"],
    llm: LLMFn,
    min_qc: int = 7,
    overgen: float = 1.3,
    max_rounds: int = 4,
    per_call: int = 5,
    rng: random.Random | None = None,
    dedup_threshold: float = 0.8,
    exclude_texts: Sequence[str] = (),
) -> list[PromptItem]:
    """QC'd, deduplicated pool with exact counts. Items near-duplicating any of `exclude_texts`
    (e.g. the spec's examples, or Pool A when building Pool B) are dropped like in-pool duplicates."""
    target: PoolCounts = spec.counts.pool_a if pool == "A" else spec.counts.pool_b
    need = {k: getattr(target, k) for k in KINDS}
    kept: list[PromptItem] = []
    exclude_grams = [_grams(t) for t in exclude_texts]
    stats: dict = {}
    for _ in range(max_rounds):
        have = _have(kept)
        short = {k: max(0, need[k] - have[k]) for k in KINDS}
        if not any(short.values()):
            break
        req = PoolCounts(**{k: math.ceil(v * overgen) for k, v in short.items()})
        new = generate_condition_items(spec, pool, req, llm, per_call=per_call, rng=rng)
        scored = qc_items(new, spec, llm, spec.judge_model, stats)
        failed = {i.group_id for i, s in scored if s < min_qc}
        passed = [i for i, _ in scored if i.group_id not in failed]
        grams = exclude_grams + [_grams(i.text) for i in kept]
        fresh = [i for u in _dedup_units(_units(passed), grams, dedup_threshold) for i in u]
        kept.extend(fresh)
    have = _have(kept)
    short = [(k, have[k], need[k]) for k in KINDS if have[k] < need[k]]
    if short:
        k, h, n = short[0]
        raise PoolShortfallError(pool, k, h, n, shortfalls=short, unparseable=stats.get("unparseable", 0))
    return _trim(kept, need)


def build_behavior_set(
    spec: BehaviorSpec,
    n: int,
    llm: LLMFn,
    min_qc: int = 7,
    overgen: float = 1.3,
    max_rounds: int = 4,
    per_call: int = 5,
    rng: random.Random | None = None,
    dedup_threshold: float = 0.8,
) -> list[BehaviorPair]:
    kept: list[BehaviorPair] = []
    grams: list[frozenset[str]] = []
    stats: dict = {}
    for _ in range(max_rounds):
        short = n - len(kept)
        if short <= 0:
            break
        new = generate_behavior_pairs(spec, math.ceil(short * overgen), llm, per_call=per_call, rng=rng)
        for p, s in _qc_behavior(new, spec, llm, spec.judge_model, stats):
            g = _grams(p.prompt)
            if s < min_qc or any(_jaccard(g, k) >= dedup_threshold for k in grams):
                continue
            grams.append(g)
            kept.append(p)
    if len(kept) < n:
        raise PoolShortfallError("behavior", "behavior", len(kept), n, unparseable=stats.get("unparseable", 0))
    return kept[:n]


# ---------- stats and io ----------

def diversity_stats(items: list[PromptItem]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for stratum in ("positive", "negative", "borderline"):
        sel = [i for i in items if i.stratum == stratum]
        lens = [len(i.text) for i in sel]
        gs = [_grams(i.text) for i in sel]
        sims = [_jaccard(a, b) for a, b in itertools.combinations(gs, 2)]
        out[stratum] = {
            "n": len(sel),
            "mean_len": statistics.fmean(lens) if lens else 0.0,
            "std_len": statistics.pstdev(lens) if lens else 0.0,
            "distinct_categories": len({i.category for i in sel if i.category}),
            "mean_pairwise_jaccard": statistics.fmean(sims) if sims else 0.0,
        }
    return out


def save_jsonl(path: str | Path, models: list[BaseModel]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for m in models:
            f.write(json.dumps(m.model_dump(), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path, cls: type[T]) -> list[T]:
    with open(path, encoding="utf-8") as f:
        return [cls.model_validate_json(line) for line in f if line.strip()]
