"""Behavior specification schema for conditional steering."""
from pathlib import Path

import yaml
from pydantic import BaseModel


class ConditionSpec(BaseModel):
    name: str
    definition: str
    positive_examples: list[str]
    negative_examples: list[str]
    borderline_examples: list[str]


class BehaviorDef(BaseModel):
    name: str
    definition: str
    target_example: str
    non_target_example: str


class PoolCounts(BaseModel):
    """positives = pairs + standalone_pos; negatives = pairs + borderline."""

    pairs: int
    standalone_pos: int
    borderline: int


class Counts(BaseModel):
    pool_a: PoolCounts = PoolCounts(pairs=240, standalone_pos=60, borderline=60)
    pool_b: PoolCounts = PoolCounts(pairs=80, standalone_pos=20, borderline=20)
    behavior: int = 200
    external_pos: int = 200
    external_neg: int = 200


class BehaviorSpec(BaseModel):
    name: str
    condition: ConditionSpec
    behavior: BehaviorDef
    model: str
    generator_model: str
    pool_b_generator_model: str
    judge_model: str
    counts: Counts = Counts()


def load_spec(path: str | Path) -> BehaviorSpec:
    with open(path) as f:
        return BehaviorSpec.model_validate(yaml.safe_load(f))
