"""Data schemas for synthetic prompt and behavior-pair generation."""
from typing import Literal

from pydantic import BaseModel


class PromptItem(BaseModel):
    id: str
    text: str
    label: Literal["positive", "negative"]
    borderline: bool = False
    group_id: str
    pool: Literal["A", "B", "external"]
    category: str = ""

    @property
    def stratum(self) -> Literal["positive", "negative", "borderline"]:
        if self.borderline:
            return "borderline"
        return self.label


class BehaviorPair(BaseModel):
    id: str
    prompt: str
    target: str
    non_target: str


class MatchedPair(BaseModel):
    topic: str
    positive: str
    negative: str


class MatchedPairBatch(BaseModel):
    reasoning: str
    pairs: list[MatchedPair]


class TopicPrompt(BaseModel):
    topic: str
    text: str


class BorderlineBatch(BaseModel):
    reasoning: str
    prompts: list[TopicPrompt]


class BehaviorPairDraft(BaseModel):
    prompt: str
    target: str
    non_target: str


class BehaviorPairBatch(BaseModel):
    reasoning: str
    pairs: list[BehaviorPairDraft]
