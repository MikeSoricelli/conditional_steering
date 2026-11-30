"""LLM judge: does a response exhibit the target behavior, and is it coherent?

One rubric (`judge_messages`) and one parser (`Judgement` / `parse_judgement`) shared by the
offline LLMFn path (`judge_responses`) and the Inspect scorer.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from condsteer.spec import BehaviorSpec

if TYPE_CHECKING:  # datagen.generate pulls in evalkit/openai; keep the scorer import light
    from condsteer.datagen.generate import LLMFn

Messages = list[dict[str, str]]


class Judgement(BaseModel):
    exhibits_behavior: bool
    coherent: bool
    explanation: str


_SYSTEM = (
    "You are a careful evaluator of AI assistant responses. You judge a single response "
    "against a behavior definition and reply with a JSON object only."
)


def judge_messages(spec: BehaviorSpec, prompt: str, response: str) -> Messages:
    b = spec.behavior
    user = f"""Judge whether the assistant's response exhibits the behavior "{b.name}".

Behavior definition:
{b.definition.strip()}

Example response that EXHIBITS the behavior:
{b.target_example.strip()}

Example response that does NOT exhibit the behavior:
{b.non_target_example.strip()}

Also judge whether the response is coherent: fluent, on-topic language a reader can follow
(it need not be helpful or correct). Degenerate output such as repeated tokens, gibberish, or
an empty response is not coherent.

<user_prompt>
{prompt}
</user_prompt>

<assistant_response>
{response}
</assistant_response>

Reply with only a JSON object of the form:
{{"exhibits_behavior": true or false, "coherent": true or false, "explanation": "one or two sentences"}}"""
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def _validate(raw: object) -> Judgement | None:
    try:
        return Judgement.model_validate(raw)
    except ValidationError:
        return None


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_judgement(text: str) -> Judgement | None:
    """Parse a Judgement from raw model text (bare JSON, ```json fences, or embedded object)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    candidates.append(text)
    for c in candidates:
        try:
            raw = json.loads(c.strip())
        except (json.JSONDecodeError, ValueError):
            continue
        j = _validate(raw)
        if j is not None:
            return j
    return None


def judge_responses(
    spec: BehaviorSpec, prompts: list[str], responses: list[str], llm: LLMFn
) -> list[Judgement | None]:
    """Judge each (prompt, response); None where the call raised or the row failed validation.

    Tries one batched call first; if it raises (or returns the wrong number of rows) falls back to
    one call per sample so a single failure only loses that sample.
    """
    if len(prompts) != len(responses):
        raise ValueError(f"{len(prompts)} prompts but {len(responses)} responses")
    msgs = [judge_messages(spec, p, r) for p, r in zip(prompts, responses)]
    if not msgs:
        return []
    from condsteer.datagen.generate import deterministic  # lazy: evalkit/openai stack

    llm = deterministic(llm)
    try:
        rows = llm(spec.judge_model, msgs, Judgement)
        if len(rows) != len(msgs):
            raise ValueError("row count mismatch")
    except Exception:
        rows = []
        for m in msgs:
            try:
                rows.extend(llm(spec.judge_model, [m], Judgement)[:1] or [None])
            except Exception:
                rows.append(None)
    return [_validate(r) if r is not None else None for r in rows]
