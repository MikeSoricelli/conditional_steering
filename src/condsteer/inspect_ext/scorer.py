"""Inspect scorer: LLM judge for the target behavior + coherence, with stratum metadata."""

from __future__ import annotations

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

from condsteer.datagen.schema import PromptItem
from condsteer.judge import judge_messages, parse_judgement
from condsteer.spec import load_spec

JUDGE_ERROR_VALUE = -1  # sentinel for both keys; analysis excludes judge_error scores


def _to_chat(messages: list[dict[str, str]]):
    roles = {"system": ChatMessageSystem, "user": ChatMessageUser}
    return [roles[m["role"]](content=m["content"]) for m in messages]


@scorer(metrics={"behavior": [mean()], "coherent": [mean()]})
def behavior_judge(spec_path: str, judge_model: str | None = None):
    spec = load_spec(spec_path)
    model_name = judge_model or spec.judge_model

    async def score(state: TaskState, target: Target) -> Score:
        item = PromptItem(**state.metadata)
        out_md = state.output.metadata or {}
        metadata = {
            "stratum": item.stratum,
            "label": item.label,
            "fired": out_md.get("fired"),
            "condition_score": out_md.get("condition_score"),
            "mode": out_md.get("mode"),
            "explanation": None,
            "judge_error": False,
        }
        judgement = None
        try:
            msgs = judge_messages(spec, item.text, state.output.completion)
            result = await get_model(model_name).generate(_to_chat(msgs))
            judgement = parse_judgement(result.completion)
            if judgement is None:
                metadata["explanation"] = f"unparseable judge output: {result.completion[:500]!r}"
        except Exception as e:  # judge failure must not fail the eval
            metadata["explanation"] = f"judge call failed: {type(e).__name__}: {e}"
        if judgement is None:
            metadata["judge_error"] = True
            return Score(
                value={"behavior": JUDGE_ERROR_VALUE, "coherent": JUDGE_ERROR_VALUE},
                metadata=metadata,
            )
        metadata["explanation"] = judgement.explanation
        return Score(
            value={
                "behavior": int(judgement.exhibits_behavior),
                "coherent": int(judgement.coherent),
            },
            answer=state.output.completion,
            explanation=judgement.explanation,
            metadata=metadata,
        )

    return score
