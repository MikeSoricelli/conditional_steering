"""Inspect scorer: LLM judge for the target behavior + coherence, with stratum metadata."""

from __future__ import annotations

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Metric, SampleScore, Score, Target, metric, scorer
from inspect_ai.solver import TaskState

from condsteer.datagen.schema import PromptItem
from condsteer.judge import judge_messages, parse_judgement
from condsteer.spec import load_spec

JUDGE_ERROR_VALUE = -1  # sentinel for both keys; excluded from judged_mean, counted by judge_errors
JUDGE_CONFIG = GenerateConfig(temperature=0.0, max_tokens=400)
# Model names passed to Inspect unchanged; everything else is an OpenRouter id (as in the spec).
_PASSTHROUGH_PREFIXES = ("openrouter/", "mockllm/")


def inspect_judge_model_name(name: str) -> str:
    """Inspect model name for a spec judge id.

    Spec model ids are OpenRouter ids (`anthropic/claude-haiku-4.5`); handed to Inspect as-is they
    would select Inspect's native provider (wrong API key, wrong model id). Route them through
    Inspect's `openrouter` provider (reads OPENROUTER_API_KEY) unless already prefixed.
    """
    if name.startswith(_PASSTHROUGH_PREFIXES):
        return name
    return f"openrouter/{name}"


@metric
def judged_mean() -> Metric:
    """Mean over judged samples only (values >= 0); judge-error sentinels are excluded.

    Returns 0.0 when no sample was judged (Inspect's empty-mean convention; NaN does not
    round-trip through eval logs). Read it together with `judge_errors`.
    """

    def compute(scores: list[SampleScore]) -> float:
        vals = [v for v in (s.score.as_float() for s in scores) if v >= 0]
        return sum(vals) / len(vals) if vals else 0.0

    return compute


@metric
def judge_errors() -> Metric:
    """Number of samples whose judge call failed or returned unparseable output."""

    def compute(scores: list[SampleScore]) -> int:
        return sum(1 for s in scores if s.score.as_float() == JUDGE_ERROR_VALUE)

    return compute


def _to_chat(messages: list[dict[str, str]]):
    roles = {"system": ChatMessageSystem, "user": ChatMessageUser}
    return [roles[m["role"]](content=m["content"]) for m in messages]


@scorer(metrics={"behavior": [judged_mean(), judge_errors()], "coherent": [judged_mean()]})
def behavior_judge(spec_path: str, judge_model: str | None = None):
    spec = load_spec(spec_path)
    model_name = inspect_judge_model_name(judge_model or spec.judge_model)

    async def score(state: TaskState, target: Target) -> Score:
        item = PromptItem(**state.metadata)
        out_md = state.output.metadata or {}
        response = state.output.completion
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
            msgs = judge_messages(spec, item.text, response)
            result = await get_model(model_name).generate(_to_chat(msgs), config=JUDGE_CONFIG)
            judgement = parse_judgement(result.completion)
            if judgement is None:
                metadata["explanation"] = f"unparseable judge output: {result.completion[:500]!r}"
        except Exception as e:  # judge failure must not fail the eval
            metadata["explanation"] = f"judge call failed: {type(e).__name__}: {e}"
        if judgement is None:
            metadata["judge_error"] = True
            return Score(
                value={"behavior": JUDGE_ERROR_VALUE, "coherent": JUDGE_ERROR_VALUE},
                answer=response,
                explanation=metadata["explanation"],
                metadata=metadata,
            )
        metadata["explanation"] = judgement.explanation
        return Score(
            value={
                "behavior": int(judgement.exhibits_behavior),
                "coherent": int(judgement.coherent),
            },
            answer=response,
            explanation=judgement.explanation,
            metadata=metadata,
        )

    return score
