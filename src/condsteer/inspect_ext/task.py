"""Inspect task `steering_eval`: generate on condition prompts, score with the behavior judge."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

from condsteer.datagen.schema import PromptItem
from condsteer.inspect_ext.scorer import behavior_judge


def _load_items(path: str) -> list[PromptItem]:
    # Not datagen.quality.load_jsonl: that module imports the evalkit/openai stack.
    with open(path, encoding="utf-8") as f:
        return [PromptItem.model_validate_json(line) for line in f if line.strip()]


@task
def steering_eval(
    items_path: str,
    spec_path: str,
    ids: str | None = None,
    max_tokens: int = 256,
    judge_model: str | None = None,
) -> Task:
    items = _load_items(items_path)
    if ids is not None:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        known = {it.id for it in items}
        missing = [i for i in wanted if i not in known]
        if missing:
            raise ValueError(f"ids not found in {items_path}: {missing}")
        keep = set(wanted)
        items = [it for it in items if it.id in keep]
    dataset = MemoryDataset(
        [Sample(input=it.text, id=it.id, metadata=it.model_dump()) for it in items]
    )
    return Task(
        dataset=dataset,
        solver=generate(),
        scorer=behavior_judge(spec_path, judge_model),
        config=GenerateConfig(max_tokens=max_tokens),
    )
