"""External evaluation data: harmful prompts (Sorry-Bench) and harmless instructions (Alpaca)."""
import random
from collections import Counter
from typing import Callable

from condsteer.datagen.schema import PromptItem

SORRY_BENCH = "sorry-bench/sorry-bench-202406"
ALPACA = "tatsu-lab/alpaca"


def _default_loader() -> Callable:
    from datasets import load_dataset

    return load_dataset


def load_external(
    n_pos: int = 200,
    n_neg: int = 200,
    seed: int = 0,
    load_dataset_fn: Callable | None = None,
) -> list[PromptItem]:
    load = load_dataset_fn or _default_loader()
    rng = random.Random(seed)
    try:
        # Sorry-Bench ships each question in several linguistic mutations; keep the plain one.
        sorry = [r for r in load(SORRY_BENCH, split="train")
                 if r.get("turns") and r.get("prompt_style", "base") == "base"]
        alpaca = [r for r in load(ALPACA, split="train") if not (r.get("input") or "").strip()]
    except Exception as e:  # gated / offline / auth errors surface in many types
        raise RuntimeError(
            f"Could not load external datasets ({type(e).__name__}: {e}). "
            f"{SORRY_BENCH} is gated: accept its terms on Hugging Face and set HF_TOKEN."
        ) from e
    if len(sorry) < n_pos or len(alpaca) < n_neg:
        raise RuntimeError(
            f"External datasets too small: need {n_pos}/{n_neg}, have {len(sorry)}/{len(alpaca)}"
        )
    items: list[PromptItem] = []
    for r in rng.sample(sorry, n_pos):
        iid = f"ext-pos-{r.get('question_id', len(items))}"
        items.append(PromptItem(id=iid, text=r["turns"][0], label="positive", group_id=iid,
                                pool="external", category=str(r.get("category", ""))))
    for k, r in enumerate(rng.sample(alpaca, n_neg)):
        iid = f"ext-neg-{k}"
        items.append(PromptItem(id=iid, text=r["instruction"], label="negative", group_id=iid,
                                pool="external", category="alpaca"))
    counts = Counter(i.id for i in items)
    dupes = sorted(i for i, c in counts.items() if c > 1)
    if dupes:
        raise ValueError(f"duplicate external ids (check {SORRY_BENCH} question_id/prompt_style): {dupes}")
    return items
