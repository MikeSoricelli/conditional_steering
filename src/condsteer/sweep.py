"""Behavior strength sweep: find the weakest `always`-mode steering that elicits the behavior."""

from __future__ import annotations

import logging

import pandas as pd
from torch import Tensor

from condsteer.datagen.generate import LLMFn
from condsteer.judge import judge_responses
from condsteer.spec import BehaviorSpec
from condsteer.steering.generate import SteeringConfig, generate_steered

logger = logging.getLogger(__name__)

COLUMNS = ["layers", "strength", "rate", "coherence", "n_judged", "n_errors", "passed"]


def select_strength(
    lm,
    spec: BehaviorSpec,
    behavior_vector: Tensor,
    prompts: list[str],
    layer_sets: list[list[int]],
    strengths: list[float],
    llm: LLMFn,
    target_rate: float = 0.9,
    min_coherence: float = 0.9,
    generate_fn=generate_steered,
    max_new_tokens: int = 256,
) -> tuple[list[int], float, pd.DataFrame]:
    """Evaluate `always` steering on every (layer_set, strength); pick the weakest passing config.

    `behavior_vector` must already be norm-scaled. Rates are over judged (non-None) responses; a
    config with no judged responses fails. Ties: smallest strength, fewest layers, earliest set.
    If nothing passes, returns the config with the highest rate * coherence and warns.
    """
    rows: list[dict] = []
    for idx, layers in enumerate(layer_sets):
        for strength in strengths:
            cfg = SteeringConfig(
                mode="always",
                behavior_vector=behavior_vector,
                behavior_layers=list(layers),
                strength=float(strength),
                condition_vector=None,
                condition=None,
            )
            gens = generate_fn(lm, prompts, cfg, max_new_tokens=max_new_tokens)
            judged = judge_responses(spec, prompts, [g.text for g in gens], llm)
            ok = [j for j in judged if j is not None]
            n = len(ok)
            rate = sum(j.exhibits_behavior for j in ok) / n if n else 0.0
            coh = sum(j.coherent for j in ok) / n if n else 0.0
            rows.append(
                {
                    "layers": ",".join(str(l) for l in layers),
                    "strength": float(strength),
                    "rate": rate,
                    "coherence": coh,
                    "n_judged": n,
                    "n_errors": len(judged) - n,
                    "passed": n > 0 and rate >= target_rate and coh >= min_coherence,
                    "_idx": idx,
                    "_nlayers": len(layers),
                }
            )
    df = pd.DataFrame(rows)
    passing = [r for r in rows if r["passed"]]
    if passing:
        best = min(passing, key=lambda r: (r["strength"], r["_nlayers"], r["_idx"]))
    else:
        best = min(
            rows,
            key=lambda r: (-(r["rate"] * r["coherence"]), r["strength"], r["_nlayers"], r["_idx"]),
        )
        logger.warning(
            "No config reached rate>=%s and coherence>=%s; falling back to layers=%s strength=%s "
            "(rate=%.2f, coherence=%.2f)",
            target_rate, min_coherence, best["layers"], best["strength"], best["rate"], best["coherence"],
        )
    table = df[COLUMNS].reset_index(drop=True)
    return list(layer_sets[best["_idx"]]), best["strength"], table
