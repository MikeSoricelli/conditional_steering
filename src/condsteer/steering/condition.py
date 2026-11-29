"""Condition detection: cosine scoring against a condition vector and grid search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


@dataclass
class ConditionConfig:
    """Where and how to test whether the condition holds (JSON-serializable)."""

    layer: int
    threshold: float
    direction: Literal[">", "<"]
    f1: float

    def to_dict(self) -> dict:
        return {
            "layer": int(self.layer),
            "threshold": float(self.threshold),
            "direction": str(self.direction),
            "f1": float(self.f1),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConditionConfig":
        if d["direction"] not in (">", "<"):
            raise ValueError(f"direction must be '>' or '<', got {d['direction']!r}")
        return cls(
            layer=int(d["layer"]),
            threshold=float(d["threshold"]),
            direction=d["direction"],
            f1=float(d["f1"]),
        )


def condition_scores(acts: Tensor, vec: Tensor) -> Tensor:
    """Cosine similarity per layer. acts [n, L, d], vec [L, d] -> [n, L]."""
    a = acts / acts.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    v = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (a * v.unsqueeze(0)).sum(-1)


def fires(scores_at_layer: Tensor, cfg: ConditionConfig) -> Tensor:
    """Boolean mask [B] of where the condition is detected."""
    if cfg.direction == ">":
        return scores_at_layer > cfg.threshold
    return scores_at_layer < cfg.threshold


def search_condition(
    acts: Tensor,
    labels: Tensor,
    vec: Tensor,
    layers: list[int] | None = None,
    n_thresholds: int = 50,
) -> ConditionConfig:
    """Grid-search (layer, direction, threshold) maximizing F1 of `fires` vs `labels`.

    Positives are in-condition examples. Candidate thresholds are
    midpoints between adjacent sorted unique scores of that layer (exact search)
    when it has at most 2000 unique scores, otherwise `n_thresholds` interior
    quantiles of the scores (a single unique score is used as the threshold). F1 with zero predicted positives
    is 0. Tie-breaking among candidates with equal best F1: lowest layer first;
    within that layer, the candidate whose threshold has the largest margin
    (minimum absolute distance to any score at that layer); remaining ties keep
    the first found (direction ">" before "<", then lower threshold).
    """
    scores = condition_scores(acts, vec)
    labels = labels.bool()
    n_pos = int(labels.sum())
    layer_list = sorted(layers) if layers is not None else list(range(scores.shape[1]))
    if not layer_list:
        raise ValueError("layers must be non-empty")
    qs = torch.linspace(0, 1, n_thresholds + 2)[1:-1]

    best_key: tuple[float, float] | None = None  # (f1, margin) within best layer
    best: ConditionConfig | None = None
    eps = 1e-9
    for layer in layer_list:
        s = scores[:, layer]
        u = torch.unique(s)  # sorted
        if len(u) <= 2000:
            ts = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
        else:
            ts = torch.unique(torch.quantile(s, qs.to(s.dtype)))
        margins = (s[:, None] - ts[None, :]).abs().min(dim=0).values
        for direction in (">", "<"):
            pred = s[:, None] > ts[None, :] if direction == ">" else s[:, None] < ts[None, :]
            tp = (pred & labels[:, None]).sum(0).float()
            denom = pred.sum(0).float() + n_pos
            f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.zeros_like(tp))
            for i in range(len(ts)):
                key = (float(f1[i]), float(margins[i]))
                if best_key is None or key[0] > best_key[0] + eps or (
                    best is not None
                    and best.layer == layer
                    and abs(key[0] - best_key[0]) <= eps
                    and key[1] > best_key[1]
                ):
                    best_key = key
                    best = ConditionConfig(layer, float(ts[i]), direction, key[0])
    assert best is not None  # layer_list is non-empty
    return best
