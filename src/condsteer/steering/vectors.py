"""Steering direction vectors from positive/negative activations ([n, L, d])."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F


def mean_diff(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    return F.normalize(pos.mean(0) - neg.mean(0), dim=-1)


def pca_direction(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    if pos.shape[0] == neg.shape[0]:
        diffs = pos - neg
    else:
        pooled = torch.cat([pos, neg], dim=0).mean(0)
        diffs = torch.cat([pos - pooled, neg - pooled], dim=0)
    ref = pos.mean(0) - neg.mean(0)  # [L, d]
    vecs = []
    for l in range(diffs.shape[1]):
        # Uncentered: the mean of the differences is the signal we want to keep.
        _, _, vh = torch.linalg.svd(diffs[:, l, :].float(), full_matrices=False)
        v = vh[0]
        if torch.dot(v, ref[l]) < 0:
            v = -v
        vecs.append(v)
    return F.normalize(torch.stack(vecs), dim=-1)


def compute_vector(
    pos: torch.Tensor, neg: torch.Tensor, method: Literal["mean_diff", "pca"]
) -> torch.Tensor:
    if method == "mean_diff":
        return mean_diff(pos, neg)
    if method == "pca":
        return pca_direction(pos, neg)
    raise ValueError(f"Unknown method: {method}")


def save_vector(path: Path, vec: torch.Tensor, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vec": vec, "meta": meta}, path)


def load_vector(path: Path) -> tuple[torch.Tensor, dict]:
    d = torch.load(Path(path))
    return d["vec"], d["meta"]
