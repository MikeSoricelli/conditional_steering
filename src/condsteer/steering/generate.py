"""Batched generation with unconditional or conditional (CAST-style) activation steering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from condsteer.steering.activations import prompt_mean_activations
from condsteer.steering.condition import ConditionConfig, condition_scores, fires
from condsteer.steering.model import LoadedModel, encode_prompts_with_content_mask

Mode = Literal["none", "always", "conditional"]
MODES = ("none", "always", "conditional")


@dataclass
class SteeringConfig:
    """How to steer. `behavior_vector` [L, d] is already scaled; hooks add strength * vec[l]."""

    mode: Mode
    behavior_vector: Tensor | None
    behavior_layers: list[int]
    strength: float
    condition_vector: Tensor | None
    condition: ConditionConfig | None

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for name in ("behavior_vector", "condition_vector"):
            t = getattr(self, name)
            path = d / f"{name}.pt"
            if t is not None:
                torch.save(t.detach().cpu(), path)
            elif path.exists():
                path.unlink()
        meta = {
            "mode": self.mode,
            "behavior_layers": [int(l) for l in self.behavior_layers],
            "strength": float(self.strength),
            "condition": self.condition.to_dict() if self.condition is not None else None,
            "has_behavior_vector": self.behavior_vector is not None,
            "has_condition_vector": self.condition_vector is not None,
        }
        (d / "config.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "SteeringConfig":
        d = Path(directory)
        meta = json.loads((d / "config.json").read_text())
        if meta["mode"] not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {meta['mode']!r}")

        def tensor(name: str) -> Tensor | None:
            if not meta[f"has_{name}"]:
                return None
            return torch.load(d / f"{name}.pt", weights_only=True)

        cond = meta["condition"]
        return cls(
            mode=meta["mode"],
            behavior_vector=tensor("behavior_vector"),
            behavior_layers=[int(l) for l in meta["behavior_layers"]],
            strength=float(meta["strength"]),
            condition_vector=tensor("condition_vector"),
            condition=ConditionConfig.from_dict(cond) if cond is not None else None,
        )


@dataclass
class GenResult:
    text: str
    fired: bool
    condition_score: float | None


def _check_vector(name: str, vec: Tensor, lm: LoadedModel) -> None:
    if tuple(vec.shape) != (lm.n_layers, lm.d_model):
        raise ValueError(
            f"{name} must have shape {(lm.n_layers, lm.d_model)}, got {tuple(vec.shape)}"
        )


def _validate(lm: LoadedModel, cfg: SteeringConfig) -> None:
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {cfg.mode!r}")
    if cfg.mode in ("always", "conditional") and cfg.behavior_vector is None:
        raise ValueError(f"mode={cfg.mode!r} requires behavior_vector")
    if cfg.mode == "conditional" and (cfg.condition is None or cfg.condition_vector is None):
        raise ValueError("mode='conditional' requires condition and condition_vector")
    if cfg.mode == "none":
        return
    assert cfg.behavior_vector is not None
    _check_vector("behavior_vector", cfg.behavior_vector, lm)
    bad = [l for l in cfg.behavior_layers if not 0 <= l < lm.n_layers]
    if bad:
        raise ValueError(f"behavior_layers out of range [0, {lm.n_layers}): {bad}")
    if cfg.mode == "conditional":
        assert cfg.condition is not None and cfg.condition_vector is not None
        _check_vector("condition_vector", cfg.condition_vector, lm)
        if not 0 <= cfg.condition.layer < lm.n_layers:
            raise ValueError(
                f"condition.layer {cfg.condition.layer} out of range [0, {lm.n_layers})"
            )


def _detect(
    lm: LoadedModel, ids: Tensor, mask: Tensor, content: Tensor, cfg: SteeringConfig
) -> tuple[Tensor, list[float] | None]:
    """fired mask [B] (bool, CPU) and per-row condition scores (conditional mode only)."""
    B = ids.shape[0]
    if cfg.mode == "none":
        return torch.zeros(B, dtype=torch.bool), None
    if cfg.mode == "always":
        return torch.ones(B, dtype=torch.bool), None
    assert cfg.condition is not None and cfg.condition_vector is not None
    layer = cfg.condition.layer
    # Same reduction the condition vector was learned from: mean over user-content prompt tokens.
    acts = prompt_mean_activations(lm, ids, mask, content, layers=[layer])  # [B, 1, d]
    vec = cfg.condition_vector[layer : layer + 1].detach().float().cpu()  # [1, d]
    scores = condition_scores(acts, vec)[:, 0]  # [B]
    return fires(scores, cfg.condition), [float(s) for s in scores]


def _register_steering_hooks(
    lm: LoadedModel, cfg: SteeringConfig, fired: Tensor, handles: list
) -> None:
    """Attach steering hooks, appending each handle as soon as it exists (caller removes)."""
    assert cfg.behavior_vector is not None
    param = next(lm.model.parameters())
    row_mask = fired.to(device=lm.device, dtype=param.dtype)[:, None, None]  # [B, 1, 1]
    for l in cfg.behavior_layers:
        delta = (cfg.strength * cfg.behavior_vector[l]).to(device=lm.device, dtype=param.dtype)
        # [B, 1, d], computed once. Also added at left-pad positions, which is harmless:
        # pad positions are masked out of attention, so real tokens never read them.
        add = row_mask * delta

        def hook(_module, _inputs, output, add=add):
            h = output[0] if isinstance(output, tuple) else output
            if add.device != h.device or add.dtype != h.dtype:  # device_map / mixed dtype
                add = add.to(device=h.device, dtype=h.dtype)
            h = h + add
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            return h

        handles.append(lm.layers[l].register_forward_hook(hook))


def generate_steered(
    lm: LoadedModel,
    prompts: list[str],
    cfg: SteeringConfig,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    batch_size: int = 32,
) -> list[GenResult]:
    _validate(lm, cfg)
    do_sample = temperature > 0
    gen_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": lm.tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    results: list[GenResult] = []
    for s in range(0, len(prompts), batch_size):
        ids, mask, content = encode_prompts_with_content_mask(lm, prompts[s : s + batch_size])
        fired, scores = _detect(lm, ids, mask, content, cfg)
        handles: list = []
        try:
            if bool(fired.any()):
                _register_steering_hooks(lm, cfg, fired, handles)
            with torch.no_grad():
                out = lm.model.generate(
                    input_ids=ids.to(lm.device),
                    attention_mask=mask.to(lm.device),
                    **gen_kwargs,
                )
        finally:
            for h in handles:
                h.remove()
        texts = lm.tokenizer.batch_decode(out[:, ids.shape[1] :], skip_special_tokens=True)
        for b, text in enumerate(texts):
            results.append(
                GenResult(
                    text=text,
                    fired=bool(fired[b]),
                    condition_score=scores[b] if scores is not None else None,
                )
            )
    return results
