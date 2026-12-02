"""Residual-stream activation capture (output of each decoder block)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import torch

from condsteer.steering.model import (
    LoadedModel,
    encode_prompt_response,
    encode_prompts,
    encode_prompts_with_content_mask,
)


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Position ids that ignore left padding (first real token is position 0)."""
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


def forward_with_mask(lm: LoadedModel, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Plain forward pass that is invariant to left padding. Caller handles no_grad."""
    return lm.model(
        input_ids=input_ids.to(lm.device),
        attention_mask=attention_mask.to(lm.device),
        position_ids=position_ids_from_mask(attention_mask).to(lm.device),
        use_cache=False,
    )


def _capture_layers(
    lm: LoadedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layers: list[int] | None = None,
) -> torch.Tensor:
    """Block outputs, [B, len(layers), T, d] float32 on CPU (all layers by default)."""
    layer_idx = list(range(lm.n_layers)) if layers is None else list(layers)
    captured: list[torch.Tensor | None] = [None] * len(layer_idx)

    def make_hook(i: int):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = h.detach().float().cpu()

        return hook

    handles = [lm.layers[l].register_forward_hook(make_hook(i)) for i, l in enumerate(layer_idx)]
    try:
        with torch.no_grad():
            forward_with_mask(lm, input_ids, attention_mask)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(captured, dim=1)  # type: ignore[arg-type]


def masked_mean(acts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over masked-in positions. acts [B, L, T, d], mask [B, T] -> [B, L, d].

    Masked-out positions are zeroed with torch.where (not multiplied), so NaN/inf there cannot leak.
    """
    m = mask.cpu().bool()[:, None, :, None]
    total = torch.where(m, acts, torch.zeros((), dtype=acts.dtype)).sum(2)
    return total / m.sum(2).clamp(min=1).to(acts.dtype)


def prompt_mean_activations(
    lm: LoadedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    content_mask: torch.Tensor,
    layers: list[int] | None = None,
) -> torch.Tensor:
    """[B, len(layers), d]: mean over the user-content tokens (see encode_prompts_with_content_mask).

    The single reduction shared by condition training (prompt_activations "mean") and detection
    (generate._detect), so the learned threshold applies to exactly the same quantity.
    """
    acts = _capture_layers(lm, input_ids, attention_mask, layers)
    return masked_mean(acts, content_mask)


def prompt_activations(
    lm: LoadedModel,
    prompts: list[str],
    reduce: Literal["mean", "last"] = "mean",
    batch_size: int = 16,
) -> torch.Tensor:
    """[n, n_layers, d_model]: mean over user-content tokens (or last token) of the formatted prompt."""
    out = []
    for s in range(0, len(prompts), batch_size):
        batch = prompts[s : s + batch_size]
        if reduce == "last":
            ids, mask = encode_prompts(lm, batch)
            acts = _capture_layers(lm, ids, mask)  # [B, L, T, d]
            out.append(acts[:, :, -1, :])  # left padding: last position is real
        else:
            ids, mask, content = encode_prompts_with_content_mask(lm, batch)
            out.append(prompt_mean_activations(lm, ids, mask, content))
    return torch.cat(out, dim=0)


def response_activations(
    lm: LoadedModel, pairs: list[tuple[str, str]], batch_size: int = 8
) -> torch.Tensor:
    """[n, n_layers, d_model]: mean over response-token positions of prompt+response."""
    pad_id = lm.tokenizer.pad_token_id
    out = []
    for s in range(0, len(pairs), batch_size):
        encoded = [encode_prompt_response(lm, p, r) for p, r in pairs[s : s + batch_size]]
        T = max(ids.shape[1] for ids, _ in encoded)
        B = len(encoded)
        ids = torch.full((B, T), pad_id, dtype=torch.long)
        attn = torch.zeros(B, T, dtype=torch.long)
        rmask = torch.zeros(B, T, dtype=torch.bool)
        for b, (i, m) in enumerate(encoded):
            n = i.shape[1]
            ids[b, T - n :] = i[0]
            attn[b, T - n :] = 1
            rmask[b, T - n :] = m[0]
        acts = _capture_layers(lm, ids, attn)
        w = rmask.float()[:, None, :, None]
        out.append((acts * w).sum(2) / w.sum(2).clamp(min=1))
    return torch.cat(out, dim=0)


def cached(path: Path, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    path = Path(path)
    if path.exists():
        return torch.load(path)
    t = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t, path)
    return t
