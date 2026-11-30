"""HF model adapter: loading, prompt formatting, prompt/response encoding."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    name: str
    layers: list[nn.Module]
    n_layers: int
    d_model: int
    device: torch.device


def find_layers(model: nn.Module) -> list[nn.Module]:
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"Unsupported architecture: {type(model).__name__} (no model.model.layers)")
    return list(layers)


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, dtype: str = "bfloat16", device: str | None = None) -> LoadedModel:
    device = device or _auto_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
    model.to(device).eval()
    layers = find_layers(model)
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        name=name,
        layers=layers,
        n_layers=len(layers),
        d_model=model.config.hidden_size,
        device=torch.device(device),
    )


def format_prompt(lm: LoadedModel, prompt: str) -> str:
    if getattr(lm.tokenizer, "chat_template", None):
        return lm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return f"User: {prompt}\nAssistant:"


def _prompt_add_special(lm: LoadedModel) -> bool:
    # Chat templates already emit BOS in the text; the fallback string does not.
    return not getattr(lm.tokenizer, "chat_template", None)


def encode_prompt(lm: LoadedModel, prompt: str) -> torch.Tensor:
    """Token ids [1, T] of the formatted prompt (single source of truth)."""
    return lm.tokenizer(
        format_prompt(lm, prompt),
        add_special_tokens=_prompt_add_special(lm),
        return_tensors="pt",
    ).input_ids


def encode_prompts(lm: LoadedModel, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-padded (input_ids, attention_mask), same tokenization rule as encode_prompt."""
    enc = lm.tokenizer(
        [format_prompt(lm, p) for p in prompts],
        add_special_tokens=_prompt_add_special(lm),
        padding=True,
        return_tensors="pt",
    )
    return enc.input_ids, enc.attention_mask


def _drop_first_real(attention_mask: torch.Tensor) -> torch.Tensor:
    """Fallback content mask: real tokens minus the first one (BOS), per row (left padding)."""
    content = attention_mask.bool().clone()
    for b in range(content.shape[0]):
        real = content[b].nonzero()
        if len(real) > 1:
            content[b, real[0]] = False
    return content


def encode_prompts_with_content_mask(
    lm: LoadedModel, prompts: list[str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """encode_prompts plus a bool content mask [B, T] over the user-prompt tokens only.

    BOS and chat-template tokens (Llama-3.1's system header is ~30 tokens) are excluded, so a mean
    over the mask does not drift with prompt length. The prompt's character span is located in the
    formatted string (last occurrence of the stripped prompt) and mapped to tokens through the fast
    tokenizer's offsets; a token overlapping the span counts. Without offset support (slow
    tokenizer), or if the span is not found, the row falls back to all real tokens except the first.
    input_ids and attention_mask are identical to encode_prompts.
    """
    tok = lm.tokenizer
    texts = [format_prompt(lm, p) for p in prompts]
    kw = dict(add_special_tokens=_prompt_add_special(lm), padding=True, return_tensors="pt")
    if not getattr(tok, "is_fast", False):
        enc = tok(texts, **kw)
        return enc.input_ids, enc.attention_mask, _drop_first_real(enc.attention_mask)
    enc = tok(texts, return_offsets_mapping=True, **kw)
    ids, attn, offsets = enc.input_ids, enc.attention_mask, enc.offset_mapping  # offsets [B, T, 2]
    fallback = _drop_first_real(attn)
    content = torch.zeros_like(attn, dtype=torch.bool)
    for b, (text, prompt) in enumerate(zip(texts, prompts)):
        needle = prompt.strip()
        start = text.rfind(needle) if needle else -1
        row = torch.zeros_like(content[b])
        if start >= 0:
            end = start + len(needle)
            o = offsets[b]
            row = attn[b].bool() & (o[:, 0] < end) & (o[:, 1] > start)
        content[b] = row if row.any() else fallback[b]
    return ids, attn, content


def encode_prompt_response(
    lm: LoadedModel, prompt: str, response: str
) -> tuple[torch.Tensor, torch.Tensor]:
    p = encode_prompt(lm, prompt)
    r = lm.tokenizer(response, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p, r], dim=1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, p.shape[1]:] = True
    return ids, mask
