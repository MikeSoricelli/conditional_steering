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


def encode_prompt_response(
    lm: LoadedModel, prompt: str, response: str
) -> tuple[torch.Tensor, torch.Tensor]:
    p = encode_prompt(lm, prompt)
    r = lm.tokenizer(response, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p, r], dim=1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, p.shape[1]:] = True
    return ids, mask
