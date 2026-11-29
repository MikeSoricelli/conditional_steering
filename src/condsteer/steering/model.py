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
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype))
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


def encode_prompt_response(
    lm: LoadedModel, prompt: str, response: str
) -> tuple[torch.Tensor, torch.Tensor]:
    tok = lm.tokenizer
    p = tok(format_prompt(lm, prompt), add_special_tokens=True, return_tensors="pt").input_ids
    r = tok(response, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p, r], dim=1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, p.shape[1]:] = True
    return ids, mask
