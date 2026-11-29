import pytest
import torch

from condsteer.steering.model import (
    encode_prompt,
    encode_prompt_response,
    encode_prompts,
    find_layers,
)


def test_layers_found(tiny_model):
    assert tiny_model.n_layers == len(tiny_model.layers) > 0
    assert tiny_model.d_model == tiny_model.model.config.hidden_size


def test_left_padding(tiny_model):
    assert tiny_model.tokenizer.padding_side == "left"
    assert tiny_model.tokenizer.pad_token_id is not None


def test_response_mask(tiny_model):
    ids, mask = encode_prompt_response(tiny_model, "hi", "no way")
    n_resp = len(tiny_model.tokenizer("no way", add_special_tokens=False).input_ids)
    assert ids.shape == mask.shape and ids.shape[0] == 1
    assert mask.dtype == torch.bool
    assert int(mask.sum()) == n_resp
    pos = mask[0].nonzero().flatten()
    assert pos.tolist() == list(range(ids.shape[1] - n_resp, ids.shape[1]))
    prefix = encode_prompt(tiny_model, "hi")
    assert torch.equal(ids[0, : prefix.shape[1]], prefix[0])


def test_unknown_arch_raises():
    with pytest.raises(ValueError, match="Linear"):
        find_layers(torch.nn.Linear(2, 2))


def test_chat_template_single_bos(tiny_model):
    import copy
    import dataclasses

    tok = copy.deepcopy(tiny_model.tokenizer)
    tok.chat_template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}>{% endif %}"
    lm = dataclasses.replace(tiny_model, tokenizer=tok)
    p = encode_prompt(lm, "hi")
    assert p[0, 0].item() == tok.bos_token_id
    assert (p[0] == tok.bos_token_id).sum().item() == 1
    ids, mask = encode_prompt_response(lm, "hi", "no way")
    assert torch.equal(ids[0, : p.shape[1]], p[0])
    assert not mask[0, : p.shape[1]].any()
    batch, att = encode_prompts(lm, ["hi", "hi there friend"])
    assert batch.shape == att.shape
    assert (batch[:, :] == tok.bos_token_id).sum().item() == 2
    assert att[0, 0].item() == 0  # left padded
