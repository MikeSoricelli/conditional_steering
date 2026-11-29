import pytest
import torch

from condsteer.steering.model import encode_prompt_response, find_layers, format_prompt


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
    prefix = tiny_model.tokenizer(format_prompt(tiny_model, "hi"), return_tensors="pt").input_ids
    assert torch.equal(ids[0, : prefix.shape[1]], prefix[0])


def test_unknown_arch_raises():
    with pytest.raises(ValueError, match="Linear"):
        find_layers(torch.nn.Linear(2, 2))
