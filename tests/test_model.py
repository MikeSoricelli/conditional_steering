import pytest
import torch

from condsteer.steering.model import (
    encode_prompt,
    encode_prompt_response,
    encode_prompts,
    encode_prompts_with_content_mask,
    find_layers,
    format_prompt,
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


def _content_text(lm, ids_row, mask_row):
    return lm.tokenizer.decode(ids_row[mask_row]).strip()


PROMPTS = ["hello there world", "a somewhat longer prompt about baking bread at home"]


def test_content_mask_covers_prompt_only(tiny_model):
    lm = tiny_model
    assert lm.tokenizer.chat_template  # tiny model: "<s>[INST] ... [/INST]"
    ids, attn, content = encode_prompts_with_content_mask(lm, PROMPTS)
    ref_ids, ref_attn = encode_prompts(lm, PROMPTS)
    assert torch.equal(ids, ref_ids) and torch.equal(attn, ref_attn)  # same tokens as generation
    assert content.dtype == torch.bool and content.shape == ids.shape
    assert not (content & ~attn.bool()).any()  # never a pad position
    for b, p in enumerate(PROMPTS):
        assert _content_text(lm, ids[b], content[b]) == p
        real = ids[b][attn[b].bool()]
        assert real[0].item() == lm.tokenizer.bos_token_id
        first_real = int(attn[b].nonzero()[0])
        assert not content[b, first_real]  # BOS excluded
        assert int(content[b].sum()) < int(attn[b].sum()) - 3  # template tokens excluded too


def test_content_mask_custom_template_and_whitespace(tiny_model):
    import copy
    import dataclasses

    tok = copy.deepcopy(tiny_model.tokenizer)
    tok.chat_template = (
        "{{ bos_token }}SYSTEM: be helpful and safe.\nUSER: "
        "{% for m in messages %}{{ m['content'] | trim }}{% endfor %}"
        "{% if add_generation_prompt %}\nASSISTANT:{% endif %}"
    )
    lm = dataclasses.replace(tiny_model, tokenizer=tok)
    ids, attn, content = encode_prompts_with_content_mask(lm, ["  padded prompt text  ", "hi"])
    assert _content_text(lm, ids[0], content[0]) == "padded prompt text"
    assert _content_text(lm, ids[1], content[1]) == "hi"
    assert "SYSTEM" not in format_prompt(lm, "x").split("USER:")[1]


def test_content_mask_fallback_without_offsets(tiny_model):
    import dataclasses

    class SlowTok:
        """Delegates to the fast tokenizer but reports no offset-mapping support."""

        is_fast = False

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __call__(self, *a, **kw):
            assert "return_offsets_mapping" not in kw
            return self._inner(*a, **kw)

    lm = dataclasses.replace(tiny_model, tokenizer=SlowTok(tiny_model.tokenizer))
    ids, attn, content = encode_prompts_with_content_mask(lm, PROMPTS)
    for b in range(len(PROMPTS)):
        first_real = int(attn[b].nonzero()[0])
        expected = attn[b].bool().clone()
        expected[first_real] = False
        assert torch.equal(content[b], expected)
