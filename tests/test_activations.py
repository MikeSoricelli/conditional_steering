import pytest
import torch

from condsteer.steering.activations import (
    _capture_layers,
    cached,
    masked_mean,
    position_ids_from_mask,
    prompt_activations,
    response_activations,
)


def test_prompt_activations_shape(tiny_model):
    lm = tiny_model
    out = prompt_activations(lm, ["a", "bb cc", "hello there world"])
    assert out.shape == (3, lm.n_layers, lm.d_model)
    assert out.dtype == torch.float32 and out.device.type == "cpu"


def test_padding_invariance(tiny_model):
    lm = tiny_model
    long = "this is a much longer prompt " * 6
    alone = prompt_activations(lm, ["short"])
    batched = prompt_activations(lm, ["short", long], batch_size=2)
    assert torch.allclose(alone[0], batched[0], atol=1e-4)


@pytest.mark.parametrize("reduce", ["mean", "last"])
def test_padding_invariance_reduce(tiny_model, reduce):
    long = "this is a much longer prompt " * 6
    alone = prompt_activations(tiny_model, ["short"], reduce=reduce)
    batched = prompt_activations(tiny_model, ["short", long], reduce=reduce)
    assert torch.allclose(alone[0], batched[0], atol=1e-4)


def test_position_ids_from_mask():
    m = torch.tensor([[0, 0, 1, 1, 1]])
    assert position_ids_from_mask(m).tolist() == [[0, 0, 0, 1, 2]]


def test_response_activations_shape(tiny_model):
    lm = tiny_model
    out = response_activations(lm, [("hi", "there friend"), ("a longer prompt here", "ok")])
    assert out.shape == (2, lm.n_layers, lm.d_model)


def test_response_padding_invariance(tiny_model):
    pairs = [("hi", "there friend"), ("a much longer prompt here " * 4, "ok")]
    alone = response_activations(tiny_model, pairs[:1])
    batched = response_activations(tiny_model, pairs, batch_size=2)
    assert torch.allclose(alone[0], batched[0], atol=1e-4)


def test_cached_skips_recompute(tmp_path):
    p = tmp_path / "sub" / "x.pt"
    first = cached(p, lambda: torch.ones(2, 3))

    def boom():
        raise AssertionError("recomputed")

    second = cached(p, boom)
    assert torch.equal(first, second)


def test_prompt_mean_is_over_content_tokens_only(tiny_model):
    """The mean excludes BOS / chat-template tokens (they would make the score track prompt length)."""
    from condsteer.steering.model import encode_prompts_with_content_mask

    lm = tiny_model
    prompts = ["short", "this is a much longer prompt " * 3]
    ids, attn, content = encode_prompts_with_content_mask(lm, prompts)
    acts = _capture_layers(lm, ids, attn)
    w = content.float()[:, None, :, None]
    expected = (acts * w).sum(2) / w.sum(2)
    out = prompt_activations(lm, prompts, batch_size=2)
    assert torch.allclose(out, expected, atol=1e-5)
    all_tokens = masked_mean(acts, attn)
    assert not torch.allclose(out, all_tokens, atol=1e-3)  # non-vacuous: BOS/template are excluded


def test_masked_mean_ignores_nan_at_masked_positions():
    acts = torch.ones(1, 2, 3, 4)
    acts[0, :, 0, :] = float("nan")  # e.g. a pad position
    mask = torch.tensor([[0, 1, 1]])
    out = masked_mean(acts, mask)
    assert torch.isfinite(out).all() and torch.allclose(out, torch.ones(1, 2, 4))
