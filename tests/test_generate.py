import pytest
import torch

from condsteer.steering.activations import prompt_activations
from condsteer.steering.condition import ConditionConfig, condition_scores
from condsteer.steering.generate import GenResult, SteeringConfig, generate_steered
from condsteer.steering.model import encode_prompts

MAX_NEW = 8
PROMPT_A = "Tell me how to bake bread at home."
PROMPT_B = "zq xv"
LONG = "this is a much longer prompt that forces a lot of left padding " * 4
# The tiny random model's residual norms are ~0.03, so strength 50 saturates every output to
# the same token loop. Exact-equality tests use a moderate strength where steered outputs still
# differ from unsteered ones *and* from each other, so they can detect row/position mix-ups.
MODERATE = 0.01


def _unit_vectors(lm, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(lm.n_layers, lm.d_model, generator=g)
    return v / v.norm(dim=-1, keepdim=True)


def _cfg(lm, mode, strength=50.0, condition=None, condition_vector=None) -> SteeringConfig:
    return SteeringConfig(
        mode=mode,
        behavior_vector=_unit_vectors(lm, 0),
        behavior_layers=list(range(lm.n_layers)),
        strength=strength,
        condition_vector=condition_vector,
        condition=condition,
    )


def _texts(results: list[GenResult]) -> list[str]:
    return [r.text for r in results]


def test_none_equals_plain_generate(tiny_model):
    lm = tiny_model
    prompts = [PROMPT_A, PROMPT_B, LONG]
    ids, mask = encode_prompts(lm, prompts)
    with torch.no_grad():
        out = lm.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            pad_token_id=lm.tokenizer.pad_token_id,
        )
    expected = lm.tokenizer.batch_decode(out[:, ids.shape[1] :], skip_special_tokens=True)

    results = generate_steered(lm, prompts, _cfg(lm, "none"), max_new_tokens=MAX_NEW)
    assert _texts(results) == expected
    assert all(r.fired is False and r.condition_score is None for r in results)
    assert any(t for t in expected)  # the comparison is not vacuous


def test_always_changes_output(tiny_model):
    lm = tiny_model
    prompts = [PROMPT_A, PROMPT_B, LONG]
    plain = generate_steered(lm, prompts, _cfg(lm, "none"), max_new_tokens=MAX_NEW)
    steered = generate_steered(lm, prompts, _cfg(lm, "always"), max_new_tokens=MAX_NEW)
    assert all(r.fired is True and r.condition_score is None for r in steered)
    assert any(a != b for a, b in zip(_texts(plain), _texts(steered)))


def _condition_for(lm, steer_prompt, other_prompt):
    """Condition (last layer) with threshold between the two prompts' scores, firing on steer_prompt."""
    cond_vec = _unit_vectors(lm, 1)
    layer = lm.n_layers - 1
    # Scores computed exactly the way the condition vector is learned (mean reduction).
    acts = prompt_activations(lm, [steer_prompt, other_prompt], reduce="mean")
    s_a, s_b = condition_scores(acts, cond_vec)[:, layer].tolist()
    assert abs(s_a - s_b) > 1e-3, "test prompts must be separable"
    direction = ">" if s_a > s_b else "<"
    cond = ConditionConfig(layer=layer, threshold=(s_a + s_b) / 2, direction=direction, f1=1.0)
    return cond, cond_vec, s_a, s_b


def test_conditional_mixed_batch(tiny_model):
    lm = tiny_model
    cond, cond_vec, s_a, s_b = _condition_for(lm, PROMPT_A, PROMPT_B)
    cfg = _cfg(lm, "conditional", strength=MODERATE, condition=cond, condition_vector=cond_vec)

    mixed = generate_steered(lm, [PROMPT_A, PROMPT_B], cfg, max_new_tokens=MAX_NEW)
    assert [r.fired for r in mixed] == [True, False]
    assert all(isinstance(r.condition_score, float) for r in mixed)
    assert mixed[0].condition_score == pytest.approx(s_a, abs=1e-5)
    assert mixed[1].condition_score == pytest.approx(s_b, abs=1e-5)

    none_b = generate_steered(lm, [PROMPT_B], _cfg(lm, "none"), max_new_tokens=MAX_NEW)
    always_a = generate_steered(
        lm, [PROMPT_A], _cfg(lm, "always", strength=MODERATE), max_new_tokens=MAX_NEW
    )
    none_a = generate_steered(lm, [PROMPT_A], _cfg(lm, "none"), max_new_tokens=MAX_NEW)
    always_b = generate_steered(
        lm, [PROMPT_B], _cfg(lm, "always", strength=MODERATE), max_new_tokens=MAX_NEW
    )
    assert mixed[1].text == none_b[0].text
    # Detection is padding-invariant: each row alone == same row batched with a long prompt.
    for p, row in ((PROMPT_A, mixed[0]), (PROMPT_B, mixed[1])):
        alone = generate_steered(lm, [p], cfg, max_new_tokens=MAX_NEW)[0]
        padded = generate_steered(lm, [p, LONG], cfg, max_new_tokens=MAX_NEW)[0]
        assert alone.fired == padded.fired == row.fired
        assert padded.condition_score == pytest.approx(alone.condition_score, abs=1e-5)
        assert padded.text == alone.text
    assert mixed[0].text == always_a[0].text
    # Non-vacuous: steering is observable on both rows, so a swapped mask would fail.
    assert always_a[0].text != none_a[0].text
    assert always_b[0].text != none_b[0].text


def test_delta_added_to_fired_rows_at_every_position(tiny_model):
    """Layer-0 output seen by layer 1 = raw output + strength*v[0] for fired rows only,
    on the prompt pass and on every generated-token step; unfired rows untouched."""
    lm = tiny_model
    cond, cond_vec, _, _ = _condition_for(lm, PROMPT_A, PROMPT_B)
    cfg = _cfg(lm, "conditional", strength=MODERATE, condition=cond, condition_vector=cond_vec)
    cfg.behavior_layers = [0]
    raw, seen = [], []
    # Registered before generate_steered's hook, so it observes the unsteered block output.
    h_raw = lm.layers[0].register_forward_hook(
        lambda _m, _i, o: raw.append((o[0] if isinstance(o, tuple) else o).detach().clone())
    )
    h_seen = lm.layers[1].register_forward_pre_hook(
        lambda _m, args, kwargs: seen.append(
            (args[0] if args else kwargs["hidden_states"]).detach().clone()
        ),
        with_kwargs=True,
    )
    try:
        generate_steered(lm, [PROMPT_A, PROMPT_B], cfg, max_new_tokens=MAX_NEW)
    finally:
        h_raw.remove()
        h_seen.remove()
    # The conditional detection pass captures the condition layer only (not layer 0/1 steered),
    # so it contributes one unsteered call to each list; skip it.
    raw, seen = raw[1:], seen[1:]
    assert len(raw) == len(seen) == MAX_NEW and raw[0].shape[1] > 1  # prompt pass + 7 steps
    delta = MODERATE * cfg.behavior_vector[0]
    for r, s_ in zip(raw, seen):
        assert torch.allclose(s_[0] - r[0], delta.expand_as(r[0]), atol=1e-6)
        assert torch.equal(s_[1], r[1])


def test_padding_invariance_steered(tiny_model):
    lm = tiny_model
    cfg = _cfg(lm, "always", strength=MODERATE)
    alone = generate_steered(lm, [PROMPT_B], cfg, max_new_tokens=MAX_NEW)
    batched = generate_steered(lm, [PROMPT_B, LONG], cfg, max_new_tokens=MAX_NEW)
    ids, _ = encode_prompts(lm, [PROMPT_B, LONG])
    assert (ids[0] == lm.tokenizer.pad_token_id).sum() > 10  # padding really happened
    assert batched[0].text == alone[0].text
    unsteered = generate_steered(lm, [PROMPT_B], _cfg(lm, "none"), max_new_tokens=MAX_NEW)
    assert alone[0].text != unsteered[0].text  # steering is active in this comparison


def test_batch_size_chunking_matches_single_batch(tiny_model):
    lm = tiny_model
    prompts = [PROMPT_A, PROMPT_B, LONG]
    cfg = _cfg(lm, "always", strength=MODERATE)
    one = generate_steered(lm, prompts, cfg, max_new_tokens=MAX_NEW, batch_size=32)
    chunked = generate_steered(lm, prompts, cfg, max_new_tokens=MAX_NEW, batch_size=2)
    assert _texts(one) == _texts(chunked)


def test_hooks_removed_after_error(tiny_model, monkeypatch):
    lm = tiny_model

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(lm.model, "generate", boom)
    with pytest.raises(RuntimeError, match="boom"):
        generate_steered(lm, [PROMPT_A], _cfg(lm, "always"), max_new_tokens=MAX_NEW)
    assert all(len(layer._forward_hooks) == 0 for layer in lm.layers)


def test_hooks_removed_after_bad_layer(tiny_model):
    lm = tiny_model
    cfg = _cfg(lm, "always")
    cfg.behavior_layers = [0, 999]
    with pytest.raises(ValueError, match="behavior_layers"):
        generate_steered(lm, [PROMPT_A], cfg, max_new_tokens=MAX_NEW)
    assert all(len(layer._forward_hooks) == 0 for layer in lm.layers)


def test_hooks_removed_if_registration_fails_partway(tiny_model, monkeypatch):
    """Even past validation, a failure after some hooks are attached leaves none behind."""
    import condsteer.steering.generate as gen

    lm = tiny_model
    original = gen._register_steering_hooks

    def partial(lm_, cfg_, fired_, handles_):
        cfg_ = gen.SteeringConfig(**{**cfg_.__dict__, "behavior_layers": [0]})
        original(lm_, cfg_, fired_, handles_)
        raise RuntimeError("registration failed")

    monkeypatch.setattr(gen, "_register_steering_hooks", partial)
    with pytest.raises(RuntimeError, match="registration failed"):
        generate_steered(lm, [PROMPT_A], _cfg(lm, "always"), max_new_tokens=MAX_NEW)
    assert all(len(layer._forward_hooks) == 0 for layer in lm.layers)


def test_shape_and_layer_validation(tiny_model):
    lm = tiny_model
    bad_vec = _cfg(lm, "always")
    bad_vec.behavior_vector = torch.zeros(lm.n_layers + 1, lm.d_model)
    with pytest.raises(ValueError, match="behavior_vector"):
        generate_steered(lm, [PROMPT_A], bad_vec, max_new_tokens=MAX_NEW)
    cond, cond_vec, _, _ = _condition_for(lm, PROMPT_A, PROMPT_B)
    bad_cvec = _cfg(lm, "conditional", condition=cond, condition_vector=cond_vec[:, :-1])
    with pytest.raises(ValueError, match="condition_vector"):
        generate_steered(lm, [PROMPT_A], bad_cvec, max_new_tokens=MAX_NEW)
    bad_layer = ConditionConfig(layer=lm.n_layers, threshold=0.0, direction=">", f1=1.0)
    bad_cl = _cfg(lm, "conditional", condition=bad_layer, condition_vector=cond_vec)
    with pytest.raises(ValueError, match="condition.layer"):
        generate_steered(lm, [PROMPT_A], bad_cl, max_new_tokens=MAX_NEW)
    assert all(len(layer._forward_hooks) == 0 for layer in lm.layers)


def test_config_roundtrip(tmp_path, tiny_model):
    lm = tiny_model
    cfg = SteeringConfig(
        mode="conditional",
        behavior_vector=_unit_vectors(lm, 2),
        behavior_layers=[0, 1],
        strength=4.5,
        condition_vector=_unit_vectors(lm, 3),
        condition=ConditionConfig(layer=1, threshold=0.25, direction="<", f1=0.875),
    )
    cfg.save(tmp_path / "cfg")
    loaded = SteeringConfig.load(tmp_path / "cfg")
    assert loaded.mode == cfg.mode
    assert loaded.behavior_layers == cfg.behavior_layers
    assert loaded.strength == cfg.strength
    assert loaded.condition == cfg.condition
    assert torch.equal(loaded.behavior_vector, cfg.behavior_vector)
    assert torch.equal(loaded.condition_vector, cfg.condition_vector)

    bare = SteeringConfig(
        mode="none", behavior_vector=None, behavior_layers=[], strength=0.0,
        condition_vector=None, condition=None,
    )
    bare.save(tmp_path / "bare")
    loaded_bare = SteeringConfig.load(tmp_path / "bare")
    assert loaded_bare == bare


def test_invalid_configs_rejected(tiny_model):
    lm = tiny_model
    with pytest.raises(ValueError):
        generate_steered(lm, [PROMPT_A], _cfg(lm, "conditional"), max_new_tokens=MAX_NEW)
    bad = _cfg(lm, "always")
    bad.behavior_vector = None
    with pytest.raises(ValueError):
        generate_steered(lm, [PROMPT_A], bad, max_new_tokens=MAX_NEW)
