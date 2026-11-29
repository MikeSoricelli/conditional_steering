import torch
import torch.nn.functional as F

from condsteer.steering.condition import (
    ConditionConfig,
    condition_scores,
    fires,
    search_condition,
)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def _synthetic(sign=1.0, n=40, L=4, d=8, sep_layer=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    vec = _unit(torch.randn(L, d, generator=g))
    labels = torch.zeros(n, dtype=torch.bool)
    labels[: n // 2] = True
    acts = torch.randn(n, L, d, generator=g) * 0.3
    # only sep_layer carries signal along vec
    shift = torch.where(labels, torch.tensor(sign * 5.0), torch.tensor(-sign * 5.0))
    acts[:, sep_layer] += shift[:, None] * vec[sep_layer]
    return acts, labels, vec


def test_scores_are_cosine():
    acts, _, vec = _synthetic()
    s = condition_scores(acts, vec)
    assert s.shape == (acts.shape[0], acts.shape[1])
    expected = F.cosine_similarity(acts[3, 1], vec[1], dim=0)
    assert torch.allclose(s[3, 1], expected, atol=1e-6)


def test_search_finds_separating_layer():
    acts, labels, vec = _synthetic()
    cfg = search_condition(acts, labels, vec)
    assert cfg.layer == 2
    assert cfg.f1 == 1.0
    assert cfg.direction == ">"


def test_search_picks_less_than_direction():
    acts, labels, vec = _synthetic(sign=-1.0)
    cfg = search_condition(acts, labels, vec)
    assert cfg.direction == "<"
    assert cfg.f1 == 1.0


def test_search_respects_layers_arg():
    acts, labels, vec = _synthetic()
    cfg = search_condition(acts, labels, vec, layers=[0, 2])
    assert cfg.layer == 2


def test_fires_matches_config():
    scores = torch.tensor([-0.5, 0.0, 0.2, 0.9])
    cfg = ConditionConfig(layer=0, threshold=0.1, direction=">", f1=1.0)
    assert torch.equal(fires(scores, cfg), scores > 0.1)
    cfg_lt = ConditionConfig(layer=0, threshold=0.1, direction="<", f1=1.0)
    assert torch.equal(fires(scores, cfg_lt), scores < 0.1)


def test_config_roundtrip_json():
    import json

    cfg = ConditionConfig(layer=3, threshold=0.25, direction="<", f1=0.8)
    d = json.loads(json.dumps(cfg.to_dict()))
    assert ConditionConfig.from_dict(d) == cfg


def test_search_imbalanced_perfect_separation():
    n, L, d = 100, 2, 4
    vec = torch.zeros(L, d)
    vec[:, 0] = 1.0
    acts = torch.randn(n, L, d) * 0.01
    acts[:, :, 0] = torch.linspace(0.0, 0.5, n)[:, None]  # uninformative-ish
    acts[:, 1, 0] = 1.0
    acts[:, 1, 1] = torch.linspace(-0.5, 0.5, n)  # cosine increases with index
    labels = torch.zeros(n, dtype=torch.bool)
    labels[-1] = True
    cfg = search_condition(acts, labels, vec, layers=[1])
    assert cfg.f1 == 1.0
    assert cfg.direction == ">"


def test_tie_break_lowest_layer():
    acts, labels, vec = _synthetic()
    # layer 3 separates even more strongly (larger margin) than layer 1; both perfect
    acts = acts.clone()
    vec = vec.clone()
    vec[1] = vec[2]
    acts[:, 1] = acts[:, 2]
    acts[:, 3] = acts[:, 2] * 2
    vec[3] = vec[2]
    cfg = search_condition(acts, labels, vec, layers=[1, 2, 3])
    assert cfg.f1 == 1.0
    assert cfg.layer == 1


def test_zero_positive_predictions_f1_zero():
    n, L, d = 6, 1, 3
    acts = torch.ones(n, L, d)  # constant scores -> no strict > or < predictions
    vec = torch.ones(L, d)
    labels = torch.tensor([True, False, True, False, False, True])
    cfg = search_condition(acts, labels, vec)
    assert cfg.f1 == 0.0


def test_from_dict_rejects_bad_direction():
    import pytest

    with pytest.raises(ValueError):
        ConditionConfig.from_dict({"layer": 0, "threshold": 0.0, "direction": "=", "f1": 0.0})


def test_empty_layers_raises():
    import pytest

    acts, labels, vec = _synthetic()
    with pytest.raises(ValueError):
        search_condition(acts, labels, vec, layers=[])
