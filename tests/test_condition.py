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
