import torch
import torch.nn.functional as F

from condsteer.steering.vectors import (
    compute_vector,
    load_vector,
    mean_diff,
    pca_direction,
    save_vector,
)


def _data(n=200, L=2, d=8):
    g = torch.Generator().manual_seed(0)
    e0 = torch.zeros(d)
    e0[0] = 1
    pos = torch.randn(n, L, d, generator=g) + 3 * e0
    neg = torch.randn(n, L, d, generator=g) - 3 * e0
    return pos, neg, e0


def test_mean_diff_recovers_direction():
    pos, neg, e0 = _data()
    v = mean_diff(pos, neg)
    assert v.shape == (2, 8)
    for l in range(2):
        assert F.cosine_similarity(v[l], e0, dim=0) > 0.95
    assert torch.allclose(v.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_pca_sign_aligned():
    pos, neg, e0 = _data()
    v = pca_direction(pos, neg)
    for l in range(2):
        assert F.cosine_similarity(v[l], e0, dim=0) > 0.9
    assert torch.allclose(v.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_pca_unequal_n():
    pos, neg, e0 = _data()
    v = pca_direction(pos, neg[:150])
    assert v.shape == (2, 8)
    for l in range(2):
        assert F.cosine_similarity(v[l], e0, dim=0) > 0.9


def test_compute_vector_dispatch():
    pos, neg, _ = _data()
    assert torch.equal(compute_vector(pos, neg, "mean_diff"), mean_diff(pos, neg))
    assert torch.equal(compute_vector(pos, neg, "pca"), pca_direction(pos, neg))


def test_save_load_roundtrip(tmp_path):
    vec = torch.randn(2, 8)
    meta = {"model": "x", "layer": 3, "method": "pca"}
    p = tmp_path / "d" / "v.pt"
    save_vector(p, vec, meta)
    v2, m2 = load_vector(p)
    assert torch.equal(vec, v2) and m2 == meta
