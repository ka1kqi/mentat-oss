"""Pure-math tests: pooling, discovery, validation stats, intervention formula."""

import torch

from activation_steering.activations import _pool
from activation_steering.discovery import discover_directions, roc_auc, validate_directions
from activation_steering.intervention import apply_direction


def test_pool_last_token_right_padding():
    h = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    pooled = _pool(h, mask, "last_token")
    assert torch.equal(pooled[0], h[0, 2])  # last real token, not the pad
    assert torch.equal(pooled[1], h[1, 3])


def test_pool_last_token_left_padding():
    h = torch.arange(1 * 4 * 2, dtype=torch.float32).reshape(1, 4, 2)
    mask = torch.tensor([[0, 0, 1, 1]])
    pooled = _pool(h, mask, "last_token")
    assert torch.equal(pooled[0], h[0, 3])


def test_pool_mean_excludes_padding():
    h = torch.ones(1, 3, 2)
    h[0, 2] = 100.0  # padding position: must not contaminate the mean
    mask = torch.tensor([[1, 1, 0]])
    pooled = _pool(h, mask, "mean_tokens")
    assert torch.allclose(pooled, torch.ones(1, 2))


def test_discover_directions_recovers_planted_direction():
    torch.manual_seed(0)
    hidden, n = 16, 200
    v_true = torch.zeros(hidden)
    v_true[3] = 1.0
    base = torch.randn(n, 1, hidden)
    pos = base + 2.0 * v_true
    neg = base.clone()
    directions, norms = discover_directions(pos, neg)
    assert directions.shape == (1, hidden)
    assert torch.allclose(directions.norm(dim=-1), torch.ones(1), atol=1e-5)
    cos = directions[0] @ v_true
    assert cos > 0.95
    assert abs(norms[0] - 2.0) < 0.3


def test_validation_separates_planted_signal():
    torch.manual_seed(1)
    hidden = 8
    v = torch.zeros(hidden)
    v[0] = 1.0
    pos = torch.randn(50, 1, hidden) + 3.0 * v
    neg = torch.randn(50, 1, hidden)
    directions, _ = discover_directions(pos, neg)
    stats = validate_directions(directions, pos, neg)
    assert stats[0].separation > 1.0
    assert stats[0].roc_auc > 0.9
    assert stats[0].accuracy > 0.8
    assert stats[0].effect_size > 1.0


def test_roc_auc_bounds():
    assert roc_auc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert roc_auc(torch.tensor([0.0, 1.0]), torch.tensor([2.0, 3.0])) == 0.0
    assert roc_auc(torch.tensor([1.0]), torch.tensor([1.0])) == 0.5


def test_ablate_alpha1_removes_projection():
    torch.manual_seed(0)
    h = torch.randn(2, 5, 8)
    v = torch.randn(8)
    v = v / v.norm()
    h_new = apply_direction(h, v, alpha=1.0, mode="ablate")
    assert torch.allclose(h_new @ v, torch.zeros(2, 5), atol=1e-5)
    # orthogonal component untouched
    w = torch.randn(8)
    w = w - (w @ v) * v
    assert torch.allclose(h_new @ w, h @ w, atol=1e-4)


def test_ablate_partial_and_overshoot():
    h = torch.randn(1, 1, 4)
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    proj0 = float(h @ v)
    half = float(apply_direction(h, v, alpha=0.5, mode="ablate") @ v)
    over = float(apply_direction(h, v, alpha=2.0, mode="ablate") @ v)
    assert abs(half - 0.5 * proj0) < 1e-6
    assert abs(over + proj0) < 1e-6  # alpha=2 reflects the component


def test_add_mode_uses_scale():
    h = torch.zeros(1, 1, 4)
    v = torch.tensor([0.0, 1.0, 0.0, 0.0])
    h_new = apply_direction(h, v, alpha=0.5, mode="add", scale=10.0)
    assert torch.allclose(h_new[0, 0], torch.tensor([0.0, 5.0, 0.0, 0.0]))


def test_preserve_norm():
    torch.manual_seed(0)
    h = torch.randn(3, 4, 8)
    v = torch.randn(8)
    v = v / v.norm()
    h_new = apply_direction(h, v, alpha=1.0, mode="ablate", preserve_norm=True)
    assert torch.allclose(h_new.norm(dim=-1), h.norm(dim=-1), atol=1e-4)
