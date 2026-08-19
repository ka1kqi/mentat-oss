"""Tests for the literature-informed upgrades: pca_diff discovery,
response-token (prefix-masked) pooling, per-prompt distributions, and the
prompting-baseline condition."""

import pytest
import torch

from activation_steering.activations import collect_activations
from activation_steering.discovery import SteeringVectorSet, discover_directions
from activation_steering.evaluation import KeywordEvaluator
from activation_steering.experiments import (
    SweepRecord,
    evaluate_condition,
    generate_baselines,
    prompted_condition,
)


# ---- pca_diff -------------------------------------------------------------

def test_pca_diff_recovers_planted_direction():
    torch.manual_seed(0)
    hidden, n = 16, 100
    v_true = torch.zeros(hidden)
    v_true[5] = 1.0
    base = torch.randn(n, 1, hidden)
    pos = base + 2.0 * v_true + 0.1 * torch.randn(n, 1, hidden)
    neg = base.clone()
    directions, scales = discover_directions(pos, neg, method="pca_diff")
    assert directions.shape == (1, hidden)
    assert torch.allclose(directions.norm(dim=-1), torch.ones(1), atol=1e-4)
    assert directions[0] @ v_true > 0.95        # recovered and sign-aligned
    assert 1.5 < scales[0] < 2.5                # ~ mean paired difference along v


def test_pca_diff_robust_to_sign_flipped_pairs():
    """Label-noise sign flips cancel in the mean but not in the (sign-blind)
    principal component: with 35% flipped pairs, PCA recovers the direction
    better than the mean difference."""
    torch.manual_seed(1)
    hidden, n = 16, 60
    v_true = torch.zeros(hidden); v_true[3] = 1.0
    base = torch.randn(n, 1, hidden)
    signs = torch.ones(n, 1, 1)
    signs[: int(n * 0.35)] = -1.0  # 35% of pairs mislabeled
    pos = base + signs * (2.0 * v_true) + 0.3 * torch.randn(n, 1, hidden)
    neg = base.clone()
    d_mean, _ = discover_directions(pos, neg, method="mean_diff")
    d_pca, _ = discover_directions(pos, neg, method="pca_diff")
    assert abs(d_pca[0] @ v_true) > abs(d_mean[0] @ v_true)
    assert abs(d_pca[0] @ v_true) > 0.9


def test_pca_diff_requires_paired_data():
    with pytest.raises(ValueError, match="pairwise-aligned"):
        discover_directions(torch.randn(5, 1, 8), torch.randn(6, 1, 8), method="pca_diff")


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="unknown method"):
        discover_directions(torch.randn(4, 1, 8), torch.randn(4, 1, 8), method="magic")


def test_method_survives_save_load(tmp_path):
    d = torch.randn(2, 8); d = d / d.norm(dim=-1, keepdim=True)
    vs = SteeringVectorSet(
        directions=d, diff_norms=torch.ones(2), model_name="m", hidden_size=8,
        num_layers=2, pooling="mean_tokens", method="pca_diff",
    )
    vs.save(tmp_path / "v.pt")
    assert SteeringVectorSet.load(tmp_path / "v.pt").method == "pca_diff"


# ---- prefix-masked pooling ------------------------------------------------

def test_prefix_mask_excludes_prefix_tokens(tiny_wrapper):
    # With a single-token suffix, prefix-masked mean pooling must equal
    # last-token pooling (the suffix token is the only one pooled).
    full = "Hello world example story"
    prefix = "Hello world example"
    masked_mean = collect_activations(
        tiny_wrapper, [full], pooling="mean_tokens", mask_prefixes=[prefix]
    )
    last = collect_activations(tiny_wrapper, [full], pooling="last_token")
    assert torch.allclose(masked_mean, last, atol=1e-4)


def test_prefix_mask_changes_mean_pooling(tiny_wrapper):
    full = "Hello world this is a longer example"
    unmasked = collect_activations(tiny_wrapper, [full], pooling="mean_tokens")
    masked = collect_activations(
        tiny_wrapper, [full], pooling="mean_tokens", mask_prefixes=["Hello world"]
    )
    assert not torch.allclose(unmasked, masked, atol=1e-5)
    # empty prefix = no masking
    empty = collect_activations(
        tiny_wrapper, [full], pooling="mean_tokens", mask_prefixes=[""]
    )
    assert torch.allclose(unmasked, empty, atol=1e-6)


def test_prefix_mask_batched_matches_single(tiny_wrapper):
    texts = ["Hello world one two three", "The quick brown fox jumps over"]
    prefixes = ["Hello world", "The quick brown"]
    batched = collect_activations(
        tiny_wrapper, texts, pooling="mean_tokens", mask_prefixes=prefixes, batch_size=2
    )
    singles = torch.cat([
        collect_activations(tiny_wrapper, [t], pooling="mean_tokens", mask_prefixes=[p])
        for t, p in zip(texts, prefixes)
    ])
    assert torch.allclose(batched, singles, atol=1e-4)


def test_prefix_mask_rejects_full_cover(tiny_wrapper):
    with pytest.raises(ValueError, match="no tokens to pool"):
        collect_activations(
            tiny_wrapper, ["Hello world"], pooling="mean_tokens", mask_prefixes=["Hello world"]
        )


def test_prefix_mask_length_mismatch(tiny_wrapper):
    with pytest.raises(ValueError, match="mask_prefixes"):
        collect_activations(tiny_wrapper, ["a b c"], mask_prefixes=["a", "b"])


# ---- per-prompt distributions & prompted condition ------------------------

def test_improvement_stats():
    rec = SweepRecord(
        layer=0, alpha=1.0, mode="add", behavior_score=0, baseline_score=0,
        behavior_improvement=0, damage=0, objective=0,
        per_prompt_improvement=[0.2, -0.1, 0.4, 0.1],
    )
    s = rec.improvement_stats()
    assert s["min"] == -0.1 and s["max"] == 0.4
    assert s["median"] == pytest.approx(0.15)
    assert s["fraction_moved"] == 0.75
    empty = SweepRecord(
        layer=0, alpha=1.0, mode="add", behavior_score=0, baseline_score=0,
        behavior_improvement=0, damage=0, objective=0,
    )
    assert empty.improvement_stats() is None


def test_evaluate_condition_per_prompt(tiny_wrapper):
    prompts = ["Once upon a", "The weather is"]
    ev = KeywordEvaluator(["the"])
    baselines = generate_baselines(tiny_wrapper, prompts, max_new_tokens=6)
    b_scores = ev.score_many(prompts, baselines)
    v = torch.randn(tiny_wrapper.hidden_size)
    rec = evaluate_condition(
        tiny_wrapper, prompts, baselines, sum(b_scores) / 2, ev,
        vector=v, layer=0, alpha=1.0, mode="ablate", goal="increase",
        lambda_penalty=1.0, baseline_scores=b_scores, max_new_tokens=6,
    )
    assert len(rec.scores) == 2
    assert len(rec.per_prompt_improvement) == 2
    assert rec.improvement_stats() is not None


def test_prompted_condition(tiny_wrapper):
    prompts = ["Say something:", "Tell me:"]
    prompted = ["Be positive. Say something:", "Be positive. Tell me:"]
    ev = KeywordEvaluator(["the"])
    baselines = generate_baselines(tiny_wrapper, prompts, max_new_tokens=6)
    b_scores = ev.score_many(prompts, baselines)
    rec = prompted_condition(
        tiny_wrapper, prompted, baselines, sum(b_scores) / 2, ev,
        goal="increase", lambda_penalty=1.0, baseline_scores=b_scores, max_new_tokens=6,
    )
    assert rec.mode == "prompt"
    assert rec.alpha == 0.0 and rec.layer == -1
    assert len(rec.outputs) == 2 and len(rec.per_prompt_improvement) == 2
