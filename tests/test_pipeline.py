"""Integration tests on a tiny random GPT-2: plumbing, hooks, save/load, evaluators."""

import pytest
import torch

from activation_steering.activations import collect_activations
from activation_steering.discovery import SteeringVectorSet, discover_directions, validate_directions
from activation_steering.evaluation import KeywordEvaluator, collateral_metrics, damage_score
from activation_steering.intervention import Intervention, generate_with_intervention
from activation_steering.experiments import _spearman

TEXTS = ["The weather is nice today.", "I dislike rainy days a lot.", "Cats sleep."]


def test_collect_activations_shape(tiny_wrapper):
    acts = collect_activations(tiny_wrapper, TEXTS, pooling="mean_tokens", batch_size=2)
    assert acts.shape == (3, tiny_wrapper.num_layers, tiny_wrapper.hidden_size)
    assert acts.dtype == torch.float32
    acts_last = collect_activations(tiny_wrapper, TEXTS, pooling="last_token", batch_size=2)
    assert acts_last.shape == acts.shape
    assert not torch.allclose(acts, acts_last)


def test_batching_does_not_change_activations(tiny_wrapper):
    """Padding-aware pooling: batched and one-by-one collection must agree."""
    batched = collect_activations(tiny_wrapper, TEXTS, pooling="mean_tokens", batch_size=3)
    single = torch.cat(
        [collect_activations(tiny_wrapper, [t], pooling="mean_tokens", batch_size=1) for t in TEXTS]
    )
    assert torch.allclose(batched, single, atol=1e-4)


def test_hook_steers_downstream_computation_and_is_removed(tiny_wrapper):
    layer = 0
    v = torch.randn(tiny_wrapper.hidden_size)
    vn = v / v.norm()
    inputs = tiny_wrapper.tokenize(["hello world"])

    with torch.no_grad():
        base = tiny_wrapper.model(**inputs, output_hidden_states=True)

    # Capture what the *next* block actually receives, to verify the
    # modified tensor is what flows downstream. (transformers v5 records
    # output_hidden_states BEFORE user forward hooks run, so
    # hidden_states[layer + 1] shows pre-intervention values and cannot
    # be used to observe the hook.)
    received = {}

    def capture(_m, args, _kwargs, _out):
        received["h"] = args[0].detach().clone()

    cap = tiny_wrapper.get_block(layer + 1).register_forward_hook(capture, with_kwargs=True)
    try:
        with Intervention(tiny_wrapper, v, layers=layer, alpha=1.0, mode="ablate"):
            with torch.no_grad():
                steered = tiny_wrapper.model(**inputs, output_hidden_states=True)
    finally:
        cap.remove()

    # The next block received the ablated stream: projection along v gone.
    assert float((received["h"].float() @ vn).abs().max()) == pytest.approx(0.0, abs=1e-4)
    # Downstream computation and logits changed.
    assert not torch.allclose(base.logits, steered.logits, atol=1e-5)
    # The recorded entry at the hooked layer shows the PRE-hook value (v5 behavior).
    assert torch.allclose(base.hidden_states[layer + 1], steered.hidden_states[layer + 1], atol=1e-6)

    # hook removed on exit: model is back to baseline
    with torch.no_grad():
        after = tiny_wrapper.model(**inputs, output_hidden_states=True)
    assert torch.allclose(base.logits, after.logits, atol=1e-6)


def test_alpha_zero_is_noop(tiny_wrapper):
    out_plain = generate_with_intervention(tiny_wrapper, "Once upon", vector=None, alpha=0.0, max_new_tokens=8)
    v = torch.randn(tiny_wrapper.hidden_size)
    out_zero = generate_with_intervention(
        tiny_wrapper, "Once upon", vector=v, layer=0, alpha=0.0, max_new_tokens=8
    )
    assert out_plain == out_zero


def test_generation_with_intervention_runs_multi_layer(tiny_wrapper):
    v = torch.randn(tiny_wrapper.hidden_size)
    out = generate_with_intervention(
        tiny_wrapper, "Once upon", vector=v, layer="all", alpha=1.0, mode="ablate", max_new_tokens=8
    )
    assert isinstance(out, str)


def test_end_to_end_discovery_and_saving(tiny_wrapper, tmp_path):
    pos = ["great wonderful fantastic", "amazing lovely day", "superb exciting news", "delightful happy time"]
    neg = ["terrible awful dreadful", "horrible gloomy day", "dire upsetting news", "miserable sad time"]
    pos_acts = collect_activations(tiny_wrapper, pos)
    neg_acts = collect_activations(tiny_wrapper, neg)
    directions, norms = discover_directions(pos_acts, neg_acts)
    stats = validate_directions(directions, pos_acts, neg_acts)  # in-sample; plumbing test only
    assert len(stats) == tiny_wrapper.num_layers

    vs = SteeringVectorSet(
        directions=directions, diff_norms=norms,
        model_name=tiny_wrapper.model_name, hidden_size=tiny_wrapper.hidden_size,
        num_layers=tiny_wrapper.num_layers, pooling="mean_tokens",
        metadata={"test": True}, validation=stats,
    )
    path = tmp_path / "v.pt"
    vs.save(path)
    assert (tmp_path / "v.pt.json").exists()

    loaded = SteeringVectorSet.load(path, expect_model=tiny_wrapper.model_name)
    assert torch.allclose(loaded.directions, directions)
    loaded.check_compatible(tiny_wrapper)

    with pytest.raises(ValueError, match="discovered on model"):
        SteeringVectorSet.load(path, expect_model="some-other-model")

    out = generate_with_intervention(
        tiny_wrapper, "The news today is", vector=loaded, layer=1, alpha=1.0, max_new_tokens=8
    )
    assert isinstance(out, str)


def test_keyword_evaluator():
    ev = KeywordEvaluator(["great", "amazing"])
    assert ev.score("", "this is great truly amazing stuff") == pytest.approx(2 / 6)
    assert ev.score("", "nothing here") == 0.0


def test_collateral_metrics_and_damage():
    m = collateral_metrics("the cat sat on the mat", "the cat sat on the mat")
    assert m["length_change"] == 0.0 and m["empty"] == 0.0
    assert m["similarity_to_baseline"] == 1.0
    m_empty = collateral_metrics("some text here", "")
    assert m_empty["empty"] == 1.0
    assert damage_score(m_empty) > damage_score(m)
    m_rep = collateral_metrics("a b c d e f", "x y x y x y x y x y")
    assert m_rep["repetition_increase"] > 0


def test_spearman():
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert _spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert abs(_spearman([1, 2, 3, 4], [1, 1, 1, 1])) < 1e-9
