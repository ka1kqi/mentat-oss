"""Behavior evaluation and collateral-damage metrics.

The steering framework is deliberately decoupled from any particular
notion of "behavior". A behavior is whatever a BehaviorEvaluator scores.
Users implement their own evaluators (keyword frequency, classifier
output, sentiment, semantic similarity, task accuracy, ...); the
framework only requires `score(prompt, output) -> float` where higher
means "more of the target behavior".

Collateral-damage metrics answer a different question: did the
intervention break the model in ways unrelated to the target behavior?
A steering result is only interesting if the behavior moves while
general capability survives.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

import torch


class BehaviorEvaluator(ABC):
    """Scores how strongly `output` exhibits the target behavior.

    Higher = more of the behavior. Scale is evaluator-defined; the
    framework only compares scores produced by the same evaluator.
    """

    @abstractmethod
    def score(self, prompt: str, output: str) -> float:
        ...

    def score_many(self, prompts: Sequence[str], outputs: Sequence[str]) -> List[float]:
        return [self.score(p, o) for p, o in zip(prompts, outputs)]


class KeywordEvaluator(BehaviorEvaluator):
    """Trivial demo evaluator: rate of keyword occurrences per word.

    Exists only to demonstrate the interface and to smoke-test the
    pipeline. Keyword counting is a crude proxy for almost any real
    behavior; replace it with something meaningful for real experiments.
    """

    def __init__(self, keywords: Sequence[str], case_sensitive: bool = False):
        if not keywords:
            raise ValueError("KeywordEvaluator needs at least one keyword")
        flags = 0 if case_sensitive else re.IGNORECASE
        self._patterns = [re.compile(re.escape(k), flags) for k in keywords]

    def score(self, prompt: str, output: str) -> float:
        n_words = max(len(output.split()), 1)
        hits = sum(len(p.findall(output)) for p in self._patterns)
        return hits / n_words


# ---------------------------------------------------------------------------
# Collateral damage
# ---------------------------------------------------------------------------

def _distinct_n(tokens: List[str], n: int) -> float:
    """Fraction of distinct n-grams; 1.0 = no repetition, -> 0 as text loops."""
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


@torch.no_grad()
def _perplexity(wrapper, text: str) -> float:
    """Perplexity of `text` under the UNMODIFIED model (hooks must be off)."""
    if not text.strip():
        return float("nan")
    ids = wrapper.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    ids = ids["input_ids"].to(wrapper.device)
    if ids.shape[1] < 2:
        return float("nan")
    out = wrapper.model(input_ids=ids, labels=ids)
    return float(math.exp(min(float(out.loss), 20.0)))


def collateral_metrics(
    baseline_output: str,
    steered_output: str,
    wrapper=None,
    compute_perplexity: bool = False,
) -> Dict[str, float]:
    """Per-example collateral metrics comparing steered output to baseline.

    Returns a dict with:
        length_tokens        - word count of the steered output
        length_change        - |len_steered - len_base| / len_base, capped at 1
        repetition           - 1 - distinct-2 of steered output (0 = clean)
        repetition_increase  - repetition beyond the baseline's, floored at 0
        empty                - 1.0 if the steered output has no words
        similarity_to_baseline - Jaccard word overlap with the baseline output
        perplexity           - optional, of steered text under the plain model

    Caveat on similarity_to_baseline: a successful behavior change
    NECESSARILY makes the output differ from baseline, so low similarity
    is not by itself damage. It is reported for inspection but excluded
    from the default damage score.
    """
    base_toks = baseline_output.split()
    steer_toks = steered_output.split()

    rep_base = 1.0 - _distinct_n(base_toks, 2)
    rep_steer = 1.0 - _distinct_n(steer_toks, 2)

    metrics: Dict[str, float] = {
        "length_tokens": float(len(steer_toks)),
        "length_change": min(abs(len(steer_toks) - len(base_toks)) / max(len(base_toks), 1), 1.0),
        "repetition": rep_steer,
        "repetition_increase": max(0.0, rep_steer - rep_base),
        "empty": 1.0 if len(steer_toks) == 0 else 0.0,
        "similarity_to_baseline": _jaccard(base_toks, steer_toks),
    }
    if compute_perplexity:
        if wrapper is None:
            raise ValueError("compute_perplexity=True requires the model wrapper")
        metrics["perplexity"] = _perplexity(wrapper, steered_output)
    return metrics


# Components of the scalar damage score, and their weights. This composite
# is a heuristic for RANKING interventions, not a validated measure of
# capability loss; adjust weights (or replace wholesale) per experiment.
DEFAULT_DAMAGE_WEIGHTS = {
    "length_change": 1.0,
    "repetition_increase": 1.0,
    "empty": 2.0,
}


def damage_score(metrics: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """Collapse collateral metrics into one scalar in roughly [0, ~few]."""
    weights = weights or DEFAULT_DAMAGE_WEIGHTS
    total_w = sum(weights.values())
    return sum(w * metrics.get(k, 0.0) for k, w in weights.items()) / total_w


def mean_of(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    """Average a list of metric dicts key-wise, ignoring NaNs."""
    if not dicts:
        return {}
    out = {}
    for k in dicts[0]:
        vals = [d[k] for d in dicts if k in d and not math.isnan(d[k])]
        out[k] = sum(vals) / len(vals) if vals else float("nan")
    return out
