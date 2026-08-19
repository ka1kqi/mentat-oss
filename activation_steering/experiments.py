"""Experiment orchestration: sweeps, causal validation, and controls.

Terminology used throughout:

    correlational evidence: on held-out examples, positives score higher
        than negatives on h . v (discovery.validate_directions).
    causal evidence: intervening on activations along v at generation
        time changes the model's measured behavior, and does so
        monotonically with intervention strength (this module).

A direction can be strongly correlational and causally inert (it reads
out the behavior without mediating it), which is why both are measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Union

import torch

from activation_steering.discovery import SteeringVectorSet
from activation_steering.evaluation import (
    BehaviorEvaluator,
    collateral_metrics,
    damage_score,
    mean_of,
)
from activation_steering.intervention import generate_with_intervention
from activation_steering.model import ModelWrapper

GOALS = ("increase", "decrease")


@dataclass
class SweepRecord:
    layer: int
    alpha: float
    mode: str
    behavior_score: float          # mean evaluator score of steered outputs
    baseline_score: float          # mean evaluator score of unsteered outputs
    behavior_improvement: float    # signed toward the goal (higher = better)
    damage: float                  # scalar collateral-damage score
    objective: float               # behavior_improvement - lambda * damage
    collateral: Dict[str, float] = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)              # per-prompt evaluator scores
    per_prompt_improvement: List[float] = field(default_factory=list)  # signed toward goal, per prompt

    def improvement_stats(self) -> Optional[Dict[str, float]]:
        """Distribution of per-prompt improvements - the mean hides a lot.

        Steerability is highly variable across inputs (Tan et al. 2024):
        a healthy result moves most prompts a little, not two prompts a
        lot, and 'fraction_moved' exposes anti-steerable prompts that a
        mean would launder away.
        """
        d = self.per_prompt_improvement
        if not d:
            return None
        s = sorted(d)
        n = len(s)
        median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
        return {
            "min": s[0],
            "median": median,
            "max": s[-1],
            "fraction_moved": sum(1 for x in d if x > 0) / n,
        }


def generate_baselines(
    wrapper: ModelWrapper,
    prompts: Sequence[str],
    **gen_kwargs,
) -> List[str]:
    """Unmodified generations, computed once and reused across the sweep."""
    return [generate_with_intervention(wrapper, p, vector=None, alpha=0.0, **gen_kwargs) for p in prompts]


def _signed_improvement(steered: float, baseline: float, goal: str) -> float:
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}, got {goal!r}")
    delta = steered - baseline
    return delta if goal == "increase" else -delta


def evaluate_condition(
    wrapper: ModelWrapper,
    prompts: Sequence[str],
    baselines: Sequence[str],
    baseline_score: float,
    evaluator: BehaviorEvaluator,
    vector,
    layer,
    alpha: float,
    mode: str,
    goal: str,
    lambda_penalty: float,
    preserve_norm: bool = False,
    compute_perplexity: bool = False,
    baseline_scores: Optional[Sequence[float]] = None,
    scale: Optional[float] = None,
    **gen_kwargs,
) -> SweepRecord:
    """Run one (layer, alpha, mode) condition over all prompts.

    Pass baseline_scores (per-prompt) to get per-prompt improvement
    distributions on the record; without it only the mean is available.
    `scale` is forwarded to the intervention (needed when `vector` is a
    raw tensor in 'add' mode, where it would otherwise default to 1.0).
    """
    outputs = [
        generate_with_intervention(
            wrapper, p, vector=vector, layer=layer, alpha=alpha,
            mode=mode, preserve_norm=preserve_norm, scale=scale, **gen_kwargs,
        )
        for p in prompts
    ]
    scores = evaluator.score_many(prompts, outputs)
    behavior = sum(scores) / len(scores)
    per_example = [
        collateral_metrics(b, o, wrapper=wrapper, compute_perplexity=compute_perplexity)
        for b, o in zip(baselines, outputs)
    ]
    collateral = mean_of(per_example)
    dmg = damage_score(collateral)
    improvement = _signed_improvement(behavior, baseline_score, goal)
    per_prompt = (
        [_signed_improvement(s, b, goal) for s, b in zip(scores, baseline_scores)]
        if baseline_scores is not None
        else []
    )
    layer_id = layer if isinstance(layer, int) else -1  # -1 marks multi-layer conditions
    return SweepRecord(
        layer=layer_id,
        alpha=alpha,
        mode=mode,
        behavior_score=behavior,
        baseline_score=baseline_score,
        behavior_improvement=improvement,
        damage=dmg,
        objective=improvement - lambda_penalty * dmg,
        collateral=collateral,
        outputs=outputs,
        scores=list(scores),
        per_prompt_improvement=per_prompt,
    )


def prompted_condition(
    wrapper: ModelWrapper,
    prompted_prompts: Sequence[str],
    baselines: Sequence[str],
    baseline_score: float,
    evaluator: BehaviorEvaluator,
    goal: str,
    lambda_penalty: float,
    baseline_scores: Optional[Sequence[float]] = None,
    **gen_kwargs,
) -> SweepRecord:
    """The PROMPTING baseline: ask for the behavior instead of steering.

    prompted_prompts are the same underlying questions reformatted to
    request the behavior (e.g. via a system message). No intervention is
    installed. AxBench's central finding is that this baseline beats
    representation steering on instruction-following quality, so a
    steering result reported without it overstates the method: if the
    vector cannot at least approach the prompted condition, its value is
    interpretive (evidence about representations), not practical.

    Caveat on this record's damage/objective: prompted outputs are
    compared to the UNPROMPTED baselines, so a successfully prompted
    behavior change inflates length_change and dissimilarity just like a
    successful steering change does - read the damage figure as
    "difference from baseline", not "degradation".
    """
    rec = evaluate_condition(
        wrapper, prompted_prompts, baselines, baseline_score, evaluator,
        vector=None, layer=0, alpha=0.0, mode="ablate", goal=goal,
        lambda_penalty=lambda_penalty, baseline_scores=baseline_scores,
        **gen_kwargs,
    )
    return replace(rec, layer=-1, mode="prompt")


def run_sweep(
    wrapper: ModelWrapper,
    vector_set: SteeringVectorSet,
    prompts: Sequence[str],
    evaluator: BehaviorEvaluator,
    layers: Union[Sequence[int], str],
    alphas: Sequence[float],
    mode: str = "ablate",
    goal: str = "decrease",
    lambda_penalty: float = 1.0,
    preserve_norm: bool = False,
    compute_perplexity: bool = False,
    baselines: Optional[Sequence[str]] = None,
    baseline_scores: Optional[Sequence[float]] = None,
    log_fn=print,
    **gen_kwargs,
) -> List[SweepRecord]:
    """Grid sweep over layers x alphas.

    Pass precomputed baselines/baseline_scores to reuse them across the
    sweep and any follow-up controls - generation is the slow step, and
    with greedy decoding the baselines are identical every time.

    The ranking objective `behavior_improvement - lambda * damage` is a
    convenience for sorting candidates, not a claim about the right
    trade-off; inspect the full records (and actual outputs) before
    drawing conclusions. Note also that selecting the best (layer, alpha)
    on these prompts and reporting its score on the same prompts
    overstates performance; confirm winners on fresh prompts.
    """
    layer_list = wrapper.resolve_layers(layers)
    if baselines is None:
        baselines = generate_baselines(wrapper, prompts, **gen_kwargs)
    if baseline_scores is None:
        baseline_scores = evaluator.score_many(prompts, baselines)
    baseline_score = sum(baseline_scores) / len(baseline_scores)
    log_fn(f"baseline behavior score: {baseline_score:.4f} over {len(prompts)} prompts")

    records = []
    for layer in layer_list:
        for alpha in alphas:
            rec = evaluate_condition(
                wrapper, prompts, baselines, baseline_score, evaluator,
                vector=vector_set, layer=layer, alpha=alpha, mode=mode,
                goal=goal, lambda_penalty=lambda_penalty,
                preserve_norm=preserve_norm, compute_perplexity=compute_perplexity,
                baseline_scores=baseline_scores,
                **gen_kwargs,
            )
            records.append(rec)
            stats = rec.improvement_stats()
            moved = f"  moved {stats['fraction_moved']:.0%}" if stats else ""
            log_fn(
                f"layer {layer:>3}  alpha {alpha:>5.2f}  behavior {rec.behavior_score:.4f}  "
                f"improvement {rec.behavior_improvement:+.4f}  damage {rec.damage:.4f}  "
                f"objective {rec.objective:+.4f}{moved}"
            )
    return records


def best_record(records: List[SweepRecord]) -> SweepRecord:
    """Highest-objective record among actual interventions.

    alpha = 0 conditions are the baseline, not candidates: their objective
    is 0 by construction, and with a lambda_penalty large relative to the
    evaluator's score scale they would otherwise always "win". If every
    real intervention scores below 0, the honest answer is that no tested
    intervention beat doing nothing - which is still returned (the least
    bad one), so inspect the sign of the winning objective.

    Note lambda_penalty must be calibrated to the evaluator: damage
    scores live in roughly [0, 1], so if the evaluator's scores live in
    [0, 0.1], lambda = 1.0 makes damage dominate by an order of magnitude.
    """
    candidates = [r for r in records if r.alpha != 0.0]
    if not candidates:
        raise ValueError("no sweep records with alpha != 0")
    return max(candidates, key=lambda r: r.objective)


# ---------------------------------------------------------------------------
# Causal validation
# ---------------------------------------------------------------------------

def _spearman(xs: List[float], ys: List[float]) -> float:
    """Spearman rank correlation with tie-averaged ranks (no scipy)."""
    def ranks(vals: List[float]) -> List[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx * vy)


@dataclass
class CausalValidationResult:
    layer: int
    additive_alphas: List[float]
    additive_scores: List[float]
    ablate_alphas: List[float]
    ablate_scores: List[float]
    baseline_score: float
    monotonicity: float  # Spearman corr of additive alpha vs behavior score

    def summary(self) -> str:
        lines = [
            f"causal validation at layer {self.layer}",
            f"  baseline behavior score: {self.baseline_score:.4f}",
            "  additive steering (alpha * diff_norm * v):",
        ]
        for a, s in zip(self.additive_alphas, self.additive_scores):
            lines.append(f"    alpha {a:+5.2f} -> behavior {s:.4f}")
        lines.append("  projection removal (h - alpha (h.v) v):")
        for a, s in zip(self.ablate_alphas, self.ablate_scores):
            lines.append(f"    alpha {a:5.2f} -> behavior {s:.4f}")
        lines.append(
            f"  monotonicity (Spearman, additive alpha vs score): {self.monotonicity:+.3f}"
        )
        lines.append(
            "  interpretation: |monotonicity| near 1 with a visible dose-response "
            "is causal evidence that v influences the measured behavior; "
            "near 0 suggests v merely correlates with it."
        )
        return "\n".join(lines)


def causal_validation(
    wrapper: ModelWrapper,
    vector_set: SteeringVectorSet,
    layer: Union[int, List[int], str],
    prompts: Sequence[str],
    evaluator: BehaviorEvaluator,
    additive_alphas: Sequence[float] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5),
    ablate_alphas: Sequence[float] = (0.0, 0.5, 1.0),
    log_fn=print,
    **gen_kwargs,
) -> CausalValidationResult:
    """Dose-response experiment along v in both directions.

    Runs (1) full and (2) partial projection removal, plus additive
    movement in the (3) positive and (4) negative direction, and checks
    whether the behavior score moves monotonically with alpha.
    """
    baselines = generate_baselines(wrapper, prompts, **gen_kwargs)
    baseline_scores = evaluator.score_many(prompts, baselines)
    baseline_score = sum(baseline_scores) / len(baseline_scores)

    def condition_score(alpha: float, mode: str) -> float:
        if alpha == 0.0:
            return baseline_score
        outputs = [
            generate_with_intervention(
                wrapper, p, vector=vector_set, layer=layer, alpha=alpha, mode=mode, **gen_kwargs
            )
            for p in prompts
        ]
        scores = evaluator.score_many(prompts, outputs)
        return sum(scores) / len(scores)

    additive_scores = []
    for a in additive_alphas:
        s = condition_score(a, "add")
        additive_scores.append(s)
        log_fn(f"  add    alpha {a:+5.2f} -> {s:.4f}")
    ablate_scores = []
    for a in ablate_alphas:
        s = condition_score(a, "ablate")
        ablate_scores.append(s)
        log_fn(f"  ablate alpha {a:5.2f} -> {s:.4f}")

    layer_id = layer if isinstance(layer, int) else -1
    return CausalValidationResult(
        layer=layer_id,
        additive_alphas=list(additive_alphas),
        additive_scores=additive_scores,
        ablate_alphas=list(ablate_alphas),
        ablate_scores=ablate_scores,
        baseline_score=baseline_score,
        monotonicity=_spearman(list(additive_alphas), additive_scores),
    )


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

def random_vector_control(
    wrapper: ModelWrapper,
    prompts: Sequence[str],
    baselines: Sequence[str],
    baseline_score: float,
    evaluator: BehaviorEvaluator,
    layer: Union[int, List[int], str],
    alpha: float,
    mode: str,
    goal: str,
    lambda_penalty: float,
    n_vectors: int = 3,
    seed: int = 0,
    scale: Optional[float] = None,
    log_fn=print,
    **gen_kwargs,
) -> List[SweepRecord]:
    """Repeat the winning intervention with random unit directions.

    If random directions move the behavior about as much as the
    discovered one, the effect is generic activation disruption, not
    evidence about v specifically. `scale` should match the discovered
    vector's diff_norm when mode='add' so the perturbation magnitudes
    are comparable.
    """
    gen = torch.Generator().manual_seed(seed)
    records = []
    for i in range(n_vectors):
        rv = torch.randn(wrapper.hidden_size, generator=gen)
        rv = rv / rv.norm()
        rec = evaluate_condition(
            wrapper, prompts, baselines, baseline_score, evaluator,
            vector=rv, layer=layer, alpha=alpha, mode=mode, goal=goal,
            lambda_penalty=lambda_penalty, scale=scale, **gen_kwargs,
        )
        records.append(rec)
        log_fn(
            f"  random vector {i}: improvement {rec.behavior_improvement:+.4f}, damage {rec.damage:.4f}"
        )
    return records


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(
    best: SweepRecord,
    held_out_separation: float,
    held_out_auc: float,
    random_records: Optional[List[SweepRecord]] = None,
    shuffled_improvement: Optional[float] = None,
    shuffled_separation: Optional[float] = None,
    causal: Optional[CausalValidationResult] = None,
    prompted: Optional[SweepRecord] = None,
    log_fn=print,
) -> None:
    log_fn("")
    log_fn("=" * 64)
    log_fn("EXPERIMENT REPORT")
    log_fn("=" * 64)
    layer_desc = str(best.layer) if best.layer >= 0 else "multi-layer"
    log_fn(f"best layer:               {layer_desc}")
    log_fn(f"best alpha:               {best.alpha} ({best.mode})")
    log_fn(f"held-out separation:      {held_out_separation:.4f}")
    log_fn(f"held-out ROC AUC:         {held_out_auc:.4f}")
    log_fn(f"baseline behavior score:  {best.baseline_score:.4f}")
    log_fn(f"steered behavior score:   {best.behavior_score:.4f}")
    log_fn(f"behavior improvement:     {best.behavior_improvement:+.4f}")
    log_fn(f"collateral damage:        {best.damage:.4f}")
    stats = best.improvement_stats()
    if stats:
        log_fn(
            f"per-prompt improvement:   min {stats['min']:+.4f} / median {stats['median']:+.4f} / "
            f"max {stats['max']:+.4f}; moved toward goal: {stats['fraction_moved']:.0%}"
        )
    if prompted is not None:
        log_fn(
            f"prompting baseline:       {prompted.behavior_improvement:+.4f} improvement "
            "(just asking for the behavior; steering should be judged against this)"
        )
    if random_records:
        mean_rand = sum(r.behavior_improvement for r in random_records) / len(random_records)
        log_fn(f"random-vector baseline:   {mean_rand:+.4f} improvement "
               f"(n={len(random_records)}; should be far below the discovered vector)")
    if shuffled_improvement is not None:
        sep = f", separation {shuffled_separation:.4f}" if shuffled_separation is not None else ""
        log_fn(f"shuffled-label baseline:  {shuffled_improvement:+.4f} improvement{sep} "
               "(should be far below the real vector)")
    if causal is not None:
        log_fn(f"dose-response monotonicity: {causal.monotonicity:+.3f} (Spearman)")
    log_fn("-" * 64)
    log_fn("WARNINGS")
    log_fn("- A successful intervention is evidence only under the tested")
    log_fn("  distribution (these prompts, this evaluator, this model).")
    log_fn("- best (layer, alpha) was selected on the same prompts it is")
    log_fn("  reported on; confirm on fresh prompts before believing the number.")
    log_fn("- v may encode information merely correlated with the labels;")
    log_fn("  the controls above bound, but do not eliminate, this concern.")
    log_fn("=" * 64)
