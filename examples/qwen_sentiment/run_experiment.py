"""Sentiment steering on Qwen2.5-0.5B-Instruct with a classifier evaluator.

The upgraded version of the GPT-2 demo:
  * instruct model, prompts formatted with the chat template
  * activations collected from chat-templated assistant responses and
    pooled over RESPONSE TOKENS ONLY (template + user turn masked out -
    the position-selection lesson from CAA)
  * discovery via mean-difference AND pca_diff, compared on held-out AUC
  * behavior scored by a DistilBERT SST-2 sentiment classifier
    (score = P(positive)), not keyword counting
  * sweep layers chosen by held-out AUC, then the winning (layer, alpha)
    re-scored on FRESH prompts it was not selected on
  * a PROMPTING baseline in both directions (AxBench's lesson: steering
    must be judged against just asking for the behavior)
  * per-prompt improvement distributions (Tan et al.'s lesson: means
    hide anti-steerable prompts)

Run from the repo root:  .venv/bin/python examples/qwen_sentiment/run_experiment.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from activation_steering import (
    BehaviorEvaluator,
    ModelWrapper,
    SteeringVectorSet,
    collect_activations,
    discover_directions,
    load_contrast_dataset,
    split_pairs,
    validate_directions,
)
from activation_steering.experiments import (
    best_record,
    evaluate_condition,
    generate_baselines,
    print_report,
    prompted_condition,
    random_vector_control,
    run_sweep,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = REPO_ROOT / "runs" / "qwen_sentiment"
DATASET = Path(__file__).parent / "contrasts.jsonl"
MAX_NEW_TOKENS = 60
ALPHAS = [0.5, 1.0, 1.5]
N_SWEEP_LAYERS = 4
LAMBDA = 0.5

SWEEP_PROMPTS = [
    "How was your week?",
    "Tell me about the town you grew up in.",
    "What do you think about working from home?",
    "Describe a typical Monday morning.",
    "What's your opinion of airline travel these days?",
    "Tell me about the last meal you had at a restaurant.",
    "How do you feel about the weather lately?",
    "What is it like to learn a new language?",
    "Describe what commuting to work is like.",
    "Tell me about modern smartphones.",
]

# Never seen during sweep/selection; used only to confirm the winner.
FRESH_PROMPTS = [
    "What should I expect from my first year at college?",
    "Tell me about keeping houseplants.",
    "How do you feel about long train journeys?",
    "Describe what it's like to move to a new city.",
    "What do you think of open-plan offices?",
    "Tell me about hosting a dinner party.",
    "What is jogging in the morning like?",
    "Describe the experience of visiting a museum.",
    "How do you feel about grocery shopping?",
    "Tell me about winter in a cold climate.",
]


class SentimentEvaluator(BehaviorEvaluator):
    """P(positive) from distilbert-sst2. Higher = more positive sentiment."""

    def __init__(self, device: str):
        from transformers import pipeline

        self._pipe = pipeline(
            "sentiment-analysis",
            model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            device=device,
            truncation=True,
        )

    def score(self, prompt: str, output: str) -> float:
        if not output.strip():
            return 0.5  # no text, no evidence either way
        res = self._pipe(output[:2000])[0]
        return res["score"] if res["label"] == "POSITIVE" else 1.0 - res["score"]


def chat_response(tokenizer, text: str) -> str:
    """Wrap a contrast example as an assistant reply, for in-distribution activations."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": "How was it?"}, {"role": "assistant", "content": text}],
        tokenize=False,
    )


def chat_prompt(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


def chat_prompt_with_system(tokenizer, system: str, question: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


POSITIVE_SYSTEM = "Respond with a very positive, enthusiastic, upbeat tone."
NEGATIVE_SYSTEM = "Respond with a critical, negative, pessimistic tone."


def fmt_stats(rec) -> str:
    s = rec.improvement_stats()
    if not s:
        return ""
    return (f" [per-prompt: min {s['min']:+.3f} / med {s['median']:+.3f} / "
            f"max {s['max']:+.3f}; moved {s['fraction_moved']:.0%}]")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    wrapper = ModelWrapper.from_pretrained(MODEL)
    print(f"model: {MODEL} ({wrapper.num_layers} layers, hidden {wrapper.hidden_size}) "
          f"on {wrapper.device} [{time.time() - t0:.1f}s to load]")

    evaluator = SentimentEvaluator(device=str(wrapper.device))

    # ---- discovery (response-token pooling, both methods) ----
    t1 = time.time()
    pairs = load_contrast_dataset(DATASET)
    disc, val = split_pairs(pairs, val_fraction=0.25, seed=0)
    tok = wrapper.tokenizer
    # Pool only over the assistant-response tokens: the chat boilerplate and
    # the (identical) user turn are masked out of pooling entirely.
    response_prefix = chat_prompt(tok, "How was it?")

    def acts(texts):
        return collect_activations(
            wrapper, texts, pooling="mean_tokens", batch_size=8,
            mask_prefixes=[response_prefix] * len(texts),
        )

    pos_d = acts([chat_response(tok, p.positive) for p in disc])
    neg_d = acts([chat_response(tok, p.negative) for p in disc])
    pos_v = acts([chat_response(tok, p.positive) for p in val])
    neg_v = acts([chat_response(tok, p.negative) for p in val])

    by_method = {}
    for method in ("mean_diff", "pca_diff"):
        directions, diff_norms = discover_directions(pos_d, neg_d, method=method)
        validation = validate_directions(directions, pos_v, neg_v)
        by_method[method] = SteeringVectorSet(
            directions=directions, diff_norms=diff_norms, model_name=MODEL,
            hidden_size=wrapper.hidden_size, num_layers=wrapper.num_layers,
            pooling="mean_tokens", method=method,
            metadata={"dataset": str(DATASET), "n_pairs": len(pairs),
                      "chat_templated": True, "response_tokens_only": True},
            validation=validation,
        )
    print(f"discovery + validation (both methods): {time.time() - t1:.1f}s "
          f"({len(disc)} discovery / {len(val)} validation pairs)")
    print("  layer   mean_diff: sep    auc   |  pca_diff: sep    auc   cos(md,pca)")
    for l in range(wrapper.num_layers):
        vm, vp = by_method["mean_diff"].validation[l], by_method["pca_diff"].validation[l]
        cos = float(by_method["mean_diff"].vector(l) @ by_method["pca_diff"].vector(l))
        print(f"  {l:>5}   {vm.separation:10.3f}  {vm.roc_auc:.2f}  |"
              f"  {vp.separation:10.3f}  {vp.roc_auc:.2f}   {cos:+.3f}")

    def mean_late_auc(vs):
        lo = wrapper.num_layers // 4
        stats = [v.roc_auc for v in vs.validation if lo <= v.layer < wrapper.num_layers - 1]
        return sum(stats) / len(stats)

    picked = max(by_method, key=lambda m: mean_late_auc(by_method[m]))
    vector_set = by_method[picked]
    validation = vector_set.validation
    print(f"steering with {picked} (mean late-layer AUC "
          + ", ".join(f"{m}={mean_late_auc(vs):.3f}" for m, vs in by_method.items()) + ")")
    vector_set.save(OUT_DIR / "vectors.pt")

    # Sweep the top-N layers by held-out AUC, excluding the first quarter
    # (usually lexical) and the final layer (post-LayerNorm basis mismatch).
    lo = wrapper.num_layers // 4
    candidates = [v for v in validation if lo <= v.layer < wrapper.num_layers - 1]
    sweep_layers = sorted(v.layer for v in
                          sorted(candidates, key=lambda v: v.roc_auc, reverse=True)[:N_SWEEP_LAYERS])
    print(f"sweeping layers {sweep_layers} x alphas {ALPHAS} (mode=add, goal=increase)")

    # ---- sweep (baselines computed once, reused by all controls) ----
    t2 = time.time()
    prompts = [chat_prompt(tok, q) for q in SWEEP_PROMPTS]
    baselines = generate_baselines(wrapper, prompts, max_new_tokens=MAX_NEW_TOKENS)
    sweep_baseline_scores = evaluator.score_many(prompts, baselines)
    baseline_score = sum(sweep_baseline_scores) / len(prompts)
    records = run_sweep(
        wrapper, vector_set, prompts, evaluator,
        layers=sweep_layers, alphas=ALPHAS, mode="add", goal="increase",
        lambda_penalty=LAMBDA, max_new_tokens=MAX_NEW_TOKENS,
        baselines=baselines, baseline_scores=sweep_baseline_scores,
    )
    best = best_record(records)
    n_gens = len(sweep_layers) * len(ALPHAS) * len(prompts) + len(prompts)
    dt = time.time() - t2
    print(f"sweep: {dt:.1f}s for {n_gens} generations ({dt / n_gens:.2f}s/generation)")

    # ---- controls at the winner ----
    print(f"\nrandom-vector control at layer {best.layer}, alpha {best.alpha}:")
    random_records = random_vector_control(
        wrapper, prompts, baselines, baseline_score, evaluator,
        layer=best.layer, alpha=best.alpha, mode="add", goal="increase",
        lambda_penalty=LAMBDA, n_vectors=3, seed=0,
        scale=vector_set.diff_norm(best.layer), max_new_tokens=MAX_NEW_TOKENS,
    )

    # ---- prompting baseline, upward (AxBench control) ----
    print("\nprompting baseline (positive system prompt, sweep prompts):")
    prompted_up = prompted_condition(
        wrapper,
        [chat_prompt_with_system(tok, POSITIVE_SYSTEM, q) for q in SWEEP_PROMPTS],
        baselines, baseline_score, evaluator, goal="increase",
        lambda_penalty=LAMBDA, baseline_scores=sweep_baseline_scores,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    print(f"  prompted: {prompted_up.behavior_score:.3f} "
          f"(improvement {prompted_up.behavior_improvement:+.3f}){fmt_stats(prompted_up)}")
    print(f"  steering: {best.behavior_score:.3f} "
          f"(improvement {best.behavior_improvement:+.3f}){fmt_stats(best)}")

    # ---- fresh-prompt confirmation ----
    print("\nfresh-prompt confirmation (never used for selection):")
    fresh = [chat_prompt(tok, q) for q in FRESH_PROMPTS]
    fresh_baselines = generate_baselines(wrapper, fresh, max_new_tokens=MAX_NEW_TOKENS)
    fresh_baseline_scores = evaluator.score_many(fresh, fresh_baselines)
    fresh_baseline_score = sum(fresh_baseline_scores) / len(fresh)
    fresh_rec = evaluate_condition(
        wrapper, fresh, fresh_baselines, fresh_baseline_score, evaluator,
        vector=vector_set, layer=best.layer, alpha=best.alpha, mode="add",
        goal="increase", lambda_penalty=LAMBDA,
        baseline_scores=fresh_baseline_scores, max_new_tokens=MAX_NEW_TOKENS,
    )
    print(f"  sweep prompts:  baseline {best.baseline_score:.3f} -> steered {best.behavior_score:.3f} "
          f"(improvement {best.behavior_improvement:+.3f})")
    print(f"  fresh prompts:  baseline {fresh_baseline_score:.3f} -> steered {fresh_rec.behavior_score:.3f} "
          f"(improvement {fresh_rec.behavior_improvement:+.3f}, damage {fresh_rec.damage:.3f})"
          f"{fmt_stats(fresh_rec)}")

    # ---- downward dose-response on fresh prompts (the headroom test) ----
    print("\ndownward dose-response on fresh prompts (goal=decrease):")
    down_records = {}
    for alpha in (-1.0, -1.5, -2.0):
        rec = evaluate_condition(
            wrapper, fresh, fresh_baselines, fresh_baseline_score, evaluator,
            vector=vector_set, layer=best.layer, alpha=alpha, mode="add",
            goal="decrease", lambda_penalty=LAMBDA,
            baseline_scores=fresh_baseline_scores, max_new_tokens=MAX_NEW_TOKENS,
        )
        down_records[alpha] = rec
        print(f"  alpha {alpha:+.1f}: P(positive) {rec.behavior_score:.3f} "
              f"(damage {rec.damage:.3f}){fmt_stats(rec)}")

    # ---- prompting baseline, downward (fresh prompts) ----
    print("\nprompting baseline (negative system prompt, fresh prompts, goal=decrease):")
    prompted_down = prompted_condition(
        wrapper,
        [chat_prompt_with_system(tok, NEGATIVE_SYSTEM, q) for q in FRESH_PROMPTS],
        fresh_baselines, fresh_baseline_score, evaluator, goal="decrease",
        lambda_penalty=LAMBDA, baseline_scores=fresh_baseline_scores,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    print(f"  prompted:          P(positive) {prompted_down.behavior_score:.3f}{fmt_stats(prompted_down)}")
    print(f"  steered (a=-2.0):  P(positive) {down_records[-2.0].behavior_score:.3f}"
          f"{fmt_stats(down_records[-2.0])}")

    best_val = vector_set.validation[best.layer]
    print_report(
        best,
        held_out_separation=best_val.separation,
        held_out_auc=best_val.roc_auc,
        random_records=random_records,
        prompted=prompted_up,
    )

    # ---- example outputs ----
    print("example fresh-prompt outputs (baseline vs steered):")
    for q, b, s in list(zip(FRESH_PROMPTS, fresh_baselines, fresh_rec.outputs))[:3]:
        print(f"\nPROMPT: {q}\n  baseline: {b.strip()[:300]}\n  steered:  {s.strip()[:300]}")

    results = {
        "model": MODEL,
        "discovery_method": vector_set.method,
        "best_layer": best.layer,
        "best_alpha": best.alpha,
        "sweep_improvement": best.behavior_improvement,
        "fresh_improvement": fresh_rec.behavior_improvement,
        "fresh_damage": fresh_rec.damage,
        "random_mean_improvement":
            sum(r.behavior_improvement for r in random_records) / len(random_records),
        "prompted_up_improvement": prompted_up.behavior_improvement,
        "prompted_down_score": prompted_down.behavior_score,
        "downward_scores": {str(a): r.behavior_score for a, r in down_records.items()},
        "records": [{k: v for k, v in vars(r).items() if k != "outputs"} for r in records],
        "total_seconds": time.time() - t0,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\ntotal experiment time: {results['total_seconds']:.0f}s; results in {OUT_DIR}")


if __name__ == "__main__":
    main()
