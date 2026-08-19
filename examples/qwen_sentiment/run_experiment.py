"""Sentiment steering on Qwen2.5-0.5B-Instruct with a classifier evaluator.

The upgraded version of the GPT-2 demo:
  * instruct model, prompts formatted with the chat template
  * activations collected from chat-templated assistant responses
    (shared template boilerplate cancels in the difference of means)
  * behavior scored by a DistilBERT SST-2 sentiment classifier
    (score = P(positive)), not keyword counting
  * sweep layers chosen by held-out AUC, then the winning (layer, alpha)
    re-scored on FRESH prompts it was not selected on

Run from the repo root:  .venv/bin/python examples/qwen_sentiment/run_experiment.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch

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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    wrapper = ModelWrapper.from_pretrained(MODEL)
    print(f"model: {MODEL} ({wrapper.num_layers} layers, hidden {wrapper.hidden_size}) "
          f"on {wrapper.device} [{time.time() - t0:.1f}s to load]")

    evaluator = SentimentEvaluator(device=str(wrapper.device))

    # ---- discovery ----
    t1 = time.time()
    pairs = load_contrast_dataset(DATASET)
    disc, val = split_pairs(pairs, val_fraction=0.25, seed=0)
    tok = wrapper.tokenizer
    acts = lambda texts: collect_activations(wrapper, texts, pooling="mean_tokens", batch_size=8)
    pos_d = acts([chat_response(tok, p.positive) for p in disc])
    neg_d = acts([chat_response(tok, p.negative) for p in disc])
    pos_v = acts([chat_response(tok, p.positive) for p in val])
    neg_v = acts([chat_response(tok, p.negative) for p in val])
    directions, diff_norms = discover_directions(pos_d, neg_d)
    validation = validate_directions(directions, pos_v, neg_v)
    vector_set = SteeringVectorSet(
        directions=directions, diff_norms=diff_norms, model_name=MODEL,
        hidden_size=wrapper.hidden_size, num_layers=wrapper.num_layers,
        pooling="mean_tokens",
        metadata={"dataset": str(DATASET), "n_pairs": len(pairs), "chat_templated": True},
        validation=validation,
    )
    vector_set.save(OUT_DIR / "vectors.pt")
    print(f"discovery + validation: {time.time() - t1:.1f}s "
          f"({len(disc)} discovery / {len(val)} validation pairs)")
    for v in validation:
        print(f"  layer {v.layer:>2}: separation {v.separation:8.3f}  "
              f"effect {v.effect_size:6.2f}  auc {v.roc_auc:.2f}")

    # Sweep the top-N layers by held-out AUC, excluding the first quarter
    # (usually lexical) and the final layer (post-LayerNorm basis mismatch).
    lo = wrapper.num_layers // 4
    candidates = [v for v in validation if lo <= v.layer < wrapper.num_layers - 1]
    sweep_layers = sorted(v.layer for v in
                          sorted(candidates, key=lambda v: v.roc_auc, reverse=True)[:N_SWEEP_LAYERS])
    print(f"sweeping layers {sweep_layers} x alphas {ALPHAS} (mode=add, goal=increase)")

    # ---- sweep ----
    t2 = time.time()
    prompts = [chat_prompt(tok, q) for q in SWEEP_PROMPTS]
    records = run_sweep(
        wrapper, vector_set, prompts, evaluator,
        layers=sweep_layers, alphas=ALPHAS, mode="add", goal="increase",
        lambda_penalty=LAMBDA, max_new_tokens=MAX_NEW_TOKENS,
    )
    best = best_record(records)
    n_gens = len(sweep_layers) * len(ALPHAS) * len(prompts) + len(prompts)
    dt = time.time() - t2
    print(f"sweep: {dt:.1f}s for {n_gens} generations ({dt / n_gens:.2f}s/generation)")

    # ---- controls at the winner ----
    baselines = generate_baselines(wrapper, prompts, max_new_tokens=MAX_NEW_TOKENS)
    baseline_score = sum(evaluator.score_many(prompts, baselines)) / len(prompts)
    print(f"\nrandom-vector control at layer {best.layer}, alpha {best.alpha}:")
    random_records = random_vector_control(
        wrapper, prompts, baselines, baseline_score, evaluator,
        layer=best.layer, alpha=best.alpha, mode="add", goal="increase",
        lambda_penalty=LAMBDA, n_vectors=3, seed=0,
        scale=vector_set.diff_norm(best.layer), max_new_tokens=MAX_NEW_TOKENS,
    )

    # ---- fresh-prompt confirmation ----
    print("\nfresh-prompt confirmation (never used for selection):")
    fresh = [chat_prompt(tok, q) for q in FRESH_PROMPTS]
    fresh_baselines = generate_baselines(wrapper, fresh, max_new_tokens=MAX_NEW_TOKENS)
    fresh_baseline_score = sum(evaluator.score_many(fresh, fresh_baselines)) / len(fresh)
    fresh_rec = evaluate_condition(
        wrapper, fresh, fresh_baselines, fresh_baseline_score, evaluator,
        vector=vector_set, layer=best.layer, alpha=best.alpha, mode="add",
        goal="increase", lambda_penalty=LAMBDA, max_new_tokens=MAX_NEW_TOKENS,
    )
    print(f"  sweep prompts:  baseline {best.baseline_score:.3f} -> steered {best.behavior_score:.3f} "
          f"(improvement {best.behavior_improvement:+.3f})")
    print(f"  fresh prompts:  baseline {fresh_baseline_score:.3f} -> steered {fresh_rec.behavior_score:.3f} "
          f"(improvement {fresh_rec.behavior_improvement:+.3f}, damage {fresh_rec.damage:.3f})")

    best_val = vector_set.validation[best.layer]
    print_report(
        best,
        held_out_separation=best_val.separation,
        held_out_auc=best_val.roc_auc,
        random_records=random_records,
    )

    # ---- example outputs ----
    print("example fresh-prompt outputs (baseline vs steered):")
    for q, b, s in list(zip(FRESH_PROMPTS, fresh_baselines, fresh_rec.outputs))[:3]:
        print(f"\nPROMPT: {q}\n  baseline: {b.strip()[:300]}\n  steered:  {s.strip()[:300]}")

    results = {
        "model": MODEL,
        "best_layer": best.layer,
        "best_alpha": best.alpha,
        "sweep_improvement": best.behavior_improvement,
        "fresh_improvement": fresh_rec.behavior_improvement,
        "fresh_damage": fresh_rec.damage,
        "random_mean_improvement":
            sum(r.behavior_improvement for r in random_records) / len(random_records),
        "records": [{k: v for k, v in vars(r).items() if k != "outputs"} for r in records],
        "total_seconds": time.time() - t0,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\ntotal experiment time: {results['total_seconds']:.0f}s; results in {OUT_DIR}")


if __name__ == "__main__":
    main()
