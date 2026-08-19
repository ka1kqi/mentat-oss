"""Command-line interface for the activation steering framework.

    python main.py discover --model gpt2 --dataset contrasts.jsonl --pooling mean_tokens
    python main.py sweep    --model gpt2 --dataset contrasts.jsonl --prompts prompts.txt \
                            --keywords great amazing --goal increase --mode add \
                            --alphas 0 0.25 0.5 0.75 1.0
    python main.py generate --model gpt2 --vector runs/vectors.pt --layer 7 --alpha 0.5 \
                            --prompt "..."

The CLI wires up the demo KeywordEvaluator only. Real experiments should
use the Python API with a purpose-built BehaviorEvaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python main.py` from inside the package dir
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from activation_steering.activations import POOLING_STRATEGIES, collect_activations
from activation_steering.dataset import load_contrast_dataset, shuffle_pair_labels, split_pairs
from activation_steering.discovery import (
    DISCOVERY_METHODS,
    SteeringVectorSet,
    discover_directions,
    validate_directions,
)
from activation_steering.evaluation import KeywordEvaluator
from activation_steering.experiments import (
    best_record,
    causal_validation,
    evaluate_condition,
    generate_baselines,
    print_report,
    random_vector_control,
    run_sweep,
)
from activation_steering.intervention import MODES, generate_with_intervention
from activation_steering.model import ModelWrapper


def _parse_layers(spec: str):
    if spec == "all":
        return "all"
    return [int(x) for x in spec.split(",")]


def _discover_vector_set(args, wrapper: ModelWrapper):
    """Shared discovery path: load pairs, split, collect, discover, validate."""
    pairs = load_contrast_dataset(args.dataset)
    disc, val = split_pairs(pairs, val_fraction=args.val_fraction, seed=args.seed)
    print(f"dataset: {len(pairs)} pairs -> {len(disc)} discovery, {len(val)} validation")

    def acts(texts):
        return collect_activations(wrapper, texts, pooling=args.pooling, batch_size=args.batch_size)

    pos_d = acts([p.positive for p in disc])
    neg_d = acts([p.negative for p in disc])
    pos_v = acts([p.positive for p in val])
    neg_v = acts([p.negative for p in val])

    directions, diff_norms = discover_directions(pos_d, neg_d, method=args.method)
    validation = validate_directions(directions, pos_v, neg_v, run_probe=getattr(args, "probe", False))

    vector_set = SteeringVectorSet(
        directions=directions,
        diff_norms=diff_norms,
        model_name=wrapper.model_name,
        hidden_size=wrapper.hidden_size,
        num_layers=wrapper.num_layers,
        pooling=args.pooling,
        method=args.method,
        metadata={
            "dataset": str(args.dataset),
            "n_pairs": len(pairs),
            "n_discovery": len(disc),
            "n_validation": len(val),
            "val_fraction": args.val_fraction,
            "seed": args.seed,
        },
        validation=validation,
    )
    return vector_set, (pos_v, neg_v), (disc, val)


def _print_validation_table(validation):
    header = f"{'layer':>5}  {'mean_pos':>9}  {'mean_neg':>9}  {'separation':>10}  {'effect':>7}  {'acc':>5}  {'auc':>5}"
    print(header)
    print("-" * len(header))
    for v in validation:
        probe = f"  probe={v.probe_accuracy:.3f}" if v.probe_accuracy is not None else ""
        print(
            f"{v.layer:>5}  {v.mean_positive:>9.3f}  {v.mean_negative:>9.3f}  "
            f"{v.separation:>10.3f}  {v.effect_size:>7.2f}  {v.accuracy:>5.2f}  {v.roc_auc:>5.2f}{probe}"
        )
    best = max(validation, key=lambda v: v.roc_auc)
    print(
        f"\nhighest held-out AUC at layer {best.layer} "
        "(note: highest linear separation does not guarantee the best intervention layer)"
    )


def cmd_discover(args) -> None:
    wrapper = ModelWrapper.from_pretrained(args.model, device=args.device)
    vector_set, (pos_v, neg_v), _ = _discover_vector_set(args, wrapper)
    _print_validation_table(vector_set.validation)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vector_set.save(out)
    print(f"\nsaved vector set (all {wrapper.num_layers} layers) to {out}")

    if args.plots_dir:
        from activation_steering import plots

        plots.plot_separation_by_layer(vector_set.validation, Path(args.plots_dir) / "separation_by_layer.png")
        best = max(vector_set.validation, key=lambda v: v.roc_auc)
        v = vector_set.vector(best.layer)
        plots.plot_projection_histogram(
            (pos_v[:, best.layer, :] @ v).tolist(),
            (neg_v[:, best.layer, :] @ v).tolist(),
            best.layer,
            Path(args.plots_dir) / f"projections_layer{best.layer}.png",
        )
        print(f"plots written to {args.plots_dir}")


def _load_prompts(path: str) -> list[str]:
    p = Path(path)
    if p.suffix == ".json":
        prompts = json.loads(p.read_text())
        if not isinstance(prompts, list):
            raise ValueError(f"{path}: expected a JSON list of prompt strings")
        return [str(x) for x in prompts]
    return [line.strip() for line in p.read_text().splitlines() if line.strip()]


def cmd_sweep(args) -> None:
    wrapper = ModelWrapper.from_pretrained(args.model, device=args.device)

    if args.vector:
        vector_set = SteeringVectorSet.load(args.vector, expect_model=args.model)
        vector_set.check_compatible(wrapper)
        print(f"loaded vector set from {args.vector}")
    else:
        vector_set, _, _ = _discover_vector_set(args, wrapper)
        _print_validation_table(vector_set.validation)

    prompts = _load_prompts(args.prompts)
    if not args.keywords:
        raise SystemExit(
            "the CLI only ships the demo KeywordEvaluator; pass --keywords, or use the "
            "Python API (experiments.run_sweep) with your own BehaviorEvaluator."
        )
    evaluator = KeywordEvaluator(args.keywords)

    layers = _parse_layers(args.layers)
    gen_kwargs = {"max_new_tokens": args.max_new_tokens}

    # Baselines are generated once and shared by the sweep and all controls.
    baselines = generate_baselines(wrapper, prompts, **gen_kwargs)
    baseline_scores = evaluator.score_many(prompts, baselines)
    baseline_score = sum(baseline_scores) / len(prompts)

    records = run_sweep(
        wrapper, vector_set, prompts, evaluator,
        layers=layers, alphas=args.alphas, mode=args.mode, goal=args.goal,
        lambda_penalty=args.lambda_penalty, preserve_norm=args.preserve_norm,
        compute_perplexity=args.perplexity,
        baselines=baselines, baseline_scores=baseline_scores, **gen_kwargs,
    )
    best = best_record(records)

    # Held-out stats for the layer that actually won the sweep (falls back
    # to the highest-AUC layer for multi-layer interventions).
    best_val = None
    if vector_set.validation:
        if best.layer >= 0:
            best_val = vector_set.validation[best.layer]
        else:
            best_val = max(vector_set.validation, key=lambda v: v.roc_auc)

    random_records = None
    if args.random_controls > 0:
        print(f"\nrandom-vector control (n={args.random_controls}) at layer {best.layer}, alpha {best.alpha}:")
        random_records = random_vector_control(
            wrapper, prompts, baselines, baseline_score, evaluator,
            layer=best.layer, alpha=best.alpha, mode=best.mode, goal=args.goal,
            lambda_penalty=args.lambda_penalty, n_vectors=args.random_controls,
            seed=args.seed, scale=vector_set.diff_norm(best.layer), **gen_kwargs,
        )

    shuffled_improvement = shuffled_separation = None
    if args.shuffled_control:
        if not args.dataset:
            raise SystemExit("--shuffled-control requires --dataset")
        print("\nshuffled-label control:")
        pairs = load_contrast_dataset(args.dataset)
        shuffled = shuffle_pair_labels(pairs, seed=args.seed)
        disc_s, val_s = split_pairs(shuffled, val_fraction=args.val_fraction, seed=args.seed)
        acts = lambda texts: collect_activations(wrapper, texts, pooling=args.pooling, batch_size=args.batch_size)
        dirs_s, norms_s = discover_directions(
            acts([p.positive for p in disc_s]), acts([p.negative for p in disc_s]), method=args.method
        )
        val_stats_s = validate_directions(dirs_s, acts([p.positive for p in val_s]), acts([p.negative for p in val_s]))
        shuffled_set = SteeringVectorSet(
            directions=dirs_s, diff_norms=norms_s, model_name=wrapper.model_name,
            hidden_size=wrapper.hidden_size, num_layers=wrapper.num_layers, pooling=args.pooling,
            method=args.method, metadata={"control": "shuffled_labels"}, validation=val_stats_s,
        )
        rec_s = evaluate_condition(
            wrapper, prompts, baselines, baseline_score, evaluator,
            vector=shuffled_set, layer=best.layer, alpha=best.alpha, mode=best.mode,
            goal=args.goal, lambda_penalty=args.lambda_penalty, **gen_kwargs,
        )
        shuffled_improvement = rec_s.behavior_improvement
        shuffled_separation = val_stats_s[best.layer].separation if best.layer >= 0 else None
        print(f"  improvement {shuffled_improvement:+.4f} (real vector: {best.behavior_improvement:+.4f})")

    causal = None
    if args.causal_validation:
        print(f"\ncausal validation (dose-response) at layer {best.layer}:")
        causal = causal_validation(
            wrapper, vector_set, layer=best.layer, prompts=prompts, evaluator=evaluator, **gen_kwargs
        )
        print(causal.summary())

    print_report(
        best,
        held_out_separation=best_val.separation if best_val else float("nan"),
        held_out_auc=best_val.roc_auc if best_val else float("nan"),
        random_records=random_records,
        shuffled_improvement=shuffled_improvement,
        shuffled_separation=shuffled_separation,
        causal=causal,
    )

    if args.plots_dir:
        from activation_steering import plots

        pd = Path(args.plots_dir)
        plots.plot_layer_alpha_heatmap(records, pd / "objective_heatmap.png", value="objective")
        plots.plot_layer_alpha_heatmap(records, pd / "improvement_heatmap.png", value="behavior_improvement")
        plots.plot_behavior_vs_alpha(records, best.layer, pd / f"behavior_vs_alpha_layer{best.layer}.png")
        plots.plot_tradeoff(records, pd / "tradeoff.png")
        if vector_set.validation:
            plots.plot_separation_by_layer(vector_set.validation, pd / "separation_by_layer.png")
        print(f"plots written to {pd}")

    if args.save_records:
        Path(args.save_records).write_text(json.dumps(
            [
                {k: v for k, v in vars(r).items() if k != "outputs"}
                for r in records
            ],
            indent=2,
        ))
        print(f"sweep records written to {args.save_records}")


def cmd_generate(args) -> None:
    wrapper = ModelWrapper.from_pretrained(args.model, device=args.device)
    vector_set = SteeringVectorSet.load(args.vector, expect_model=args.model)
    vector_set.check_compatible(wrapper)
    layers = _parse_layers(args.layer)

    if args.compare:
        baseline = generate_with_intervention(
            wrapper, args.prompt, vector=None, alpha=0.0, max_new_tokens=args.max_new_tokens
        )
        print(f"--- baseline (no intervention) ---\n{baseline}\n")
    steered = generate_with_intervention(
        wrapper, args.prompt, vector=vector_set, layer=layers, alpha=args.alpha,
        mode=args.mode, preserve_norm=args.preserve_norm, max_new_tokens=args.max_new_tokens,
    )
    label = f"layer={args.layer} alpha={args.alpha} mode={args.mode}"
    print(f"--- steered ({label}) ---\n{steered}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="activation_steering", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--model", required=True, help="Hugging Face model name, e.g. gpt2")
        p.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")

    def discovery_args(p):
        p.add_argument("--dataset", help="JSON/JSONL file of {positive, negative} pairs")
        p.add_argument("--pooling", default="mean_tokens", choices=POOLING_STRATEGIES)
        p.add_argument("--method", default="mean_diff", choices=DISCOVERY_METHODS,
                       help="direction discovery: difference of means, or first PC of paired differences")
        p.add_argument("--val-fraction", type=float, default=0.25)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--batch-size", type=int, default=8)

    p = sub.add_parser("discover", help="discover and validate candidate directions")
    common(p)
    discovery_args(p)
    p.add_argument("--out", default="steering_vectors.pt")
    p.add_argument("--probe", action="store_true", help="also fit a logistic probe (needs scikit-learn)")
    p.add_argument("--plots-dir", default=None)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("sweep", help="layer x alpha sweep with controls and report")
    common(p)
    discovery_args(p)
    p.add_argument("--vector", help="reuse a saved vector set instead of re-discovering")
    p.add_argument("--prompts", required=True, help="text file (one prompt per line) or JSON list")
    p.add_argument("--keywords", nargs="+", help="keywords for the demo KeywordEvaluator")
    p.add_argument("--layers", default="all", help="'all' or comma-separated, e.g. 3,5,7")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    p.add_argument("--mode", default="ablate", choices=MODES)
    p.add_argument("--goal", default="decrease", choices=("increase", "decrease"),
                   help="direction of desired behavior change (default: decrease, matching ablation)")
    p.add_argument("--lambda-penalty", type=float, default=1.0)
    p.add_argument("--preserve-norm", action="store_true")
    p.add_argument("--perplexity", action="store_true", help="include perplexity in collateral metrics")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--random-controls", type=int, default=3)
    p.add_argument("--shuffled-control", action="store_true")
    p.add_argument("--causal-validation", action="store_true")
    p.add_argument("--plots-dir", default=None)
    p.add_argument("--save-records", default=None, help="write sweep records to this JSON file")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("generate", help="generate with a saved steering vector")
    common(p)
    p.add_argument("--vector", required=True)
    p.add_argument("--layer", required=True, help="'all' or comma-separated layer indices")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--mode", default="ablate", choices=MODES)
    p.add_argument("--preserve-norm", action="store_true")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--compare", action="store_true", help="also print the unsteered baseline")
    p.set_defaults(func=cmd_generate)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "discover" and not args.dataset:
        parser.error("discover requires --dataset")
    if args.command == "sweep" and not (args.dataset or args.vector):
        parser.error("sweep requires --dataset or --vector")
    args.func(args)


if __name__ == "__main__":
    main()
