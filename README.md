# Activation Steering

A small, modular PyTorch / Hugging Face framework for discovering linear
directions associated with an arbitrary user-defined behavior in a
decoder-only language model, and causally testing them by modifying
hidden activations at generation time:

```
define contrast → collect activations → discover candidate v
→ validate v → intervene → measure causal behavioral change
```

No behavior is hard-coded. "Behavior" is whatever your contrastive
dataset contrasts and whatever your evaluator scores.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
```

## Quickstart

```bash
# 1. Discover and validate candidate directions (one per layer)
python -m activation_steering discover \
    --model gpt2 \
    --dataset examples/contrasts.jsonl \
    --pooling mean_tokens \
    --out runs/vectors.pt --plots-dir runs/plots

# 2. Sweep layers x alphas with controls and a final report
python -m activation_steering sweep \
    --model gpt2 \
    --dataset examples/contrasts.jsonl \
    --vector runs/vectors.pt \
    --prompts examples/prompts.txt \
    --keywords wonderful great amazing \
    --mode add --goal increase \
    --layers 5,7,9,10 --alphas 0 0.5 1.0 1.5 \
    --lambda-penalty 0.25 \
    --random-controls 3 --shuffled-control --causal-validation

# 3. Generate with a saved vector
python -m activation_steering generate \
    --model gpt2 --vector runs/vectors.pt \
    --layer 9 --alpha 1.5 --mode add \
    --prompt "The movie I watched last night was" --compare
```

The CLI ships only a trivial `KeywordEvaluator` demo. Real experiments
should use the Python API with a purpose-built evaluator:

```python
from activation_steering import (
    ModelWrapper, load_contrast_dataset, split_pairs, collect_activations,
    discover_directions, validate_directions, SteeringVectorSet,
    generate_with_intervention, BehaviorEvaluator,
)
from activation_steering.experiments import run_sweep

class MyEvaluator(BehaviorEvaluator):
    def score(self, prompt: str, output: str) -> float:
        ...  # classifier logit, sentiment score, task accuracy, ...
```

## The math

**Direction discovery.** For each layer `l`, pool token activations
into one vector per example, average within each class, and take the
normalized difference of means:

```
v = (μ_positive − μ_negative) / ‖μ_positive − μ_negative‖
```

`v` is the direction along which the two class means differ most — a
normalized difference between average hidden representations, nothing
stronger.

**Projection.** For a hidden activation `h`:

- `h · v` is the scalar projection of `h` onto the direction — "how much
  of `v` is present in this activation".
- `(h · v) v` is the component of `h` lying along `v`.

**Intervention (projection removal / directional ablation).**

```
h' = h − α (h · v) v
```

removes a fraction `α` of the component of `h` along `v`:

| α | effect |
|---|--------|
| 0 | no intervention |
| 0 < α < 1 | partial removal of the component |
| 1 | complete removal (`h' · v = 0`) |
| > 1 | overshoot: the component is pushed past zero, to the opposite sign |

`α = 1` is **not** assumed optimal; that is what the alpha sweep is for.

**Additive steering.**

```
h' = h + α · s · v      where s = ‖μ_positive − μ_negative‖ at that layer
```

moves activations along `v` (α > 0) or against it (α < 0). See
"Design decisions" for why the `s` factor exists.

### What this does and does not show

- Discovering a well-separating `v` does **not** prove the behavior
  lives in one dimension. `v` is a candidate linear direction
  associated with this particular labeled contrast.
- `v` may encode additional information that merely correlates with the
  labels in your dataset (topic, register, length, ...). Semantically
  matched pairs reduce, but never eliminate, this.
- Distributed or nonlinear representations may require multiple vectors
  or subspaces; a single direction is then at best a partial handle.
- High held-out separation is **correlational** evidence (the model
  *represents* the contrast linearly). **Causal** evidence requires the
  intervention experiments: behavior should change when you move along
  `v`, ideally monotonically in α, and much more than for random or
  label-shuffled control vectors.
- Runtime intervention changes behavior **probabilistically** — it
  shifts the output distribution; it guarantees nothing about any
  individual generation.

## Design decisions (deviations from a naive implementation)

1. **Additive mode is scaled by `diff_norm`.** Residual-stream norms
   grow with depth (in GPT-2, mean projections at middle layers are
   ~100–200). Adding a *unit* vector with α ≈ 1 would often be a no-op.
   Each saved direction therefore carries `‖μ_pos − μ_neg‖` as its
   natural per-layer scale: α = +1 moves an activation by roughly the
   distance between the class means. Projection removal is scale-free
   and needs no such calibration.

2. **One layer-indexing convention, asserted everywhere.** "Layer l"
   always means *the output of decoder block l*. Hugging Face's
   `hidden_states` has `n_layers + 1` entries (index 0 = embeddings), so
   activations use `hidden_states[l + 1]` and hooks attach to block `l`.
   Mixing these up (the classic off-by-one) would discover and intervene
   at different points in the network.

3. **Multi-layer intervention is first-class.** `layer` accepts an int,
   a list, or `"all"`. Ablating a direction at a single layer lets
   earlier layers re-write it into the residual stream downstream; the
   literature result that motivates ablation (Arditi et al. 2024)
   ablates at every layer. Single-layer remains the sweep default.

4. **Pooling is padding-aware.** `last_token` finds the last *real*
   token via the attention mask (correct under left- and right-padding);
   `mean_tokens` masks padding out of the average. Unmasked pooling
   silently corrupts batched activation collection.

5. **Optional norm preservation.** `preserve_norm=True` rescales each
   modified position back to its original L2 norm, isolating the
   directional effect of an intervention from the norm side-effect.

6. **α = 0 is a baseline, not a candidate.** The best-configuration
   search excludes α = 0; otherwise a `lambda_penalty` that is large
   relative to the evaluator's score scale makes "do nothing" the
   permanent winner. Relatedly: **calibrate `lambda_penalty` to your
   evaluator's scale** (damage lives roughly in [0, 1]).

7. **Known quirks documented and tested** (see `tests/`):
   - transformers v5 records `output_hidden_states` *before* user
     forward hooks run, so the recorded entry at a hooked layer shows
     pre-intervention values even though the modified stream is what
     flows onward (verified via next-block inputs and logits).
   - The final `hidden_states` entry has the model's final LayerNorm
     applied, so last-layer activations are in a slightly different
     basis than a last-layer hook intervenes in. Prefer non-final
     layers.

8. **Selection bias warning.** The sweep selects the best
   (layer, α) on the same prompts it reports; the report says so. Confirm
   winners on fresh prompts.

## Literature-informed upgrades

Four capabilities adopted from the surrounding research and tooling
ecosystem (repeng, steering-vectors, IBM activation-steering, CAA,
AxBench, Tan et al. 2024):

1. **Prompting baseline** (`experiments.prompted_condition`). AxBench's
   central finding is that plain prompting beats representation steering
   on instruction-following quality. A steering result reported without
   a "just ask for the behavior" condition overstates the method: if the
   vector cannot approach the prompted condition, its value is
   interpretive (evidence about representations), not practical. The
   report prints the prompted improvement next to the steered one.

2. **Per-prompt improvement distributions**
   (`SweepRecord.improvement_stats()`). Steerability is highly variable
   across inputs (Tan et al., NeurIPS 2024); a mean of +0.08 can be
   eight prompts moving slightly or two moving hugely with two moving
   *backwards*. Sweeps now record per-prompt scores and report
   min / median / max and the fraction of prompts that moved toward the
   goal.

3. **`pca_diff` discovery** (`discover_directions(..., method=)`). The
   first principal component of the paired differences — the default in
   repeng and IBM's library. Sign-blind, so robust to label-noise sign
   flips that partially cancel the mean (it is NOT robust to
   large-magnitude outlier pairs). `mean_diff` remains the default;
   compare both on held-out AUC.

4. **Response-token pooling** (`collect_activations(...,
   mask_prefixes=)`). The position-selection lesson from Contrastive
   Activation Addition: pool only where the behavioral signal lives.
   Pass per-text prefixes (e.g. the chat template through the assistant
   header) to exclude boilerplate and the user turn from pooling.

## Interpreting the report

```
best layer / best alpha    winner by: behavior_improvement − λ · damage
held-out separation / AUC  correlational evidence at the winning layer
behavior improvement       signed toward --goal (increase or decrease)
collateral damage          heuristic composite: length change, repetition
                           increase, empty outputs (weights configurable)
random-vector baseline     same intervention with random unit directions —
                           should be far below the discovered vector
shuffled-label baseline    vector discovered from label-shuffled data —
                           should be far below the real vector
dose-response monotonicity Spearman ρ of additive α vs behavior score
```

A believable causal story requires: real vector ≫ both controls, plus a
visible dose-response. A vector that separates well but steers no better
than random is a *probe*, not a *mediator*.

## Model support

Any Hugging Face decoder-only causal LM whose block list is discoverable
(GPT-2 family, LLaMA/Mistral/Qwen-style `model.layers`, GPT-NeoX, OPT,
MPT — see `_BLOCK_PATHS` in `model.py`). GPT-2 is the smoke-test
default; for behaviors beyond word choice / style, prefer a small
instruct model (e.g. a 0.5–2B Qwen/Llama chat model) — most interesting
behaviors barely exist in GPT-2 small.

Vectors are saved with model name, hidden size, layer count, pooling,
dataset metadata, and validation stats; loading refuses a vector
discovered on a different model rather than silently reusing it.

## Structure

```
activation_steering/
    dataset.py        contrast pairs: load / split / label-shuffle
    model.py          ModelWrapper: tokenizer, blocks, generate
    activations.py    pooled per-layer activation collection
    discovery.py      difference-of-means directions, validation, save/load
    intervention.py   forward-hook ablation / addition, Intervention ctx
    evaluation.py     BehaviorEvaluator interface, collateral metrics
    experiments.py    sweeps, causal validation, controls, report
    plots.py          behavior-agnostic matplotlib figures
    main.py           CLI (discover / sweep / generate)
```

Extension points deliberately left open: multiple simultaneous vectors
(pass several `Intervention`s), subspaces (swap the rank-1 formula in
`apply_direction`), SAE features (swap `discover_directions`), learned
or context-dependent α (swap the hook factory), automatic contrast
generation / evaluator models (produce the JSONL / implement
`BehaviorEvaluator`).

## Limitations

A successful intervention is evidence **only under the tested
distribution** — these prompts, this evaluator, this model, this
decoding setup. It is not proof that the behavior is "located" in `v`,
and generalization beyond the tested conditions must be measured, not
assumed.
