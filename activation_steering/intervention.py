"""Runtime intervention on hidden activations via forward hooks.

Two modes:

    ablate (projection removal):
        h' = h - alpha * (h . v) v
      alpha = 0    -> no intervention
      0 < alpha <1 -> partial removal of the component along v
      alpha = 1    -> complete removal ("directional ablation")
      alpha > 1    -> overshoot: pushes the component past zero, i.e.
                      reflects it toward the opposite sign.
      Ablation is scale-free: it removes a *fraction* of whatever
      component is present, so it needs no calibration to activation
      norms. Note that alpha = 1 is not necessarily optimal.

    add (additive steering):
        h' = h + alpha * scale * v
      where scale defaults to the layer's diff_norm
      (||mu_positive - mu_negative||). Residual-stream norms grow with
      depth (often 10-100+), so adding a *unit* vector with alpha ~ 1
      would frequently do nothing; diff_norm is the natural per-layer
      unit: alpha = +1 moves an activation by about the distance between
      the two class means, and alpha = -1 moves it the other way.

Optional norm preservation: rescale each position of h' back to its
original L2 norm. Strong interventions can shrink or blow up activation
norms, which itself damages fluency; preserving norms isolates the
*directional* effect of the intervention from the norm side-effect.

Hooks apply to whatever passes through the block: the full prompt during
prefill ([batch, prompt_len, hidden]) and each new token during
generation with a KV cache ([batch, 1, hidden]). Both are handled by the
same elementwise formula.

Diagnostics caveat (transformers v5): output_hidden_states records each
block's output BEFORE user forward hooks modify it, so while an
Intervention is active, hidden_states[layer + 1] displays the
pre-intervention tensor even though the modified tensor is what actually
flows into subsequent blocks and the logits. Do not use
output_hidden_states at the hooked layer to verify an intervention;
check downstream layers, the logits, or capture the next block's input.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Union

import torch

from activation_steering.discovery import SteeringVectorSet
from activation_steering.model import ModelWrapper

MODES = ("ablate", "add")


def apply_direction(
    h: torch.Tensor,
    v: torch.Tensor,
    alpha: float,
    mode: str = "ablate",
    scale: float = 1.0,
    preserve_norm: bool = False,
) -> torch.Tensor:
    """Apply the intervention formula to a hidden tensor [..., hidden]."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    v = v.to(device=h.device, dtype=h.dtype)
    if mode == "ablate":
        projection = (h @ v).unsqueeze(-1) * v
        h_new = h - alpha * projection
    else:  # add
        h_new = h + alpha * scale * v

    if preserve_norm:
        old_norm = h.norm(dim=-1, keepdim=True)
        new_norm = h_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        h_new = h_new * (old_norm / new_norm)
    return h_new


def _make_hook(v: torch.Tensor, alpha: float, mode: str, scale: float, preserve_norm: bool):
    def hook(_module, _inputs, output):
        # Depending on transformers version/architecture, a decoder block
        # returns either a plain tensor or a tuple whose first element is
        # the hidden states. Handle both.
        if isinstance(output, tuple):
            hidden = output[0]
            new_hidden = apply_direction(hidden, v, alpha, mode, scale, preserve_norm)
            return (new_hidden,) + output[1:]
        return apply_direction(output, v, alpha, mode, scale, preserve_norm)

    return hook


class Intervention:
    """Context manager that installs steering hooks on one or more layers.

    vectors: either a SteeringVectorSet (each layer uses its own
    direction and diff_norm) or a single [hidden] tensor applied at every
    requested layer. layers: int, list of ints, or 'all'.

    alpha = 0 (or vectors is None) installs nothing, so the baseline
    condition runs the genuinely unmodified model.
    """

    def __init__(
        self,
        wrapper: ModelWrapper,
        vectors: Union[SteeringVectorSet, torch.Tensor, None],
        layers: Union[int, List[int], str],
        alpha: float,
        mode: str = "ablate",
        preserve_norm: bool = False,
        scale: Optional[float] = None,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        self.wrapper = wrapper
        self.vectors = vectors
        self.layers = wrapper.resolve_layers(layers)
        self.alpha = alpha
        self.mode = mode
        self.preserve_norm = preserve_norm
        self.scale = scale
        self._handles = []

        if isinstance(vectors, SteeringVectorSet):
            vectors.check_compatible(wrapper)

    def _layer_vector_scale(self, layer: int) -> tuple[torch.Tensor, float]:
        if isinstance(self.vectors, SteeringVectorSet):
            v = self.vectors.vector(layer)
            scale = self.scale if self.scale is not None else self.vectors.diff_norm(layer)
        else:
            v = self.vectors
            if v.ndim != 1:
                raise ValueError(f"expected a 1-D direction, got shape {tuple(v.shape)}")
            scale = self.scale if self.scale is not None else 1.0
        v = v / v.norm().clamp(min=1e-12)
        return v, scale

    def __enter__(self) -> "Intervention":
        if self.vectors is None or self.alpha == 0.0:
            return self  # intervention disabled
        for layer in self.layers:
            v, scale = self._layer_vector_scale(layer)
            hook = _make_hook(v, self.alpha, self.mode, scale, self.preserve_norm)
            self._handles.append(self.wrapper.get_block(layer).register_forward_hook(hook))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


@torch.no_grad()
def generate_with_intervention(
    wrapper: ModelWrapper,
    prompt: str,
    vector: Union[SteeringVectorSet, torch.Tensor, None] = None,
    layer: Union[int, List[int], str] = 0,
    alpha: float = 0.0,
    mode: str = "ablate",
    preserve_norm: bool = False,
    scale: Optional[float] = None,
    **gen_kwargs,
) -> str:
    """Generate text with (or without) an activation intervention.

    Pass vector=None or alpha=0 for a plain, unmodified generation.
    """
    with Intervention(wrapper, vector, layer, alpha, mode, preserve_norm, scale):
        return wrapper.generate(prompt, **gen_kwargs)
