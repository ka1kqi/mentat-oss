"""Collecting pooled hidden activations from every layer.

For each input text we run the model once with output_hidden_states=True
and reduce the token dimension with a pooling strategy, producing one
vector per (example, layer).

Pooling strategies:
    last_token  - activation at the last *real* (non-padding) token.
                  Uses the attention mask, so it is correct under both
                  right- and left-padding.
    mean_tokens - mean over real tokens only; padding positions are
                  excluded via the attention mask. Unmasked means are a
                  classic silent bug: with batched inputs of different
                  lengths they would average in padding activations.
"""

from __future__ import annotations

from typing import List

import torch

from activation_steering.model import ModelWrapper

POOLING_STRATEGIES = ("last_token", "mean_tokens")


def _pool(hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    """Reduce [batch, seq, hidden] to [batch, hidden] using only real tokens."""
    if pooling == "last_token":
        # Index of the last position where the mask is 1. (positions * mask)
        # is maximized at the last real token for any padding side.
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        last_idx = (positions.unsqueeze(0) * attention_mask).argmax(dim=1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last_idx]
    if pooling == "mean_tokens":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts
    raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLING_STRATEGIES}")


@torch.no_grad()
def collect_activations(
    wrapper: ModelWrapper,
    texts: List[str],
    pooling: str = "mean_tokens",
    batch_size: int = 8,
    max_length: int = 512,
) -> torch.Tensor:
    """Return pooled activations of shape [n_texts, n_layers, hidden_size].

    Index [i, l] is the pooled output of decoder block l for text i
    (hidden_states[l + 1] in Hugging Face terms; the embedding layer,
    hidden_states[0], is intentionally excluded so that activation
    indices line up with the forward-hook layer indices used at
    intervention time).

    Caveat for the FINAL layer only: Hugging Face applies the model's
    final LayerNorm before recording the last hidden state, so
    activations at layer n_layers - 1 are post-LayerNorm while a forward
    hook on that block intervenes pre-LayerNorm. Directions discovered at
    the final layer are therefore in a slightly different basis than the
    intervention applies to; prefer non-final layers for interventions
    (they are usually more effective anyway).

    Activations are returned on CPU in float32.
    """
    if pooling not in POOLING_STRATEGIES:
        raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLING_STRATEGIES}")

    all_rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = wrapper.tokenize(batch, max_length=max_length)
        out = wrapper.model(**inputs, output_hidden_states=True)
        hidden_states = out.hidden_states
        assert len(hidden_states) == wrapper.num_layers + 1, (
            f"expected {wrapper.num_layers + 1} hidden states "
            f"(embeddings + one per block), got {len(hidden_states)}"
        )
        # Drop hidden_states[0] (embeddings) so index l == block l's output.
        pooled = torch.stack(
            [_pool(h, inputs["attention_mask"], pooling) for h in hidden_states[1:]],
            dim=1,
        )  # [batch, n_layers, hidden]
        all_rows.append(pooled.float().cpu())
    return torch.cat(all_rows, dim=0)
