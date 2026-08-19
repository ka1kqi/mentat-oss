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

from typing import List, Optional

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
    mask_prefixes: Optional[List[str]] = None,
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

    mask_prefixes: optional list (same length as texts) of per-text
    prefixes to EXCLUDE from pooling, e.g. the chat-template boilerplate
    and user turn, so that pooling covers only the response tokens where
    the behavioral signal lives (the position-selection lesson from
    Contrastive Activation Addition). Each prefix must tokenize to a
    prefix of its full text's tokenization - true when the prefix is the
    chat template up to and including the assistant header. Pass "" to
    leave a text unmasked.

    Activations are returned on CPU in float32.
    """
    if pooling not in POOLING_STRATEGIES:
        raise ValueError(f"unknown pooling {pooling!r}; choose from {POOLING_STRATEGIES}")
    if mask_prefixes is not None and len(mask_prefixes) != len(texts):
        raise ValueError(f"mask_prefixes has {len(mask_prefixes)} entries for {len(texts)} texts")

    all_rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = wrapper.tokenize(batch, max_length=max_length)
        pool_mask = inputs["attention_mask"]

        if mask_prefixes is not None:
            prefixes = mask_prefixes[start:start + batch_size]
            n_prefix = torch.tensor(
                [
                    len(wrapper.tokenizer(p)["input_ids"]) if p else 0
                    for p in prefixes
                ],
                device=pool_mask.device,
            )
            # Rank of each real token within its row (1-based); drop the
            # first n_prefix real tokens. Works under left- and right-padding.
            rank = pool_mask.cumsum(dim=1)
            pool_mask = pool_mask * (rank > n_prefix.unsqueeze(1)).long()
            if (pool_mask.sum(dim=1) == 0).any():
                bad = int((pool_mask.sum(dim=1) == 0).nonzero()[0]) + start
                raise ValueError(
                    f"mask_prefixes leaves no tokens to pool for text {bad} "
                    "(prefix as long as the full text?)"
                )

        out = wrapper.model(**inputs, output_hidden_states=True)
        hidden_states = out.hidden_states
        assert len(hidden_states) == wrapper.num_layers + 1, (
            f"expected {wrapper.num_layers + 1} hidden states "
            f"(embeddings + one per block), got {len(hidden_states)}"
        )
        # Drop hidden_states[0] (embeddings) so index l == block l's output.
        pooled = torch.stack(
            [_pool(h, pool_mask, pooling) for h in hidden_states[1:]],
            dim=1,
        )  # [batch, n_layers, hidden]
        all_rows.append(pooled.float().cpu())
    return torch.cat(all_rows, dim=0)
