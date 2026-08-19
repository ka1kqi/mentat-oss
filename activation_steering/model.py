"""Model loading and decoder-block access for decoder-only transformers.

Layer indexing convention (used everywhere in this framework):

    "layer l" means THE OUTPUT OF DECODER BLOCK l, for l in [0, n_layers).

With Hugging Face `output_hidden_states=True`, the model returns
n_layers + 1 tensors where index 0 is the embedding output; therefore

    hidden_states[l + 1]  <=>  forward hook on decoder block l.

Mixing these two indexings up is the classic off-by-one bug in steering
code: a vector discovered at hidden_states[l] but injected via a hook on
block l would be discovered and applied at *different* points in the
network. All code in this package uses the block-output convention.
"""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Attribute paths where common decoder-only architectures keep their block list.
_BLOCK_PATHS = [
    ("transformer", "h"),          # gpt2, gpt-j
    ("model", "layers"),           # llama, mistral, qwen2, gemma
    ("model", "decoder", "layers"),  # opt
    ("gpt_neox", "layers"),        # gpt-neox, pythia
    ("transformer", "blocks"),     # mpt
]


def _find_decoder_blocks(model: nn.Module) -> nn.ModuleList:
    for path in _BLOCK_PATHS:
        obj = model
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    raise ValueError(
        f"could not locate decoder blocks on {type(model).__name__}; "
        f"tried attribute paths {_BLOCK_PATHS}. Add the right path for this "
        "architecture to _BLOCK_PATHS in model.py."
    )


class ModelWrapper:
    """A causal LM plus tokenizer with uniform access to decoder blocks.

    Built for Hugging Face decoder-only models. Tested with GPT-2; other
    architectures work as long as their block list is discoverable (see
    _BLOCK_PATHS above).
    """

    def __init__(self, model: nn.Module, tokenizer, model_name: str, device: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        if device is None:
            device = (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.blocks = _find_decoder_blocks(self.model)
        self.num_layers = len(self.blocks)
        self.hidden_size = self.model.config.hidden_size

    @classmethod
    def from_pretrained(cls, model_name: str, device: Optional[str] = None, **hf_kwargs) -> "ModelWrapper":
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, **hf_kwargs)
        return cls(model, tokenizer, model_name=model_name, device=device)

    def get_block(self, layer: int) -> nn.Module:
        """Decoder block `layer` (whose output is 'layer l' in our convention)."""
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.num_layers})")
        return self.blocks[layer]

    def resolve_layers(self, layers) -> List[int]:
        """Normalize a layer spec (int | iterable of ints | 'all') to a list."""
        if layers == "all":
            return list(range(self.num_layers))
        if isinstance(layers, int):
            return [layers]
        out = [int(l) for l in layers]
        for l in out:
            if not 0 <= l < self.num_layers:
                raise IndexError(f"layer {l} out of range [0, {self.num_layers})")
        return out

    def tokenize(self, texts: List[str], max_length: Optional[int] = None):
        return self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
        ).to(self.device)

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 60, do_sample: bool = False, **gen_kwargs) -> str:
        """Generate a continuation; returns only the newly generated text."""
        inputs = self.tokenize([prompt])
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            **gen_kwargs,
        )
        new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)
