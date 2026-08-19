import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from activation_steering.model import ModelWrapper


@pytest.fixture(scope="session")
def tiny_wrapper():
    """A tiny randomly-initialized GPT-2 (2 layers, 32-dim) with the real gpt2 tokenizer.

    Random weights are fine: tests exercise plumbing and math, not model quality.
    """
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    config = GPT2Config(
        n_layer=2, n_embd=32, n_head=2, n_positions=128,
        vocab_size=tokenizer.vocab_size,
    )
    model = GPT2LMHeadModel(config)
    return ModelWrapper(model, tokenizer, model_name="tiny-gpt2-test", device="cpu")
