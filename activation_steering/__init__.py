"""Activation steering: a small research framework for discovering and
causally testing linear directions associated with user-defined behaviors
in decoder-only transformer language models.

Pipeline:
    define contrast -> collect activations -> discover candidate v
    -> validate v -> intervene -> measure causal behavioral change
"""

from activation_steering.dataset import ContrastPair, load_contrast_dataset, split_pairs, shuffle_pair_labels
from activation_steering.model import ModelWrapper
from activation_steering.activations import collect_activations
from activation_steering.discovery import discover_directions, validate_directions, SteeringVectorSet
from activation_steering.intervention import Intervention, generate_with_intervention
from activation_steering.evaluation import BehaviorEvaluator, KeywordEvaluator, collateral_metrics

__all__ = [
    "ContrastPair",
    "load_contrast_dataset",
    "split_pairs",
    "shuffle_pair_labels",
    "ModelWrapper",
    "collect_activations",
    "discover_directions",
    "validate_directions",
    "SteeringVectorSet",
    "Intervention",
    "generate_with_intervention",
    "BehaviorEvaluator",
    "KeywordEvaluator",
    "collateral_metrics",
]
