"""Public package interface for synthetic dataset generation.

This package organizes the original monolithic generator into focused modules:
numeric utilities, structural causal model (SCM) graph construction, dataset
assembly, and a small CLI entrypoint.
"""

from .dataset import (
    SyntheticDataset,
    generate_scm_binary_classification_dataset,
    generate_scm_classification_dataset,
)
from .evaluation import (
    build_default_stress_regimes,
    coerce_tabular_dataset,
    evaluate_diversity_across_seeds,
    evaluate_feature_realism,
    evaluate_model_family_behavior,
    evaluate_real_data_comparison,
    evaluate_stress_regimes,
    get_optional_model_availability,
)
from .real_datasets import prepare_common_openml_classification_datasets

__all__ = [
    "SyntheticDataset",
    "build_default_stress_regimes",
    "coerce_tabular_dataset",
    "evaluate_diversity_across_seeds",
    "evaluate_feature_realism",
    "evaluate_model_family_behavior",
    "evaluate_real_data_comparison",
    "evaluate_stress_regimes",
    "generate_scm_binary_classification_dataset",
    "generate_scm_classification_dataset",
    "get_optional_model_availability",
    "prepare_common_openml_classification_datasets",
]
