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

__all__ = [
    "SyntheticDataset",
    "generate_scm_binary_classification_dataset",
    "generate_scm_classification_dataset",
]
