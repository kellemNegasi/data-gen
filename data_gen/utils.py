"""Shared numeric and random helper functions used across the package.

The functions in this module are intentionally small and self-contained so
other modules can reuse them without pulling in dataset-specific logic.
"""

from __future__ import annotations

import math
from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Apply a numerically stable sigmoid transform to an array."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def relu(x: np.ndarray) -> np.ndarray:
    """Apply the rectified linear unit activation elementwise."""
    return np.maximum(0.0, x)


def standardize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Center and scale an array while guarding against zero variance."""
    return (x - x.mean()) / (x.std() + eps)


def rng_choice(
    rng: np.random.Generator,
    items: Sequence[T],
    size: int | Sequence[int] | None = None,
    replace: bool = True,
    p: Sequence[float] | None = None,
) -> T | list[T]:
    """Sample one or more values from a Python sequence using a NumPy RNG."""
    idx = rng.choice(len(items), size=size, replace=replace, p=p)
    if size is None:
        return items[int(idx)]
    return [items[int(i)] for i in np.atleast_1d(idx)]


def make_random_weight_matrix(
    rng: np.random.Generator,
    in_dim: int,
    out_dim: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Create a random weight matrix with fan-in aware scaling."""
    return rng.normal(0.0, scale / math.sqrt(max(1, in_dim)), size=(in_dim, out_dim))
