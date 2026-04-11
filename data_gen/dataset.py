"""Tabular dataset assembly built on top of latent SCM node values.

This module handles feature post-processing, label generation, missingness,
uninformative columns, and the final dataset object returned to callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .scm import (
    NodeSpec,
    evaluate_dag,
    get_ancestors,
    get_descendants,
    get_undirected_distances,
    sample_dag,
)
from .utils import standardize


@dataclass
class SyntheticDataset:
    """Container for generated features, labels, and dataset metadata."""

    X: pd.DataFrame
    y: pd.Series
    info: dict[str, Any]


def discretize_values(
    x: np.ndarray,
    n_bins: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert a continuous feature into ordinal-like bins with light jitter."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    cuts = np.quantile(x, qs) if len(qs) else np.array([])
    y = np.digitize(x, cuts).astype(float)
    y += rng.normal(0.0, 0.01, size=len(y))
    return y


def warp_feature(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a mild nonlinear transform to imitate feature-scale distortions."""
    choice = str(rng.choice(["identity", "exp-ish", "log-ish", "square", "tanh"]))
    z = standardize(x)

    if choice == "exp-ish":
        return np.sign(z) * (np.exp(np.abs(z) / 2.0) - 1.0)
    if choice == "log-ish":
        return np.sign(z) * np.log1p(np.abs(z))
    if choice == "square":
        return np.sign(z) * (z ** 2)
    if choice == "tanh":
        return np.tanh(z)
    return z


def make_binary_target(
    latent_target: np.ndarray,
    rng: np.random.Generator,
    target_noise: float = 0.2,
    desired_balance: float | None = None,
) -> np.ndarray:
    """Convert a continuous latent target into a binary label vector."""
    z = standardize(latent_target)
    z = z + rng.normal(0.0, target_noise, size=len(z))

    if desired_balance is None:
        desired_balance = float(rng.uniform(0.25, 0.75))

    threshold = np.quantile(z, 1.0 - desired_balance)
    return (z > threshold).astype(int)


def inject_missing_values(
    x: pd.DataFrame,
    rng: np.random.Generator,
    missing_rate: float,
) -> pd.DataFrame:
    """Randomly mask entries in a feature matrix according to a missing rate."""
    x = x.copy()
    if missing_rate <= 0:
        return x

    mask = rng.uniform(size=x.shape) < missing_rate
    return x.mask(mask)


def add_uninformative_features(
    x: pd.DataFrame,
    rng: np.random.Generator,
    n_noise_features: int,
) -> pd.DataFrame:
    """Append synthetic noise columns to reduce dataset purity."""
    x = x.copy()
    n_rows = len(x)

    for i in range(n_noise_features):
        kind = str(rng.choice(["gaussian", "shuffled_copy"]))
        col_name = f"noise_{i}"

        if kind == "gaussian" or x.shape[1] == 0:
            x[col_name] = rng.normal(0.0, 1.0, size=n_rows)
            continue

        src = str(rng.choice(x.columns.tolist()))
        values = x[src].to_numpy(copy=True)
        rng.shuffle(values)
        x[col_name] = values

    return x


def sample_weighted_nodes_without_replacement(
    rng: np.random.Generator,
    candidate_nodes: list[int],
    weights: dict[int, float],
    n_select: int,
) -> list[int]:
    """Sample node ids without replacement using normalized positive weights."""
    if n_select <= 0:
        return []

    remaining_nodes = candidate_nodes.copy()
    selected_nodes: list[int] = []

    while remaining_nodes and len(selected_nodes) < n_select:
        weight_array = np.array([max(weights.get(node_id, 0.0), 0.0) for node_id in remaining_nodes], dtype=float)
        if weight_array.sum() <= 0:
            chosen_index = int(rng.integers(len(remaining_nodes)))
        else:
            probs = weight_array / weight_array.sum()
            chosen_index = int(rng.choice(len(remaining_nodes), p=probs))

        selected_nodes.append(remaining_nodes.pop(chosen_index))

    return selected_nodes


def choose_target_node(rng: np.random.Generator, specs: list[NodeSpec], n_roots: int) -> int:
    """Choose a non-root target node with preference for graph-connected nodes."""
    all_node_ids = [spec.node_id for spec in specs]
    candidate_nodes = all_node_ids[n_roots:]
    weights: dict[int, float] = {}

    for node_id in candidate_nodes:
        n_ancestors = len(get_ancestors(specs, node_id))
        n_descendants = len(get_descendants(specs, node_id))
        distances = get_undirected_distances(specs, node_id)
        n_close_neighbors = sum(
            1
            for other_node_id, distance in distances.items()
            if other_node_id != node_id and distance <= 2
        )
        weights[node_id] = 1.0 + (1.5 * n_ancestors) + (1.5 * n_descendants) + (0.75 * n_close_neighbors)

    return sample_weighted_nodes_without_replacement(
        rng=rng,
        candidate_nodes=candidate_nodes,
        weights=weights,
        n_select=1,
    )[0]


def choose_feature_nodes(
    rng: np.random.Generator,
    specs: list[NodeSpec],
    target_node: int,
    n_features: int,
) -> tuple[list[int], dict[str, int]]:
    """Choose observed feature nodes biased toward the target's graph neighborhood."""
    candidate_nodes = [spec.node_id for spec in specs if spec.node_id != target_node]
    ancestors = get_ancestors(specs, target_node)
    descendants = get_descendants(specs, target_node)
    distances = get_undirected_distances(specs, target_node)

    weights: dict[int, float] = {}
    for node_id in candidate_nodes:
        distance = distances.get(node_id, 99)
        is_ancestor = node_id in ancestors
        is_descendant = node_id in descendants
        is_close_neighbor = distance <= 2

        weight = 0.2
        if is_ancestor:
            weight += 4.0
        if is_descendant:
            weight += 4.0
        if is_close_neighbor:
            weight += 2.0
        if distance == 1:
            weight += 1.5
        elif distance == 2:
            weight += 0.75

        weights[node_id] = weight

    feature_nodes = sorted(
        sample_weighted_nodes_without_replacement(
            rng=rng,
            candidate_nodes=candidate_nodes,
            weights=weights,
            n_select=n_features,
        )
    )

    selection_summary = {
        "ancestor_features": sum(node_id in ancestors for node_id in feature_nodes),
        "descendant_features": sum(node_id in descendants for node_id in feature_nodes),
        "distance_le_2_features": sum(distances.get(node_id, 99) <= 2 for node_id in feature_nodes),
    }
    return feature_nodes, selection_summary


def generate_scm_binary_classification_dataset(
    n_samples: int = 500,
    n_features: int = 12,
    n_nodes: int = 24,
    n_roots: int = 5,
    missing_rate: float = 0.05,
    uninformative_fraction: float = 0.2,
    categorical_fraction: float = 0.25,
    random_state: int = 0,
) -> SyntheticDataset:
    """Generate a synthetic binary classification dataset from an SCM-style DAG."""
    if n_features < 2:
        raise ValueError("n_features must be at least 2.")
    if n_nodes <= n_features + 2:
        raise ValueError("n_nodes should be larger than n_features + 2 to allow feature/target selection.")
    if n_roots < 1 or n_roots >= n_nodes:
        raise ValueError("n_roots must be in [1, n_nodes-1].")

    rng = np.random.default_rng(random_state)

    difficulty = float(rng.uniform(0.2, 1.0))
    target_noise = 0.1 + 0.35 * difficulty

    specs = sample_dag(
        rng=rng,
        n_nodes=n_nodes,
        n_roots=n_roots,
        n_samples=n_samples,
    )
    node_values = evaluate_dag(specs, rng)

    target_node = choose_target_node(rng=rng, specs=specs, n_roots=n_roots)
    feature_nodes, selection_summary = choose_feature_nodes(
        rng=rng,
        specs=specs,
        target_node=target_node,
        n_features=n_features,
    )

    x_dict: dict[str, np.ndarray] = {}
    for i, node_id in enumerate(feature_nodes):
        feature = node_values[node_id].copy()
        feature = warp_feature(feature, rng)

        if rng.uniform() < categorical_fraction:
            n_bins = int(rng.integers(3, 8))
            feature = discretize_values(feature, n_bins=n_bins, rng=rng)

        x_dict[f"x{i}"] = feature

    x = pd.DataFrame(x_dict)
    latent_target = node_values[target_node].copy()

    y = make_binary_target(
        latent_target=latent_target,
        rng=rng,
        target_noise=target_noise,
        desired_balance=None,
    )

    n_noise_features = int(round(uninformative_fraction * x.shape[1]))
    x = add_uninformative_features(x, rng=rng, n_noise_features=n_noise_features)
    x = inject_missing_values(x, rng=rng, missing_rate=missing_rate)

    info = {
        "target_node": target_node,
        "feature_nodes": feature_nodes,
        "n_nodes": n_nodes,
        "n_roots": n_roots,
        "difficulty": difficulty,
        "missing_rate": missing_rate,
        "categorical_fraction": categorical_fraction,
        "uninformative_fraction": uninformative_fraction,
        "class_balance": float(np.mean(y)),
        "graph_ops": [spec.op_name for spec in specs],
        "feature_selection_summary": selection_summary,
    }

    return SyntheticDataset(
        X=x,
        y=pd.Series(y, name="target"),
        info=info,
    )
