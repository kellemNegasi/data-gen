"""Structural causal model building blocks for synthetic data generation.

This module defines node specifications, node operators, DAG sampling, DAG
evaluation, and graph-topology helpers. It is responsible only for latent graph
structure and node values, not for tabular observation assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .utils import make_random_weight_matrix, relu, sigmoid

NodeOperator = Callable[[list[np.ndarray], np.random.Generator], np.ndarray]


@dataclass
class NodeSpec:
    """Describe a DAG node, its parents, and the operator used to compute it."""

    node_id: int
    parents: list[int]
    op_name: str
    op: NodeOperator


def make_root_op(n_samples: int, root_dist: str = "normal") -> NodeOperator:
    """Build an operator that samples root-node values from a base distribution."""

    def op(_parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        if root_dist == "uniform":
            return rng.uniform(-2.0, 2.0, size=n_samples)
        return rng.normal(0.0, 1.0, size=n_samples)

    return op


def linear_op(noise_scale: float = 0.1) -> NodeOperator:
    """Build a linear parent-combination operator with additive Gaussian noise."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        w = rng.normal(0.0, 1.0, size=len(parents))
        y = sum(wi * pi for wi, pi in zip(w, parents))
        y += rng.normal(0.0, noise_scale, size=y.shape[0])
        return y

    return op


def nonlinear_mlp_op(hidden_dim: int = 8, noise_scale: float = 0.05) -> NodeOperator:
    """Build a small random one-hidden-layer neural network operator."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = np.column_stack(parents)
        w1 = make_random_weight_matrix(rng, x.shape[1], hidden_dim, scale=1.2)
        b1 = rng.normal(0.0, 0.5, size=hidden_dim)
        w2 = make_random_weight_matrix(rng, hidden_dim, 1, scale=1.0).reshape(-1)
        b2 = rng.normal(0.0, 0.3)

        act_name = str(rng.choice(["tanh", "relu", "sigmoid", "sin"]))
        hidden = x @ w1 + b1
        if act_name == "relu":
            hidden = relu(hidden)
        elif act_name == "sigmoid":
            hidden = sigmoid(hidden)
        elif act_name == "sin":
            hidden = np.sin(hidden)
        else:
            hidden = np.tanh(hidden)

        y = hidden @ w2 + b2
        y += rng.normal(0.0, noise_scale, size=x.shape[0])
        return y

    return op


def tree_like_op(noise_scale: float = 0.05) -> NodeOperator:
    """Build a simple threshold-based operator that mimics shallow tree rules."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = np.column_stack(parents)
        n_samples = x.shape[0]

        feature_idx = rng.integers(0, x.shape[1], size=min(3, x.shape[1]))
        thresholds = [
            np.quantile(x[:, j], q)
            for j, q in zip(feature_idx, rng.uniform(0.2, 0.8, size=len(feature_idx)))
        ]
        leaf_values = rng.normal(0.0, 1.0, size=2 ** len(feature_idx))

        leaf_id = np.zeros(n_samples, dtype=int)
        for depth, (feature_id, threshold) in enumerate(zip(feature_idx, thresholds)):
            go_right = (x[:, feature_id] > threshold).astype(int)
            leaf_id += go_right * (2 ** depth)

        y = leaf_values[leaf_id] + rng.normal(0.0, noise_scale, size=n_samples)
        return y

    return op


def sample_dag(
    rng: np.random.Generator,
    n_nodes: int,
    n_roots: int,
    n_samples: int,
) -> list[NodeSpec]:
    """Sample a DAG in topological order where later nodes depend on earlier ones."""
    specs: list[NodeSpec] = []

    for node_id in range(n_nodes):
        if node_id < n_roots:
            root_dist = str(rng.choice(["normal", "uniform"]))
            specs.append(
                NodeSpec(
                    node_id=node_id,
                    parents=[],
                    op_name=f"root_{root_dist}",
                    op=make_root_op(n_samples=n_samples, root_dist=root_dist),
                )
            )
            continue

        max_possible_parents = min(4, node_id)
        n_parents = int(rng.integers(1, max_possible_parents + 1))
        parents = sorted(rng.choice(node_id, size=n_parents, replace=False).tolist())

        op_name = str(rng.choice(["linear", "mlp", "tree"]))
        if op_name == "linear":
            op = linear_op(noise_scale=float(rng.uniform(0.02, 0.2)))
        elif op_name == "tree":
            op = tree_like_op(noise_scale=float(rng.uniform(0.01, 0.1)))
        else:
            op = nonlinear_mlp_op(
                hidden_dim=int(rng.integers(4, 12)),
                noise_scale=float(rng.uniform(0.01, 0.1)),
            )

        specs.append(NodeSpec(node_id=node_id, parents=parents, op_name=op_name, op=op))

    return specs


def evaluate_dag(specs: list[NodeSpec], rng: np.random.Generator) -> dict[int, np.ndarray]:
    """Evaluate node operators in topological order and return node values."""
    values: dict[int, np.ndarray] = {}
    for spec in specs:
        parent_values = [values[parent_id] for parent_id in spec.parents]
        values[spec.node_id] = spec.op(parent_values, rng)
    return values


def build_children_map(specs: list[NodeSpec]) -> dict[int, list[int]]:
    """Build a mapping from each node to its children."""
    children: dict[int, list[int]] = {spec.node_id: [] for spec in specs}
    for spec in specs:
        for parent_id in spec.parents:
            children[parent_id].append(spec.node_id)
    return children


def get_ancestors(specs: list[NodeSpec], node_id: int) -> set[int]:
    """Return all ancestor node ids of a given node."""
    parents_by_node = {spec.node_id: spec.parents for spec in specs}
    ancestors: set[int] = set()
    stack = list(parents_by_node[node_id])

    while stack:
        parent_id = stack.pop()
        if parent_id in ancestors:
            continue
        ancestors.add(parent_id)
        stack.extend(parents_by_node[parent_id])

    return ancestors


def get_descendants(specs: list[NodeSpec], node_id: int) -> set[int]:
    """Return all descendant node ids of a given node."""
    children = build_children_map(specs)
    descendants: set[int] = set()
    stack = list(children[node_id])

    while stack:
        child_id = stack.pop()
        if child_id in descendants:
            continue
        descendants.add(child_id)
        stack.extend(children[child_id])

    return descendants


def get_undirected_distances(specs: list[NodeSpec], start_node_id: int) -> dict[int, int]:
    """Compute shortest-path distances on the undirected version of the DAG."""
    children = build_children_map(specs)
    neighbors: dict[int, set[int]] = {spec.node_id: set(spec.parents) for spec in specs}
    for node_id, child_ids in children.items():
        neighbors[node_id].update(child_ids)
        for child_id in child_ids:
            neighbors[child_id].add(node_id)

    distances: dict[int, int] = {start_node_id: 0}
    queue: list[int] = [start_node_id]

    while queue:
        current = queue.pop(0)
        for neighbor_id in neighbors[current]:
            if neighbor_id in distances:
                continue
            distances[neighbor_id] = distances[current] + 1
            queue.append(neighbor_id)

    return distances
