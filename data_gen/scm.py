"""Structural causal model building blocks for synthetic data generation.

This module defines node specifications, node operators, DAG sampling, DAG
evaluation, and graph-topology helpers. It is responsible only for latent graph
structure and node values, not for tabular observation assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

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


def simple_nonlinear_op(kind: str, noise_scale: float = 0.05) -> NodeOperator:
    """Build a lightweight nonlinear rule around a weighted parent sum."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = np.column_stack(parents)
        weights = rng.normal(0.0, 1.0, size=x.shape[1])
        z = x @ weights

        if kind == "sin":
            y = np.sin(z)
        elif kind == "interaction":
            y = np.tanh(z)
            if x.shape[1] >= 2:
                feature_ids = rng.choice(x.shape[1], size=2, replace=False)
                y += 0.5 * np.tanh(x[:, feature_ids[0]] * x[:, feature_ids[1]])
        else:
            y = np.tanh(z)

        y += rng.normal(0.0, noise_scale, size=x.shape[0])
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


def sample_layer_assignments(
    rng: np.random.Generator,
    n_nodes: int,
    n_roots: int,
) -> list[int]:
    """Assign nodes to monotone layers to induce local graph structure."""
    if n_nodes <= 0:
        return []

    remaining_nodes = max(0, n_nodes - n_roots)
    if remaining_nodes == 0:
        return [0] * n_nodes

    max_non_root_layers = min(5, remaining_nodes)
    min_non_root_layers = 1 if remaining_nodes < 4 else 2
    n_non_root_layers = int(rng.integers(min_non_root_layers, max_non_root_layers + 1))

    layer_sizes = np.ones(n_non_root_layers, dtype=int)
    leftover = remaining_nodes - n_non_root_layers
    if leftover > 0:
        layer_weights = rng.dirichlet(np.linspace(1.4, 0.8, n_non_root_layers))
        layer_sizes += rng.multinomial(leftover, layer_weights)

    layer_assignments = [0] * n_roots
    for layer_id, layer_size in enumerate(layer_sizes, start=1):
        layer_assignments.extend([layer_id] * int(layer_size))

    return layer_assignments[:n_nodes]


def sample_hub_nodes(
    rng: np.random.Generator,
    layer_assignments: list[int],
) -> tuple[list[int], dict[int, float]]:
    """Pick a few early nodes that should receive strong out-degree preference."""
    candidate_nodes = [node_id for node_id, layer_id in enumerate(layer_assignments) if layer_id <= 1]
    if not candidate_nodes:
        return [], {}

    max_hubs = min(3, len(candidate_nodes))
    n_hubs = 1 if max_hubs == 1 else int(rng.integers(1, max_hubs + 1))
    hub_nodes = sorted(rng.choice(candidate_nodes, size=n_hubs, replace=False).tolist())
    hub_strengths = {node_id: float(rng.uniform(2.0, 4.5)) for node_id in hub_nodes}
    return hub_nodes, hub_strengths


def sample_parent_count(
    rng: np.random.Generator,
    max_possible_parents: int,
) -> tuple[int, bool]:
    """Sample sparse parent counts with a small heavy-tail of denser nodes."""
    if max_possible_parents <= 0:
        return 0, False

    use_dense_tail = bool(rng.uniform() < 0.14)
    if use_dense_tail and max_possible_parents >= 3:
        n_parents = int(rng.integers(3, min(5, max_possible_parents) + 1))
        return n_parents, True

    sparse_options = np.arange(1, min(2, max_possible_parents) + 1)
    sparse_probs = np.array([0.62, 0.38][: len(sparse_options)], dtype=float)
    sparse_probs = sparse_probs / sparse_probs.sum()
    n_parents = int(rng.choice(sparse_options, p=sparse_probs))
    return n_parents, False


def sample_weighted_parents(
    rng: np.random.Generator,
    node_id: int,
    layer_assignments: list[int],
    hub_strengths: dict[int, float],
    n_parents: int,
) -> list[int]:
    """Sample parent ids with strong preference for same or nearby layers."""
    if n_parents <= 0 or node_id <= 0:
        return []

    current_layer = layer_assignments[node_id]
    candidate_nodes = list(range(node_id))
    selected_parents: list[int] = []

    eligible_hubs = [
        parent_id
        for parent_id in candidate_nodes
        if parent_id in hub_strengths and layer_assignments[parent_id] <= current_layer
    ]
    if eligible_hubs and n_parents > 0 and rng.uniform() < 0.7:
        hub_weights = np.array(
            [
                hub_strengths[parent_id] / (1.0 + max(0, current_layer - layer_assignments[parent_id] - 1))
                for parent_id in eligible_hubs
            ],
            dtype=float,
        )
        hub_weights = hub_weights / hub_weights.sum()
        selected_parents.append(int(rng.choice(eligible_hubs, p=hub_weights)))

    while len(selected_parents) < n_parents:
        remaining_candidates = [parent_id for parent_id in candidate_nodes if parent_id not in selected_parents]
        if not remaining_candidates:
            break

        weights = np.array(
            [
                (
                    2.0
                    if current_layer == layer_assignments[parent_id]
                    else 3.4
                    if current_layer - layer_assignments[parent_id] == 1
                    else 1.4
                    if current_layer - layer_assignments[parent_id] == 2
                    else 0.35
                )
                * (hub_strengths.get(parent_id, 1.0))
                for parent_id in remaining_candidates
            ],
            dtype=float,
        )
        weights = weights / weights.sum()
        selected_parents.append(int(rng.choice(remaining_candidates, p=weights)))

    return sorted(selected_parents)


def sample_node_operator(
    rng: np.random.Generator,
    n_samples: int,
    n_parents: int,
) -> tuple[str, NodeOperator]:
    """Sample node mechanisms from a simple-first prior."""
    if n_parents == 0:
        root_dist = str(rng.choice(["normal", "uniform"], p=[0.85, 0.15]))
        return f"root_{root_dist}", make_root_op(n_samples=n_samples, root_dist=root_dist)

    op_name = str(
        rng.choice(
            ["linear", "nonlinear_tanh", "nonlinear_sin", "nonlinear_interaction", "mlp", "tree"],
            p=[0.62, 0.14, 0.08, 0.08, 0.05, 0.03],
        )
    )
    if op_name == "linear":
        return op_name, linear_op(noise_scale=float(rng.uniform(0.02, 0.18)))
    if op_name == "nonlinear_tanh":
        return op_name, simple_nonlinear_op(kind="tanh", noise_scale=float(rng.uniform(0.02, 0.12)))
    if op_name == "nonlinear_sin":
        return op_name, simple_nonlinear_op(kind="sin", noise_scale=float(rng.uniform(0.02, 0.12)))
    if op_name == "nonlinear_interaction":
        return op_name, simple_nonlinear_op(kind="interaction", noise_scale=float(rng.uniform(0.02, 0.12)))
    if op_name == "tree":
        return op_name, tree_like_op(noise_scale=float(rng.uniform(0.01, 0.08)))

    return op_name, nonlinear_mlp_op(
        hidden_dim=int(rng.integers(4, 10)),
        noise_scale=float(rng.uniform(0.01, 0.08)),
    )


def summarize_sampled_dag(
    specs: list[NodeSpec],
    layer_assignments: list[int],
    hub_nodes: list[int],
    hub_strengths: dict[int, float],
    dense_nodes: list[int],
) -> dict[str, Any]:
    """Build inspectable metadata describing the sampled graph prior."""
    children = build_children_map(specs)
    parent_counts = {spec.node_id: len(spec.parents) for spec in specs}
    mechanism_choices = {spec.node_id: spec.op_name for spec in specs}
    mechanism_counts: dict[str, int] = {}
    for op_name in mechanism_choices.values():
        mechanism_counts[op_name] = mechanism_counts.get(op_name, 0) + 1

    edge_count = sum(parent_counts.values())
    local_edge_count = sum(
        1
        for spec in specs
        for parent_id in spec.parents
        if abs(layer_assignments[spec.node_id] - layer_assignments[parent_id]) <= 1
    )

    layers: dict[int, list[int]] = {}
    for node_id, layer_id in enumerate(layer_assignments):
        layers.setdefault(layer_id, []).append(node_id)

    return {
        "n_layers": len(layers),
        "layer_assignments": {node_id: layer_id for node_id, layer_id in enumerate(layer_assignments)},
        "layers": layers,
        "hub_nodes": hub_nodes,
        "hub_strengths": hub_strengths,
        "hub_out_degrees": {node_id: len(children[node_id]) for node_id in hub_nodes},
        "dense_nodes": dense_nodes,
        "parent_counts": parent_counts,
        "mechanism_choices": mechanism_choices,
        "mechanism_counts": mechanism_counts,
        "edge_count": edge_count,
        "mean_parents_per_node": float(np.mean(list(parent_counts.values()))) if parent_counts else 0.0,
        "local_edge_fraction": float(local_edge_count / edge_count) if edge_count else 0.0,
    }


def sample_dag(
    rng: np.random.Generator,
    n_nodes: int,
    n_roots: int,
    n_samples: int,
    return_metadata: bool = False,
) -> list[NodeSpec] | tuple[list[NodeSpec], dict[str, Any]]:
    """Sample a structured DAG prior with layers, sparsity, hubs, and biased mechanisms."""
    specs: list[NodeSpec] = []

    layer_assignments = sample_layer_assignments(rng=rng, n_nodes=n_nodes, n_roots=n_roots)
    hub_nodes, hub_strengths = sample_hub_nodes(rng=rng, layer_assignments=layer_assignments)
    dense_nodes: list[int] = []

    for node_id in range(n_nodes):
        max_possible_parents = node_id
        if node_id < n_roots:
            op_name, op = sample_node_operator(rng=rng, n_samples=n_samples, n_parents=0)
            specs.append(NodeSpec(node_id=node_id, parents=[], op_name=op_name, op=op))
            continue

        n_parents, is_dense = sample_parent_count(rng=rng, max_possible_parents=max_possible_parents)
        parents = sample_weighted_parents(
            rng=rng,
            node_id=node_id,
            layer_assignments=layer_assignments,
            hub_strengths=hub_strengths,
            n_parents=n_parents,
        )
        if is_dense:
            dense_nodes.append(node_id)

        op_name, op = sample_node_operator(rng=rng, n_samples=n_samples, n_parents=len(parents))
        specs.append(NodeSpec(node_id=node_id, parents=parents, op_name=op_name, op=op))

    metadata = summarize_sampled_dag(
        specs=specs,
        layer_assignments=layer_assignments,
        hub_nodes=hub_nodes,
        hub_strengths=hub_strengths,
        dense_nodes=dense_nodes,
    )
    if return_metadata:
        return specs, metadata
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
