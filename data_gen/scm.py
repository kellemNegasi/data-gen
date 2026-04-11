"""Structural causal model building blocks for synthetic data generation.

This module defines node specifications, node operators, DAG sampling, DAG
evaluation, and graph-topology helpers. It is responsible only for latent graph
structure and node values, not for tabular observation assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .utils import make_random_weight_matrix, relu, sigmoid, standardize

NodeOperator = Callable[[list[np.ndarray], np.random.Generator], np.ndarray]

CONTINUOUS_FAMILY = "continuous"
BINARY_FAMILY = "binary"
COUNT_FAMILY = "count"
CATEGORICAL_FAMILY = "categorical_producing"


@dataclass
class NodeSpec:
    """Describe a DAG node, its parents, and the operator used to compute it."""

    node_id: int
    parents: list[int]
    node_family: str
    op_name: str
    op: NodeOperator
    family_metadata: dict[str, Any]


def encode_parent_array_for_mechanism(
    x: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert continuous or discrete parent arrays into a standardized signal."""
    values = np.asarray(x)

    if np.issubdtype(values.dtype, np.bool_):
        return standardize(values.astype(float))

    if np.issubdtype(values.dtype, np.integer):
        unique_values, inverse = np.unique(values, return_inverse=True)
        if len(unique_values) <= 12:
            category_effects = rng.normal(0.0, 1.0, size=len(unique_values))
            return standardize(category_effects[inverse])
        return standardize(values.astype(float))

    return standardize(values.astype(float))


def build_parent_design_matrix(
    parents: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a real-valued design matrix from mixed-family parent arrays."""
    if not parents:
        raise ValueError("Parent-based operators require at least one parent.")
    return np.column_stack([encode_parent_array_for_mechanism(parent, rng) for parent in parents])


def sample_discrete_probabilities(
    rng: np.random.Generator,
    n_categories: int,
) -> np.ndarray:
    """Sample uneven probabilities for categorical roots or thresholds."""
    probs = rng.dirichlet(np.full(n_categories, float(rng.uniform(0.2, 1.0))))
    if n_categories >= 3 and rng.uniform() < 0.7:
        rare_id = int(rng.integers(n_categories))
        probs[rare_id] *= float(rng.uniform(0.03, 0.3))
        probs = probs / probs.sum()
    return probs


def sample_categorical_from_probs(
    rng: np.random.Generator,
    probs: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Sample categorical ids rowwise from a probability vector."""
    return rng.choice(len(probs), size=n_samples, p=probs).astype(int)


def sample_rowwise_categorical(
    rng: np.random.Generator,
    probs: np.ndarray,
) -> np.ndarray:
    """Sample one categorical id per row from a 2D probability table."""
    cumulative = np.cumsum(probs, axis=1)
    draws = rng.uniform(size=probs.shape[0])[:, None]
    return (draws > cumulative[:, :-1]).sum(axis=1).astype(int)


def sample_population_group_offsets(
    rng: np.random.Generator,
    population_context: dict[str, Any] | None,
    scale: float,
    n_outputs: int = 1,
) -> np.ndarray | None:
    """Sample centered group offsets for a population-structured regime."""
    if not population_context or scale <= 0:
        return None

    row_group_ids = np.asarray(population_context.get("row_group_ids", []), dtype=int)
    if row_group_ids.size == 0:
        return None

    n_groups = int(population_context.get("n_groups", int(row_group_ids.max()) + 1))
    offsets = rng.normal(0.0, scale, size=(n_groups, n_outputs))
    offsets -= offsets.mean(axis=0, keepdims=True)

    if population_context.get("structure_type") == "mild_train_test_shift":
        drift = np.linspace(-0.5 * scale, 0.5 * scale, n_groups, dtype=float)[:, None]
        offsets += drift

    return offsets[row_group_ids]


def make_root_op(
    n_samples: int,
    root_dist: str = "normal",
    population_context: dict[str, Any] | None = None,
) -> NodeOperator:
    """Build an operator that samples root-node values from a base distribution."""

    def op(_parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        if root_dist == "uniform":
            values = rng.uniform(-2.0, 2.0, size=n_samples)
        else:
            values = rng.normal(0.0, 1.0, size=n_samples)

        row_offsets = sample_population_group_offsets(
            rng=rng,
            population_context=population_context,
            scale=float(population_context.get("continuous_shift_scale", 0.0)) if population_context else 0.0,
        )
        if row_offsets is not None:
            values = values + row_offsets[:, 0]
        return values

    return op


def make_binary_root_op(
    n_samples: int,
    base_rate: float,
    population_context: dict[str, Any] | None = None,
) -> NodeOperator:
    """Sample a binary root node from a Bernoulli distribution."""

    def op(_parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        logits = np.full(n_samples, float(np.log(base_rate / max(1e-8, 1.0 - base_rate))), dtype=float)
        row_offsets = sample_population_group_offsets(
            rng=rng,
            population_context=population_context,
            scale=float(population_context.get("binary_logit_shift_scale", 0.0)) if population_context else 0.0,
        )
        if row_offsets is not None:
            logits = logits + row_offsets[:, 0]
        probs = sigmoid(logits)
        return rng.binomial(1, probs).astype(int)

    return op


def make_count_root_op(
    n_samples: int,
    distribution: str,
    base_rate: float,
    dispersion: float | None = None,
    population_context: dict[str, Any] | None = None,
) -> NodeOperator:
    """Sample a count root node from a Poisson-like family."""

    def op(_parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        log_rate = np.full(n_samples, np.log(base_rate), dtype=float)
        row_offsets = sample_population_group_offsets(
            rng=rng,
            population_context=population_context,
            scale=float(population_context.get("count_log_rate_shift_scale", 0.0)) if population_context else 0.0,
        )
        if row_offsets is not None:
            log_rate = log_rate + row_offsets[:, 0]
        rate = np.exp(np.clip(log_rate, -3.0, 3.0))
        if distribution == "negative_binomial":
            assert dispersion is not None
            lam = rng.gamma(shape=dispersion, scale=rate / dispersion)
            return rng.poisson(lam).astype(int)
        return rng.poisson(rate).astype(int)

    return op


def make_categorical_root_op(
    n_samples: int,
    probs: np.ndarray,
    population_context: dict[str, Any] | None = None,
) -> NodeOperator:
    """Sample a categorical root node from fixed category probabilities."""

    def op(_parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        row_offsets = sample_population_group_offsets(
            rng=rng,
            population_context=population_context,
            scale=float(population_context.get("categorical_logit_shift_scale", 0.0)) if population_context else 0.0,
            n_outputs=len(probs),
        )
        if row_offsets is None:
            return sample_categorical_from_probs(rng=rng, probs=probs, n_samples=n_samples)

        logits = np.log(np.clip(probs, 1e-8, 1.0))[None, :] + row_offsets
        logits = logits - logits.max(axis=1, keepdims=True)
        row_probs = np.exp(logits)
        row_probs = row_probs / row_probs.sum(axis=1, keepdims=True)
        return sample_rowwise_categorical(rng=rng, probs=row_probs)

    return op


def linear_op(noise_scale: float = 0.1) -> NodeOperator:
    """Build a linear parent-combination operator with additive Gaussian noise."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = build_parent_design_matrix(parents, rng)
        w = rng.normal(0.0, 1.0, size=x.shape[1])
        y = x @ w
        y += rng.normal(0.0, noise_scale, size=x.shape[0])
        return y

    return op


def simple_nonlinear_op(kind: str, noise_scale: float = 0.05) -> NodeOperator:
    """Build a lightweight nonlinear rule around a weighted parent sum."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = build_parent_design_matrix(parents, rng)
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
        x = build_parent_design_matrix(parents, rng)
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
        x = build_parent_design_matrix(parents, rng)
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


def binary_op(kind: str, noise_scale: float = 0.1) -> NodeOperator:
    """Build a binary node via parent-conditioned Bernoulli logits."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = build_parent_design_matrix(parents, rng)
        weights = rng.normal(0.0, 1.0, size=x.shape[1])
        logits = x @ weights

        if kind == "nonlinear":
            logits = np.tanh(logits)
        elif kind == "interaction" and x.shape[1] >= 2:
            feature_ids = rng.choice(x.shape[1], size=2, replace=False)
            logits = logits + 0.75 * (x[:, feature_ids[0]] * x[:, feature_ids[1]])

        logits = logits + rng.normal(0.0, noise_scale, size=x.shape[0])
        probs = sigmoid(logits)
        return rng.binomial(1, probs).astype(int)

    return op


def count_op(
    kind: str,
    distribution: str,
    noise_scale: float = 0.08,
    dispersion: float | None = None,
) -> NodeOperator:
    """Build a count node from parent-conditioned Poisson or Gamma-Poisson rates."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = build_parent_design_matrix(parents, rng)
        weights = rng.normal(0.0, 0.8, size=x.shape[1])
        eta = x @ weights

        if kind == "nonlinear":
            eta = np.tanh(eta) + 0.5 * eta
        elif kind == "interaction" and x.shape[1] >= 2:
            feature_ids = rng.choice(x.shape[1], size=2, replace=False)
            eta = eta + 0.35 * (x[:, feature_ids[0]] * x[:, feature_ids[1]])

        eta = eta + rng.normal(0.0, noise_scale, size=x.shape[0])
        rate = np.exp(np.clip(eta, -2.5, 2.5)) + 0.1

        if distribution == "negative_binomial":
            assert dispersion is not None
            lam = rng.gamma(shape=dispersion, scale=rate / dispersion)
            return rng.poisson(lam).astype(int)
        return rng.poisson(rate).astype(int)

    return op


def categorical_op(
    kind: str,
    n_categories: int,
    noise_scale: float = 0.08,
) -> NodeOperator:
    """Build a discrete latent categorical node from parent-conditioned scores."""

    def op(parents: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        x = build_parent_design_matrix(parents, rng)

        if kind == "softmax":
            weights = rng.normal(0.0, 0.9, size=(x.shape[1], n_categories))
            bias = rng.normal(0.0, 0.4, size=n_categories)
            logits = x @ weights + bias
            logits += rng.normal(0.0, noise_scale, size=logits.shape)
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs = probs / probs.sum(axis=1, keepdims=True)
            return sample_rowwise_categorical(rng=rng, probs=probs)

        weights = rng.normal(0.0, 1.0, size=x.shape[1])
        scores = x @ weights + rng.normal(0.0, noise_scale, size=x.shape[0])
        level_probs = sample_discrete_probabilities(rng=rng, n_categories=n_categories)
        cut_quantiles = np.cumsum(level_probs)[:-1]
        cuts = np.quantile(scores, cut_quantiles) if len(cut_quantiles) else np.array([])
        return np.digitize(scores, cuts).astype(int)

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
    node_family: str,
    prior_config: dict[str, Any] | None = None,
    population_context: dict[str, Any] | None = None,
) -> tuple[str, NodeOperator, dict[str, Any]]:
    """Sample a valid family-specific mechanism and metadata for one node."""
    prior_config = prior_config or {}

    if node_family == CONTINUOUS_FAMILY:
        if n_parents == 0:
            root_dist_options = ["normal", "uniform"]
            root_dist_probs = np.asarray(
                prior_config.get("continuous_root_dist_probs", [0.85, 0.15]),
                dtype=float,
            )
            root_dist_probs = root_dist_probs / root_dist_probs.sum()
            root_dist = str(rng.choice(root_dist_options, p=root_dist_probs))
            return (
                f"root_{root_dist}",
                make_root_op(n_samples=n_samples, root_dist=root_dist, population_context=population_context),
                {"root_dist": root_dist},
            )

        continuous_op_options = [
            "linear",
            "nonlinear_tanh",
            "nonlinear_sin",
            "nonlinear_interaction",
            "mlp",
            "tree",
        ]
        op_name = str(
            rng.choice(
                continuous_op_options,
                p=np.asarray(prior_config.get("continuous_op_probs", [0.62, 0.14, 0.08, 0.08, 0.05, 0.03]), dtype=float)
                / np.sum(np.asarray(prior_config.get("continuous_op_probs", [0.62, 0.14, 0.08, 0.08, 0.05, 0.03]), dtype=float)),
            )
        )
        if op_name == "linear":
            noise_scale = float(rng.uniform(0.02, 0.18))
            return op_name, linear_op(noise_scale=noise_scale), {"noise_scale": noise_scale}
        if op_name == "nonlinear_tanh":
            noise_scale = float(rng.uniform(0.02, 0.12))
            return op_name, simple_nonlinear_op(kind="tanh", noise_scale=noise_scale), {"noise_scale": noise_scale}
        if op_name == "nonlinear_sin":
            noise_scale = float(rng.uniform(0.02, 0.12))
            return op_name, simple_nonlinear_op(kind="sin", noise_scale=noise_scale), {"noise_scale": noise_scale}
        if op_name == "nonlinear_interaction":
            noise_scale = float(rng.uniform(0.02, 0.12))
            return (
                op_name,
                simple_nonlinear_op(kind="interaction", noise_scale=noise_scale),
                {"noise_scale": noise_scale},
            )
        if op_name == "tree":
            noise_scale = float(rng.uniform(0.01, 0.08))
            return op_name, tree_like_op(noise_scale=noise_scale), {"noise_scale": noise_scale}

        hidden_dim = int(rng.integers(4, 10))
        noise_scale = float(rng.uniform(0.01, 0.08))
        return (
            op_name,
            nonlinear_mlp_op(hidden_dim=hidden_dim, noise_scale=noise_scale),
            {"hidden_dim": hidden_dim, "noise_scale": noise_scale},
        )

    if node_family == BINARY_FAMILY:
        if n_parents == 0:
            base_rate = float(rng.uniform(0.15, 0.85))
            return (
                "root_binary",
                make_binary_root_op(
                    n_samples=n_samples,
                    base_rate=base_rate,
                    population_context=population_context,
                ),
                {"base_rate": base_rate},
            )

        binary_op_options = ["binary_logit", "binary_nonlinear", "binary_interaction"]
        binary_op_probs = np.asarray(prior_config.get("binary_op_probs", [0.7, 0.2, 0.1]), dtype=float)
        binary_op_probs = binary_op_probs / binary_op_probs.sum()
        op_name = str(rng.choice(binary_op_options, p=binary_op_probs))
        noise_scale = float(rng.uniform(0.04, 0.18))
        kind = {
            "binary_logit": "linear",
            "binary_nonlinear": "nonlinear",
            "binary_interaction": "interaction",
        }[op_name]
        return op_name, binary_op(kind=kind, noise_scale=noise_scale), {"noise_scale": noise_scale}

    if node_family == COUNT_FAMILY:
        count_distribution_options = ["poisson", "negative_binomial"]
        count_distribution_probs = np.asarray(
            prior_config.get("count_distribution_probs", [0.7, 0.3]),
            dtype=float,
        )
        count_distribution_probs = count_distribution_probs / count_distribution_probs.sum()
        distribution = str(rng.choice(count_distribution_options, p=count_distribution_probs))
        dispersion = float(rng.uniform(1.5, 5.5)) if distribution == "negative_binomial" else None
        if n_parents == 0:
            base_rate = float(rng.uniform(0.8, 6.0))
            return (
                f"root_{distribution}",
                make_count_root_op(
                    n_samples=n_samples,
                    distribution=distribution,
                    base_rate=base_rate,
                    dispersion=dispersion,
                    population_context=population_context,
                ),
                {"distribution": distribution, "base_rate": base_rate, "dispersion": dispersion},
            )

        count_op_options = ["count_linear", "count_nonlinear", "count_interaction"]
        count_op_probs = np.asarray(prior_config.get("count_op_probs", [0.68, 0.22, 0.1]), dtype=float)
        count_op_probs = count_op_probs / count_op_probs.sum()
        op_name = str(rng.choice(count_op_options, p=count_op_probs))
        noise_scale = float(rng.uniform(0.03, 0.12))
        kind = {
            "count_linear": "linear",
            "count_nonlinear": "nonlinear",
            "count_interaction": "interaction",
        }[op_name]
        return (
            op_name,
            count_op(kind=kind, distribution=distribution, noise_scale=noise_scale, dispersion=dispersion),
            {"distribution": distribution, "noise_scale": noise_scale, "dispersion": dispersion},
        )

    n_categories = int(rng.integers(3, 7))
    if n_parents == 0:
        probs = sample_discrete_probabilities(rng=rng, n_categories=n_categories)
        return (
            "root_categorical",
            make_categorical_root_op(
                n_samples=n_samples,
                probs=probs,
                population_context=population_context,
            ),
            {"n_categories": n_categories, "base_probabilities": [float(prob) for prob in probs]},
        )

    categorical_op_options = ["categorical_softmax", "categorical_threshold"]
    categorical_op_probs = np.asarray(prior_config.get("categorical_op_probs", [0.7, 0.3]), dtype=float)
    categorical_op_probs = categorical_op_probs / categorical_op_probs.sum()
    op_name = str(rng.choice(categorical_op_options, p=categorical_op_probs))
    noise_scale = float(rng.uniform(0.03, 0.12))
    kind = "softmax" if op_name == "categorical_softmax" else "threshold"
    return (
        op_name,
        categorical_op(kind=kind, n_categories=n_categories, noise_scale=noise_scale),
        {"n_categories": n_categories, "noise_scale": noise_scale},
    )


def sample_node_family(
    rng: np.random.Generator,
    n_parents: int,
    prior_config: dict[str, Any] | None = None,
) -> str:
    """Sample a latent node family from a structured prior."""
    prior_config = prior_config or {}
    family_options = [CONTINUOUS_FAMILY, BINARY_FAMILY, COUNT_FAMILY, CATEGORICAL_FAMILY]
    if n_parents == 0:
        family_probs = np.asarray(prior_config.get("root_family_probs", [0.5, 0.2, 0.18, 0.12]), dtype=float)
        family_probs = family_probs / family_probs.sum()
        return str(
            rng.choice(family_options, p=family_probs)
        )

    family_probs = np.asarray(prior_config.get("non_root_family_probs", [0.46, 0.22, 0.18, 0.14]), dtype=float)
    family_probs = family_probs / family_probs.sum()
    return str(
        rng.choice(family_options, p=family_probs)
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
    family_choices = {spec.node_id: spec.node_family for spec in specs}
    mechanism_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    for op_name in mechanism_choices.values():
        mechanism_counts[op_name] = mechanism_counts.get(op_name, 0) + 1
    for node_family in family_choices.values():
        family_counts[node_family] = family_counts.get(node_family, 0) + 1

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
        "family_choices": family_choices,
        "family_counts": family_counts,
        "family_metadata": {spec.node_id: spec.family_metadata for spec in specs},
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
    prior_config: dict[str, Any] | None = None,
    population_context: dict[str, Any] | None = None,
) -> list[NodeSpec] | tuple[list[NodeSpec], dict[str, Any]]:
    """Sample a structured DAG prior with layers, sparsity, hubs, and biased mechanisms."""
    prior_config = prior_config or {}
    specs: list[NodeSpec] = []

    layer_assignments = sample_layer_assignments(rng=rng, n_nodes=n_nodes, n_roots=n_roots)
    hub_count_weights = np.asarray(prior_config.get("hub_count_probs", [1.0, 1.0, 1.0]), dtype=float)
    hub_count_weights = hub_count_weights / hub_count_weights.sum()
    max_hubs = min(3, sum(layer_id <= 1 for layer_id in layer_assignments))
    if max_hubs > 0:
        candidate_nodes = [node_id for node_id, layer_id in enumerate(layer_assignments) if layer_id <= 1]
        hub_count_options = np.arange(1, max_hubs + 1)
        hub_choice_probs = hub_count_weights[:max_hubs] / hub_count_weights[:max_hubs].sum()
        n_hubs = int(rng.choice(hub_count_options, p=hub_choice_probs))
        hub_nodes = sorted(rng.choice(candidate_nodes, size=n_hubs, replace=False).tolist())
        strength_low, strength_high = prior_config.get("hub_strength_range", (2.0, 4.5))
        hub_strengths = {node_id: float(rng.uniform(strength_low, strength_high)) for node_id in hub_nodes}
    else:
        hub_nodes, hub_strengths = [], {}
    dense_nodes: list[int] = []

    for node_id in range(n_nodes):
        max_possible_parents = node_id
        if node_id < n_roots:
            node_family = sample_node_family(rng=rng, n_parents=0, prior_config=prior_config)
            op_name, op, family_metadata = sample_node_operator(
                rng=rng,
                n_samples=n_samples,
                n_parents=0,
                node_family=node_family,
                prior_config=prior_config,
                population_context=population_context,
            )
            specs.append(
                NodeSpec(
                    node_id=node_id,
                    parents=[],
                    node_family=node_family,
                    op_name=op_name,
                    op=op,
                    family_metadata=family_metadata,
                )
            )
            continue

        dense_tail_prob = float(prior_config.get("dense_tail_prob", 0.14))
        sparse_parent_probs = np.asarray(prior_config.get("sparse_parent_probs", [0.62, 0.38]), dtype=float)
        sparse_parent_probs = sparse_parent_probs / sparse_parent_probs.sum()
        use_dense_tail = bool(rng.uniform() < dense_tail_prob)
        if use_dense_tail and max_possible_parents >= 3:
            n_parents = int(rng.integers(3, min(int(prior_config.get("max_dense_parents", 5)), max_possible_parents) + 1))
            is_dense = True
        else:
            sparse_options = np.arange(1, min(2, max_possible_parents) + 1)
            n_parents = int(rng.choice(sparse_options, p=sparse_parent_probs[: len(sparse_options)] / sparse_parent_probs[: len(sparse_options)].sum()))
            is_dense = False
        parents = sample_weighted_parents(
            rng=rng,
            node_id=node_id,
            layer_assignments=layer_assignments,
            hub_strengths=hub_strengths,
            n_parents=n_parents,
        )
        if is_dense:
            dense_nodes.append(node_id)

        node_family = sample_node_family(rng=rng, n_parents=len(parents), prior_config=prior_config)
        op_name, op, family_metadata = sample_node_operator(
            rng=rng,
            n_samples=n_samples,
            n_parents=len(parents),
            node_family=node_family,
            prior_config=prior_config,
            population_context=population_context,
        )
        specs.append(
            NodeSpec(
                node_id=node_id,
                parents=parents,
                node_family=node_family,
                op_name=op_name,
                op=op,
                family_metadata=family_metadata,
            )
        )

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
