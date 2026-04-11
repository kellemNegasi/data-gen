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

CONTINUOUS_NUMERIC = "continuous_numeric"
ORDINAL_NUMERIC = "ordinal_numeric"
CATEGORICAL = "categorical"


@dataclass
class SyntheticDataset:
    """Container for generated features, labels, and dataset metadata."""

    X: pd.DataFrame
    y: pd.Series
    info: dict[str, Any]


def discretize_values(
    x: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Convert a continuous feature into ordinal-style integer bins."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    cuts = np.quantile(x, qs) if len(qs) else np.array([])
    return np.digitize(x, cuts).astype(int)


def sample_imbalanced_level_probabilities(
    rng: np.random.Generator,
    n_levels: int,
) -> np.ndarray:
    """Sample uneven discrete probabilities with occasional rare levels."""
    concentration = float(rng.uniform(0.12, 0.9))
    probs = rng.dirichlet(np.full(n_levels, concentration))

    if n_levels >= 3 and rng.uniform() < 0.75:
        rare_level = int(rng.integers(n_levels))
        probs[rare_level] *= float(rng.uniform(0.03, 0.25))
        probs = probs / probs.sum()

    return probs


def sample_level_counts(
    rng: np.random.Generator,
    n_rows: int,
    level_probs: np.ndarray,
) -> np.ndarray:
    """Sample per-level counts while keeping levels present when feasible."""
    counts = rng.multinomial(n_rows, level_probs)

    if n_rows < len(level_probs):
        return counts

    empty_levels = np.flatnonzero(counts == 0)
    while len(empty_levels):
        donor_levels = np.flatnonzero(counts > 1)
        if not len(donor_levels):
            break

        donor = int(donor_levels[np.argmax(counts[donor_levels])])
        recipient = int(empty_levels[0])
        counts[donor] -= 1
        counts[recipient] += 1
        empty_levels = np.flatnonzero(counts == 0)

    return counts


def sample_permuted_category_labels(
    rng: np.random.Generator,
    n_categories: int,
    label_mode: str,
) -> tuple[list[Any], list[int]]:
    """Create arbitrary labels and permute them to remove ordinal meaning."""
    if label_mode == "string":
        base_labels: list[Any] = [f"level_{i}" for i in range(n_categories)]
    else:
        label_space = np.arange(10, max(50, 10 * n_categories))
        base_labels = rng.choice(label_space, size=n_categories, replace=False).tolist()

    permutation = rng.permutation(n_categories).tolist()
    return [base_labels[index] for index in permutation], permutation


def sample_missing_category_label(
    rng: np.random.Generator,
    labels: list[Any],
    label_mode: str,
) -> Any:
    """Create a dedicated missing category token that does not collide."""
    if label_mode == "string":
        candidate = "__missing__"
        suffix = 0
        while candidate in labels:
            suffix += 1
            candidate = f"__missing__{suffix}"
        return candidate

    numeric_labels = [int(label) for label in labels]
    candidate = max(numeric_labels, default=0) + int(rng.integers(1, 25))
    while candidate in numeric_labels:
        candidate += 1
    return candidate


def choose_feature_type(
    rng: np.random.Generator,
    categorical_fraction: float,
    ordinal_fraction: float,
) -> str:
    """Sample a concrete feature type from the configured fractions."""
    draw = float(rng.uniform())
    if draw < categorical_fraction:
        return CATEGORICAL
    if draw < categorical_fraction + ordinal_fraction:
        return ORDINAL_NUMERIC
    return CONTINUOUS_NUMERIC


def encode_series_for_signal(
    series: pd.Series,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert numeric or categorical columns into a numeric signal."""
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype=float, copy=True)
        if np.isnan(values).all():
            return np.zeros(len(values), dtype=float)
        if np.isnan(values).any():
            fill_value = float(np.nanmean(values))
            values = np.nan_to_num(values, nan=fill_value)
        return standardize(values)

    codes, categories = pd.factorize(series.astype(object), sort=False)
    if len(categories) == 0:
        return np.zeros(len(series), dtype=float)

    category_effects = rng.normal(0.0, 1.0, size=len(categories))
    encoded = np.zeros(len(series), dtype=float)
    valid = codes >= 0
    encoded[valid] = category_effects[codes[valid]]
    return standardize(encoded) if valid.any() else encoded


def make_true_categorical_feature(
    latent_feature: np.ndarray,
    rng: np.random.Generator,
    n_categories: int,
    apply_target_effect: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Project a latent numeric feature into a true categorical column."""
    mechanism = str(rng.choice(["rank", "center_out", "sinusoidal"]))
    z = standardize(latent_feature)

    if mechanism == "center_out":
        ordering_signal = np.abs(z)
    elif mechanism == "sinusoidal":
        frequency = float(rng.uniform(0.8, 2.2))
        ordering_signal = np.sin(frequency * z)
    else:
        frequency = None
        ordering_signal = z

    level_probs = sample_imbalanced_level_probabilities(rng=rng, n_levels=n_categories)
    level_counts = sample_level_counts(rng=rng, n_rows=len(z), level_probs=level_probs)
    latent_categories = np.zeros(len(z), dtype=int)

    sorted_index = np.argsort(ordering_signal, kind="mergesort")
    start = 0
    for category_id, count in enumerate(level_counts):
        if count <= 0:
            continue
        stop = start + int(count)
        latent_categories[sorted_index[start:stop]] = category_id
        start = stop

    label_mode = str(rng.choice(["string", "int"], p=[0.7, 0.3]))
    category_labels, label_permutation = sample_permuted_category_labels(
        rng=rng,
        n_categories=n_categories,
        label_mode=label_mode,
    )
    observed_values = np.array([category_labels[category_id] for category_id in latent_categories], dtype=object)

    target_effect_vector = np.zeros(n_categories, dtype=float)
    if apply_target_effect:
        effect_scale = float(rng.uniform(0.15, 1.0))
        target_effect_vector = rng.normal(0.0, effect_scale, size=n_categories)
        sparsity = float(rng.uniform(0.35, 0.8))
        keep_mask = rng.uniform(size=n_categories) < sparsity
        if not keep_mask.any():
            keep_mask[int(rng.integers(n_categories))] = True
        target_effect_vector *= keep_mask
        observed_level_freq = level_counts / max(1, level_counts.sum())
        target_effect_vector -= float(np.dot(target_effect_vector, observed_level_freq))

    target_effect = target_effect_vector[latent_categories]
    observed_level_frequencies = {
        category_labels[level_id]: float(level_counts[level_id] / max(1, len(observed_values)))
        for level_id in range(n_categories)
    }

    metadata: dict[str, Any] = {
        "feature_type": CATEGORICAL,
        "n_categories": n_categories,
        "category_generation_mechanism": mechanism,
        "label_mode": label_mode,
        "category_labels": category_labels,
        "label_permutation": label_permutation,
        "level_probabilities": [float(prob) for prob in level_probs],
        "observed_level_frequencies": observed_level_frequencies,
        "target_effect_applied": apply_target_effect,
        "category_target_effects": {
            category_labels[level_id]: float(target_effect_vector[level_id])
            for level_id in range(n_categories)
        },
    }
    if mechanism == "sinusoidal":
        metadata["mechanism_frequency"] = frequency

    return observed_values, target_effect, metadata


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


def sample_class_probabilities(
    rng: np.random.Generator,
    n_classes: int,
) -> np.ndarray:
    """Sample a plausible class distribution for a classification dataset."""
    if n_classes == 2:
        positive_fraction = float(rng.uniform(0.25, 0.75))
        return np.array([1.0 - positive_fraction, positive_fraction], dtype=float)

    return rng.dirichlet(np.full(n_classes, 8.0))


def make_classification_target(
    latent_target: np.ndarray,
    rng: np.random.Generator,
    target_noise: float = 0.2,
    n_classes: int = 2,
    desired_class_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a continuous latent target into binary or multiclass labels."""
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2.")

    z = standardize(latent_target)
    z = z + rng.normal(0.0, target_noise, size=len(z))

    if desired_class_probs is None:
        desired_class_probs = sample_class_probabilities(rng=rng, n_classes=n_classes)
    else:
        desired_class_probs = np.asarray(desired_class_probs, dtype=float)
        if desired_class_probs.shape != (n_classes,):
            raise ValueError("desired_class_probs must have one entry per class.")
        if np.any(desired_class_probs <= 0):
            raise ValueError("desired_class_probs entries must be strictly positive.")
        desired_class_probs = desired_class_probs / desired_class_probs.sum()

    cut_quantiles = np.cumsum(desired_class_probs)[:-1]
    cuts = np.quantile(z, cut_quantiles) if len(cut_quantiles) else np.array([])
    return np.digitize(z, cuts).astype(int)


def make_binary_target(
    latent_target: np.ndarray,
    rng: np.random.Generator,
    target_noise: float = 0.2,
    desired_balance: float | None = None,
) -> np.ndarray:
    """Backward-compatible wrapper that returns binary labels."""
    desired_class_probs: np.ndarray | None = None
    if desired_balance is not None:
        desired_class_probs = np.array([1.0 - desired_balance, desired_balance], dtype=float)

    return make_classification_target(
        latent_target=latent_target,
        rng=rng,
        target_noise=target_noise,
        n_classes=2,
        desired_class_probs=desired_class_probs,
    )


def logit(p: float) -> float:
    """Convert a probability into log-odds while avoiding numerical extremes."""
    clipped_p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return float(np.log(clipped_p / (1.0 - clipped_p)))


def sample_column_missing_rate(rng: np.random.Generator, global_missing_rate: float) -> float:
    """Sample a column-specific base missing rate around the dataset-level rate."""
    if global_missing_rate <= 0:
        return 0.0

    sampled_rate = global_missing_rate * float(rng.uniform(0.4, 1.8))
    return float(np.clip(sampled_rate, 0.005, 0.6))


def create_block_profile(
    rng: np.random.Generator,
    n_rows: int,
    profile_id: str,
) -> dict[str, Any]:
    """Create a reusable row-group profile for structured block missingness."""
    pattern_type = str(rng.choice(["contiguous_blocks", "row_groups"]))
    n_groups = min(int(rng.integers(3, 7)), max(1, n_rows))

    if pattern_type == "contiguous_blocks":
        if n_groups == 1:
            boundaries = np.array([], dtype=int)
        else:
            boundaries = np.sort(rng.choice(np.arange(1, n_rows), size=n_groups - 1, replace=False))
        row_groups = np.zeros(n_rows, dtype=int)
        start = 0
        block_ranges: list[tuple[int, int]] = []
        for group_id, end in enumerate(list(boundaries) + [n_rows]):
            row_groups[start:end] = group_id
            block_ranges.append((int(start), int(end)))
            start = int(end)
        group_weights = None
    else:
        group_weights = rng.dirichlet(np.ones(n_groups)).tolist()
        row_groups = rng.choice(n_groups, size=n_rows, p=group_weights)
        block_ranges = []

    n_elevated_groups = int(rng.integers(1, min(3, n_groups) + 1))
    elevated_groups = sorted(rng.choice(n_groups, size=n_elevated_groups, replace=False).tolist())
    group_boost = float(rng.uniform(0.12, 0.45))

    metadata: dict[str, Any] = {
        "profile_id": profile_id,
        "pattern_type": pattern_type,
        "n_groups": n_groups,
        "elevated_groups": elevated_groups,
        "group_boost": group_boost,
    }
    if pattern_type == "contiguous_blocks":
        metadata["block_ranges"] = block_ranges
    else:
        metadata["group_weights"] = [float(weight) for weight in group_weights or []]

    return {
        "profile_id": profile_id,
        "row_groups": row_groups,
        "metadata": metadata,
    }


def compute_mcar_missingness(
    n_rows: int,
    base_rate: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create constant rowwise missingness probabilities for MCAR masking."""
    probabilities = np.full(n_rows, base_rate, dtype=float)
    return probabilities, {}


def compute_feature_dependent_missingness(
    x: pd.DataFrame,
    column_name: str,
    rng: np.random.Generator,
    base_rate: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create MAR probabilities driven by one or two other observed features."""
    candidate_columns = [other_column for other_column in x.columns if other_column != column_name]
    if not candidate_columns:
        return compute_mcar_missingness(n_rows=len(x), base_rate=base_rate)

    n_sources = int(min(len(candidate_columns), rng.integers(1, 3)))
    source_columns = rng.choice(candidate_columns, size=n_sources, replace=False).tolist()
    weights = rng.uniform(-1.5, 1.5, size=n_sources)

    signal = np.zeros(len(x), dtype=float)
    for weight, source_column in zip(weights, source_columns):
        source_values = encode_series_for_signal(x[source_column], rng=rng)
        signal += float(weight) * source_values

    signal = standardize(signal)
    slope = float(rng.uniform(0.8, 2.2))
    probabilities = 1.0 / (1.0 + np.exp(-(logit(base_rate) + (slope * signal))))
    probabilities = np.clip(probabilities, 0.001, 0.95)

    return probabilities, {
        "source_columns": source_columns,
        "source_weights": [float(weight) for weight in weights],
        "slope": slope,
    }


def compute_target_dependent_missingness(
    latent_target: np.ndarray,
    y: pd.Series,
    rng: np.random.Generator,
    base_rate: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create probabilities driven by the latent target or observed class label."""
    source_name = str(rng.choice(["latent_target", "label"]))
    if source_name == "latent_target":
        source_values = standardize(latent_target)
    else:
        labels = y.to_numpy(dtype=int)
        unique_labels = np.sort(np.unique(labels))
        class_effects = rng.normal(0.0, 1.0, size=len(unique_labels))
        source_values = np.zeros(len(labels), dtype=float)
        for label_id, class_effect in zip(unique_labels, class_effects):
            source_values[labels == label_id] = float(class_effect)
        source_values = standardize(source_values)

    direction = float(rng.choice([-1.0, 1.0]))
    slope = float(rng.uniform(1.0, 2.8))
    probabilities = 1.0 / (1.0 + np.exp(-(logit(base_rate) + (direction * slope * source_values))))
    probabilities = np.clip(probabilities, 0.001, 0.95)

    return probabilities, {
        "source": source_name,
        "direction": direction,
        "slope": slope,
    }


def compute_block_missingness(
    row_groups: np.ndarray,
    profile_metadata: dict[str, Any],
    base_rate: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create block or group-dependent missingness probabilities from a shared profile."""
    elevated_groups = set(profile_metadata["elevated_groups"])
    group_boost = float(profile_metadata["group_boost"])
    probabilities = np.full(len(row_groups), base_rate, dtype=float)
    elevated_mask = np.isin(row_groups, list(elevated_groups))
    probabilities[elevated_mask] = np.clip(base_rate + group_boost, 0.001, 0.95)

    return probabilities, {
        "profile_id": profile_metadata["profile_id"],
        "pattern_type": profile_metadata["pattern_type"],
        "elevated_groups": profile_metadata["elevated_groups"],
        "group_boost": group_boost,
    }


def inject_missing_values(
    x: pd.DataFrame,
    rng: np.random.Generator,
    missing_rate: float,
    latent_target: np.ndarray,
    y: pd.Series,
    feature_metadata: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply mixed per-column missingness and return both masked data and metadata."""
    x = x.copy()
    source_x = x.copy()
    if missing_rate <= 0:
        return x, {
            "overall_missing_fraction": 0.0,
            "overall_masked_fraction": 0.0,
            "block_profiles": {},
            "columns": {},
        }

    mechanism_names = ["mcar", "feature_dependent_mar", "target_dependent", "row_group_block"]
    mechanism_probs = np.array([0.25, 0.35, 0.2, 0.2], dtype=float)
    block_profiles: dict[str, dict[str, Any]] = {}
    column_metadata: dict[str, dict[str, Any]] = {}
    masked_fractions: list[float] = []

    for column_name in x.columns:
        base_rate = sample_column_missing_rate(rng=rng, global_missing_rate=missing_rate)
        mechanism = str(rng.choice(mechanism_names, p=mechanism_probs))

        if mechanism == "feature_dependent_mar":
            probabilities, mechanism_params = compute_feature_dependent_missingness(
                x=source_x,
                column_name=column_name,
                rng=rng,
                base_rate=base_rate,
            )
        elif mechanism == "target_dependent":
            probabilities, mechanism_params = compute_target_dependent_missingness(
                latent_target=latent_target,
                y=y,
                rng=rng,
                base_rate=base_rate,
            )
        elif mechanism == "row_group_block":
            reuse_existing_profile = bool(block_profiles) and bool(rng.uniform() < 0.6)
            if reuse_existing_profile:
                profile_id = str(rng.choice(list(block_profiles.keys())))
                block_profile = block_profiles[profile_id]
            else:
                profile_id = f"profile_{len(block_profiles)}"
                block_profile = create_block_profile(rng=rng, n_rows=len(x), profile_id=profile_id)
                block_profiles[profile_id] = block_profile

            probabilities, mechanism_params = compute_block_missingness(
                row_groups=block_profile["row_groups"],
                profile_metadata=block_profile["metadata"],
                base_rate=base_rate,
            )
        else:
            probabilities, mechanism_params = compute_mcar_missingness(
                n_rows=len(x),
                base_rate=base_rate,
            )

        mask = rng.uniform(size=len(x)) < probabilities
        feature_info = feature_metadata.get(column_name, {})
        represented_as_category = bool(
            feature_info.get("feature_type") == CATEGORICAL and feature_info.get("missing_as_category")
        )
        if represented_as_category:
            x.loc[mask, column_name] = feature_info["missing_category_label"]
        else:
            x.loc[mask, column_name] = np.nan

        masked_fraction = float(np.mean(mask))
        masked_fractions.append(masked_fraction)
        column_metadata[column_name] = {
            "mechanism": mechanism,
            "base_rate": base_rate,
            "mean_probability": float(np.mean(probabilities)),
            "realized_missing_fraction": masked_fraction,
            "represented_as_category": represented_as_category,
            "parameters": mechanism_params,
        }
        if represented_as_category:
            column_metadata[column_name]["missing_category_label"] = feature_info["missing_category_label"]

    return x, {
        "overall_missing_fraction": float(x.isna().mean().mean()),
        "overall_masked_fraction": float(np.mean(masked_fractions)) if masked_fractions else 0.0,
        "block_profiles": {
            profile_id: profile["metadata"]
            for profile_id, profile in block_profiles.items()
        },
        "columns": column_metadata,
    }


def add_uninformative_features(
    x: pd.DataFrame,
    rng: np.random.Generator,
    n_noise_features: int,
    feature_metadata: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Append synthetic noise columns to reduce dataset purity."""
    x = x.copy()
    n_rows = len(x)
    noise_metadata: dict[str, dict[str, Any]] = {}

    for i in range(n_noise_features):
        kind = str(rng.choice(["gaussian", "shuffled_copy"]))
        col_name = f"noise_{i}"

        if kind == "gaussian" or x.shape[1] == 0:
            x[col_name] = rng.normal(0.0, 1.0, size=n_rows)
            noise_metadata[col_name] = {
                "feature_type": CONTINUOUS_NUMERIC,
                "informative": False,
                "noise_kind": "gaussian",
            }
            continue

        src = str(rng.choice(x.columns.tolist()))
        values = x[src].to_numpy(copy=True)
        rng.shuffle(values)
        x[col_name] = values
        src_metadata = feature_metadata.get(src, {})
        noise_metadata[col_name] = {
            "feature_type": src_metadata.get(
                "feature_type",
                CONTINUOUS_NUMERIC if pd.api.types.is_numeric_dtype(x[src]) else CATEGORICAL,
            ),
            "informative": False,
            "noise_kind": "shuffled_copy",
            "source_column": src,
        }
        if noise_metadata[col_name]["feature_type"] == ORDINAL_NUMERIC and "n_bins" in src_metadata:
            noise_metadata[col_name]["n_bins"] = src_metadata["n_bins"]
        if noise_metadata[col_name]["feature_type"] == CATEGORICAL:
            for key in ("n_categories", "category_labels", "label_mode", "label_permutation"):
                if key in src_metadata:
                    noise_metadata[col_name][key] = src_metadata[key]

    return x, noise_metadata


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


def generate_scm_classification_dataset(
    n_samples: int = 500,
    n_features: int = 12,
    n_nodes: int = 24,
    n_roots: int = 5,
    missing_rate: float = 0.05,
    uninformative_fraction: float = 0.2,
    categorical_fraction: float = 0.25,
    ordinal_fraction: float = 0.25,
    categorical_target_effect_fraction: float = 0.35,
    categorical_missing_as_category_fraction: float = 0.3,
    random_state: int = 0,
    n_classes: int = 2,
) -> SyntheticDataset:
    """Generate a synthetic classification dataset from an SCM-style DAG."""
    if n_features < 2:
        raise ValueError("n_features must be at least 2.")
    if n_nodes <= n_features + 2:
        raise ValueError("n_nodes should be larger than n_features + 2 to allow feature/target selection.")
    if n_roots < 1 or n_roots >= n_nodes:
        raise ValueError("n_roots must be in [1, n_nodes-1].")
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2.")
    if not 0.0 <= categorical_fraction <= 1.0:
        raise ValueError("categorical_fraction must be in [0, 1].")
    if not 0.0 <= ordinal_fraction <= 1.0:
        raise ValueError("ordinal_fraction must be in [0, 1].")
    if categorical_fraction + ordinal_fraction > 1.0:
        raise ValueError("categorical_fraction + ordinal_fraction must be at most 1.")
    if not 0.0 <= categorical_target_effect_fraction <= 1.0:
        raise ValueError("categorical_target_effect_fraction must be in [0, 1].")
    if not 0.0 <= categorical_missing_as_category_fraction <= 1.0:
        raise ValueError("categorical_missing_as_category_fraction must be in [0, 1].")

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

    latent_target = node_values[target_node].copy()
    x_dict: dict[str, np.ndarray] = {}
    feature_metadata: dict[str, dict[str, Any]] = {}
    for i, node_id in enumerate(feature_nodes):
        column_name = f"x{i}"
        raw_feature = node_values[node_id].copy()
        feature_type = choose_feature_type(
            rng=rng,
            categorical_fraction=categorical_fraction,
            ordinal_fraction=ordinal_fraction,
        )

        column_metadata: dict[str, Any] = {
            "feature_type": feature_type,
            "source_node": node_id,
            "informative": True,
        }
        if feature_type == CATEGORICAL:
            n_categories = int(rng.integers(3, 9))
            apply_target_effect = bool(rng.uniform() < categorical_target_effect_fraction)
            feature, target_effect, categorical_metadata = make_true_categorical_feature(
                latent_feature=raw_feature,
                rng=rng,
                n_categories=n_categories,
                apply_target_effect=apply_target_effect,
            )
            latent_target = latent_target + target_effect
            column_metadata.update(categorical_metadata)
        else:
            warped_feature = warp_feature(raw_feature, rng)
            column_metadata["numeric_transform"] = "warped"
            if feature_type == ORDINAL_NUMERIC:
                n_bins = int(rng.integers(3, 8))
                feature = discretize_values(warped_feature, n_bins=n_bins)
                column_metadata["n_bins"] = n_bins
            else:
                feature = warped_feature

        x_dict[column_name] = feature
        feature_metadata[column_name] = column_metadata

    x = pd.DataFrame(x_dict)

    y = make_classification_target(
        latent_target=latent_target,
        rng=rng,
        target_noise=target_noise,
        n_classes=n_classes,
        desired_class_probs=None,
    )

    n_noise_features = int(round(uninformative_fraction * x.shape[1]))
    x, noise_feature_metadata = add_uninformative_features(
        x,
        rng=rng,
        n_noise_features=n_noise_features,
        feature_metadata=feature_metadata,
    )
    feature_metadata.update(noise_feature_metadata)

    for column_name, column_metadata in feature_metadata.items():
        if column_metadata.get("feature_type") != CATEGORICAL:
            continue
        use_missing_category = bool(rng.uniform() < categorical_missing_as_category_fraction)
        column_metadata["missing_as_category"] = use_missing_category
        if use_missing_category:
            labels = list(column_metadata.get("category_labels", []))
            label_mode = str(column_metadata.get("label_mode", "string"))
            column_metadata["missing_category_label"] = sample_missing_category_label(
                rng=rng,
                labels=labels,
                label_mode=label_mode,
            )

    x, missingness_metadata = inject_missing_values(
        x,
        rng=rng,
        missing_rate=missing_rate,
        latent_target=latent_target,
        y=pd.Series(y, name="target"),
        feature_metadata=feature_metadata,
    )

    feature_type_counts = {
        CONTINUOUS_NUMERIC: sum(meta.get("feature_type") == CONTINUOUS_NUMERIC for meta in feature_metadata.values()),
        ORDINAL_NUMERIC: sum(meta.get("feature_type") == ORDINAL_NUMERIC for meta in feature_metadata.values()),
        CATEGORICAL: sum(meta.get("feature_type") == CATEGORICAL for meta in feature_metadata.values()),
    }

    info = {
        "target_node": target_node,
        "feature_nodes": feature_nodes,
        "n_nodes": n_nodes,
        "n_roots": n_roots,
        "n_classes": n_classes,
        "difficulty": difficulty,
        "missing_rate": missing_rate,
        "categorical_fraction": categorical_fraction,
        "ordinal_fraction": ordinal_fraction,
        "categorical_target_effect_fraction": categorical_target_effect_fraction,
        "categorical_missing_as_category_fraction": categorical_missing_as_category_fraction,
        "uninformative_fraction": uninformative_fraction,
        "class_balance": float(np.mean(y)) if n_classes == 2 else None,
        "class_distribution": {
            int(class_id): float(class_fraction)
            for class_id, class_fraction in pd.Series(y).value_counts(normalize=True).sort_index().items()
        },
        "graph_ops": [spec.op_name for spec in specs],
        "feature_selection_summary": selection_summary,
        "feature_type_counts": feature_type_counts,
        "feature_metadata": feature_metadata,
        "missingness_metadata": missingness_metadata,
    }

    return SyntheticDataset(
        X=x,
        y=pd.Series(y, name="target"),
        info=info,
    )


def generate_scm_binary_classification_dataset(
    n_samples: int = 500,
    n_features: int = 12,
    n_nodes: int = 24,
    n_roots: int = 5,
    missing_rate: float = 0.05,
    uninformative_fraction: float = 0.2,
    categorical_fraction: float = 0.25,
    ordinal_fraction: float = 0.25,
    categorical_target_effect_fraction: float = 0.35,
    categorical_missing_as_category_fraction: float = 0.3,
    random_state: int = 0,
    n_classes: int = 2,
) -> SyntheticDataset:
    """Backward-compatible wrapper for SCM-based classification dataset generation."""
    return generate_scm_classification_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_nodes=n_nodes,
        n_roots=n_roots,
        missing_rate=missing_rate,
        uninformative_fraction=uninformative_fraction,
        categorical_fraction=categorical_fraction,
        ordinal_fraction=ordinal_fraction,
        categorical_target_effect_fraction=categorical_target_effect_fraction,
        categorical_missing_as_category_fraction=categorical_missing_as_category_fraction,
        random_state=random_state,
        n_classes=n_classes,
    )
