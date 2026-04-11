"""Reusable realism-evaluation utilities for synthetic tabular datasets."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
import warnings

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .dataset import SyntheticDataset


@dataclass
class TabularDatasetBundle:
    """Normalized tabular dataset container used by evaluation helpers."""

    X: pd.DataFrame
    y: pd.Series
    name: str
    info: dict[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    """Describe a modeling family used in evaluation."""

    name: str
    family: str
    builder: Callable[[int, int], Any]
    optional_dependency: str | None = None


def get_optional_model_availability(
    model_availability: Mapping[str, bool] | None = None,
) -> dict[str, bool]:
    """Return optional model availability flags, merged with user overrides."""
    availability = {
        "xgboost": False,
        "lightgbm": False,
    }

    try:
        import xgboost  # noqa: F401

        availability["xgboost"] = True
    except Exception:
        availability["xgboost"] = False

    try:
        import lightgbm  # noqa: F401

        availability["lightgbm"] = True
    except Exception:
        availability["lightgbm"] = False

    if model_availability:
        availability.update({str(key): bool(value) for key, value in model_availability.items()})

    return availability


def build_default_stress_regimes(base_missing_rate: float = 0.05) -> dict[str, dict[str, Any]]:
    """Build default stress-test regime definitions for the generator."""
    high_missing_rate = float(max(base_missing_rate, 0.18))
    return {
        "easy": {
            "regime_overrides": {
                "difficulty": "easy",
            }
        },
        "hard": {
            "regime_overrides": {
                "difficulty": "hard",
            }
        },
        "sparse": {
            "regime_overrides": {
                "graph_sparsity": "sparse",
            }
        },
        "dense": {
            "regime_overrides": {
                "graph_sparsity": "dense",
            }
        },
        "linear": {
            "regime_overrides": {
                "mechanism_profile": "linear",
                "mechanism_complexity": "linear",
            }
        },
        "nonlinear": {
            "regime_overrides": {
                "mechanism_profile": "nonlinear",
                "mechanism_complexity": "nonlinear",
            }
        },
        "noisy": {
            "regime_overrides": {
                "difficulty": "hard",
                "target_noise": 0.45,
            }
        },
        "high_missingness": {
            "generator_kwargs": {
                "missing_rate": high_missing_rate,
            },
            "regime_overrides": {
                "missingness_style": "high_mcar",
                "effective_missing_rate": min(0.35, max(0.25, high_missing_rate)),
            },
        },
    }


def coerce_tabular_dataset(
    dataset: SyntheticDataset | TabularDatasetBundle | tuple[pd.DataFrame, pd.Series] | pd.DataFrame | str | Path,
    target_column: str = "target",
    name: str | None = None,
) -> TabularDatasetBundle:
    """Normalize common dataset inputs into a bundle."""
    info: dict[str, Any] = {}

    if isinstance(dataset, TabularDatasetBundle):
        bundle = dataset
        return TabularDatasetBundle(
            X=bundle.X.copy(),
            y=bundle.y.copy(),
            name=name or bundle.name,
            info=dict(bundle.info),
        )

    if isinstance(dataset, SyntheticDataset):
        bundle_name = name or "synthetic"
        return TabularDatasetBundle(
            X=dataset.X.copy(),
            y=dataset.y.copy(),
            name=bundle_name,
            info=dict(dataset.info),
        )

    if isinstance(dataset, (str, Path)):
        path = Path(dataset)
        frame = _load_dataframe(path)
        bundle_name = name or path.stem
        return coerce_tabular_dataset(frame, target_column=target_column, name=bundle_name)

    if isinstance(dataset, tuple) and len(dataset) == 2:
        x, y = dataset
        bundle_name = name or "dataset"
        x_frame = pd.DataFrame(x).reset_index(drop=True)
        y_series = pd.Series(y, name=target_column).reset_index(drop=True)
        return _finalize_bundle(x_frame, y_series, bundle_name, info)

    if isinstance(dataset, pd.DataFrame):
        if target_column not in dataset.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe.")
        frame = dataset.copy().reset_index(drop=True)
        y_series = frame.pop(target_column)
        bundle_name = name or "dataset"
        return _finalize_bundle(frame, pd.Series(y_series, name=target_column), bundle_name, info)

    raise TypeError(
        "Unsupported dataset type. Expected SyntheticDataset, (X, y), dataframe, or filesystem path."
    )


def evaluate_real_data_comparison(
    synthetic_dataset: SyntheticDataset | TabularDatasetBundle | tuple[pd.DataFrame, pd.Series] | pd.DataFrame | str | Path,
    real_datasets: Mapping[str, Any],
    target_column: str = "target",
    random_state: int = 0,
    model_availability: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Compare a synthetic dataset against one or more real tabular datasets."""
    synthetic_bundle = coerce_tabular_dataset(
        synthetic_dataset,
        target_column=target_column,
        name="synthetic",
    )
    real_bundles = _coerce_named_datasets(real_datasets, default_target_column=target_column)

    synthetic_profile = _profile_dataset(
        synthetic_bundle,
        random_state=random_state,
        model_availability=model_availability,
    )
    comparisons: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for dataset_name, real_bundle in real_bundles.items():
        real_profile = _profile_dataset(
            real_bundle,
            random_state=random_state,
            model_availability=model_availability,
        )
        feature_moments = _build_feature_moment_comparison(
            synthetic_profile["feature_moments"],
            real_profile["feature_moments"],
        )
        mutual_information = _build_feature_alignment_comparison(
            synthetic_profile["mutual_information"],
            real_profile["mutual_information"],
            value_column="mutual_information",
        )
        missingness_comparison = _build_feature_alignment_comparison(
            synthetic_profile["missingness"]["columns"],
            real_profile["missingness"]["columns"],
            value_column="missing_fraction",
        )

        summary_row = {
            "dataset": dataset_name,
            "real_rows": real_bundle.X.shape[0],
            "real_features": real_bundle.X.shape[1],
            "common_features": int(feature_moments["matched"].sum()) if not feature_moments.empty else 0,
            "mean_abs_skew_gap": _distribution_distance(
                synthetic_profile["feature_moments"]["skew"].to_numpy(),
                real_profile["feature_moments"]["skew"].to_numpy(),
            ),
            "mean_abs_kurtosis_gap": _distribution_distance(
                synthetic_profile["feature_moments"]["kurtosis"].to_numpy(),
                real_profile["feature_moments"]["kurtosis"].to_numpy(),
            ),
            "correlation_spectrum_gap": _distribution_distance(
                synthetic_profile["correlation"]["spectrum"],
                real_profile["correlation"]["spectrum"],
            ),
            "correlation_strength_gap": _distribution_distance(
                synthetic_profile["correlation"]["pairwise_abs"],
                real_profile["correlation"]["pairwise_abs"],
            ),
            "column_missingness_gap": _distribution_distance(
                synthetic_profile["missingness"]["columns"]["missing_fraction"].to_numpy(),
                real_profile["missingness"]["columns"]["missing_fraction"].to_numpy(),
            ),
            "row_missingness_gap": _distribution_distance(
                synthetic_profile["missingness"]["rows"]["missing_fraction"].to_numpy(),
                real_profile["missingness"]["rows"]["missing_fraction"].to_numpy(),
            ),
            "mutual_information_gap": _distribution_distance(
                synthetic_profile["mutual_information"]["mutual_information"].to_numpy(),
                real_profile["mutual_information"]["mutual_information"].to_numpy(),
            ),
            "near_constant_fraction_gap": abs(
                synthetic_profile["quality_summary"]["near_constant_fraction"]
                - real_profile["quality_summary"]["near_constant_fraction"]
            ),
            "noisy_feature_fraction_gap": abs(
                synthetic_profile["quality_summary"]["noisy_feature_fraction"]
                - real_profile["quality_summary"]["noisy_feature_fraction"]
            ),
            "simple_model_gap": abs(
                synthetic_profile["class_separability"]["simple_model_balanced_accuracy"]
                - real_profile["class_separability"]["simple_model_balanced_accuracy"]
            ),
            "strong_model_gap": abs(
                synthetic_profile["class_separability"]["strong_model_balanced_accuracy"]
                - real_profile["class_separability"]["strong_model_balanced_accuracy"]
            ),
        }
        summary_rows.append(summary_row)

        comparisons[dataset_name] = {
            "summary_table": pd.DataFrame([summary_row]),
            "feature_moments": feature_moments,
            "mutual_information": mutual_information,
            "missingness": missingness_comparison,
            "class_separability": pd.DataFrame(
                [
                    {
                        "dataset": "synthetic",
                        **synthetic_profile["class_separability"],
                    },
                    {
                        "dataset": dataset_name,
                        **real_profile["class_separability"],
                    },
                ]
            ),
            "figures": {
                "distribution_overview": _plot_real_comparison_overview(
                    synthetic_profile=synthetic_profile,
                    real_profile=real_profile,
                    real_name=dataset_name,
                ),
                "feature_alignment": _plot_feature_alignment(
                    feature_moments=feature_moments,
                    mutual_information=mutual_information,
                    real_name=dataset_name,
                ),
            },
        }

    summary_table = pd.DataFrame(summary_rows)
    if not summary_table.empty:
        summary_table = summary_table.sort_values(
            by=[
                "mean_abs_skew_gap",
                "correlation_spectrum_gap",
                "mutual_information_gap",
            ],
            kind="stable",
        )
    return {
        "synthetic_profile": synthetic_profile,
        "comparisons": comparisons,
        "summary_table": summary_table.reset_index(drop=True),
    }


def evaluate_model_family_behavior(
    dataset: SyntheticDataset | TabularDatasetBundle | tuple[pd.DataFrame, pd.Series] | pd.DataFrame | str | Path,
    target_column: str = "target",
    random_state: int = 0,
    test_size: float = 0.25,
    model_availability: Mapping[str, bool] | None = None,
    include_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate how different model families behave on the dataset."""
    bundle = coerce_tabular_dataset(dataset, target_column=target_column)
    include_set = {model_name for model_name in include_models} if include_models is not None else None
    model_specs = _build_model_specs(model_availability=model_availability)
    if include_set is not None:
        model_specs = [spec for spec in model_specs if spec.name in include_set]
    if not model_specs:
        empty_performance = pd.DataFrame(
            columns=[
                "model",
                "family",
                "status",
                "fit_time_sec",
                "train_accuracy",
                "train_balanced_accuracy",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "roc_auc_ovr",
                "log_loss",
                "generalization_gap",
            ]
        )
        return {
            "performance_table": empty_performance,
            "family_summary": pd.DataFrame(
                columns=[
                    "family",
                    "balanced_accuracy_mean",
                    "balanced_accuracy_max",
                    "balanced_accuracy_min",
                    "macro_f1_mean",
                    "macro_f1_max",
                    "macro_f1_min",
                    "fit_time_sec_mean",
                    "fit_time_sec_max",
                    "fit_time_sec_min",
                ]
            ),
            "dominant_model_family": None,
            "figures": {
                "model_performance": _message_figure("No models selected for evaluation."),
                "family_summary": _message_figure("No family summary available."),
            },
        }

    x_train, x_test, y_train, y_test = _train_test_split(bundle.X, bundle.y, random_state, test_size)
    rows: list[dict[str, Any]] = []

    for model_spec in model_specs:
        row = {
            "model": model_spec.name,
            "family": model_spec.family,
            "status": "ok",
        }
        start = perf_counter()
        try:
            pipeline = Pipeline(
                [
                    ("preprocess", _build_modeling_preprocessor(bundle.X, bundle.info)),
                    ("model", model_spec.builder(random_state, bundle.y.nunique())),
                ]
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                pipeline.fit(x_train, y_train)
            fit_time = perf_counter() - start

            train_predictions = pipeline.predict(x_train)
            test_predictions = pipeline.predict(x_test)
            train_scores = _prediction_scores(pipeline, x_train)
            test_scores = _prediction_scores(pipeline, x_test)

            row.update(
                {
                    "fit_time_sec": fit_time,
                    "train_accuracy": accuracy_score(y_train, train_predictions),
                    "train_balanced_accuracy": balanced_accuracy_score(y_train, train_predictions),
                    "accuracy": accuracy_score(y_test, test_predictions),
                    "balanced_accuracy": balanced_accuracy_score(y_test, test_predictions),
                    "macro_f1": f1_score(y_test, test_predictions, average="macro"),
                    "roc_auc_ovr": _safe_roc_auc(y_test, test_scores),
                    "log_loss": _safe_log_loss(y_test, test_scores, labels=np.unique(bundle.y)),
                }
            )
            row["generalization_gap"] = row["train_balanced_accuracy"] - row["balanced_accuracy"]
        except Exception as exc:
            row.update(
                {
                    "fit_time_sec": perf_counter() - start,
                    "train_accuracy": np.nan,
                    "train_balanced_accuracy": np.nan,
                    "accuracy": np.nan,
                    "balanced_accuracy": np.nan,
                    "macro_f1": np.nan,
                    "roc_auc_ovr": np.nan,
                    "log_loss": np.nan,
                    "generalization_gap": np.nan,
                    "status": "error",
                    "error": str(exc),
                }
            )
        rows.append(row)

    performance_table = pd.DataFrame(rows).sort_values(
        by=["balanced_accuracy", "macro_f1", "fit_time_sec"],
        ascending=[False, False, True],
        kind="stable",
    )
    valid_rows = performance_table[performance_table["status"] == "ok"].copy()
    family_summary = (
        valid_rows.groupby("family", dropna=False)[["balanced_accuracy", "macro_f1", "fit_time_sec"]]
        .agg(["mean", "max", "min"])
        .pipe(_flatten_agg_columns)
        .reset_index()
        .sort_values("balanced_accuracy_max", ascending=False, kind="stable")
    )
    dominant_model_family = (
        valid_rows.iloc[0]["family"] if not valid_rows.empty else None
    )

    return {
        "performance_table": performance_table.reset_index(drop=True),
        "family_summary": family_summary.reset_index(drop=True),
        "dominant_model_family": dominant_model_family,
        "figures": {
            "model_performance": _plot_model_performance(performance_table),
            "family_summary": _plot_family_summary(family_summary),
        },
    }


def evaluate_feature_realism(
    dataset: SyntheticDataset | TabularDatasetBundle | tuple[pd.DataFrame, pd.Series] | pd.DataFrame | str | Path,
    target_column: str = "target",
    random_state: int = 0,
    histogram_max_columns: int = 12,
    interaction_feature_limit: int = 10,
) -> dict[str, Any]:
    """Run direct feature realism checks and return tables plus figures."""
    bundle = coerce_tabular_dataset(dataset, target_column=target_column)
    feature_types = _infer_feature_types(bundle.X, bundle.info)
    mutual_information = _compute_mutual_information(bundle, random_state=random_state)
    quality_table, quality_summary = _compute_feature_quality_table(
        bundle.X,
        bundle.info,
        mutual_information,
    )
    missingness = _compute_missingness(bundle.X)
    feature_moments = _compute_feature_moments(bundle.X, bundle.info)
    numeric_summary = (
        feature_moments.join(
            mutual_information.set_index("feature"),
            how="left",
        )
        .join(quality_table.set_index("feature")[["dominant_fraction", "near_constant", "noisy_proxy"]], how="left")
        .reset_index()
        .rename(columns={"index": "feature"})
        .sort_values("mutual_information", ascending=False, kind="stable")
    )
    categorical_summary = _compute_categorical_cardinality_summary(
        bundle.X,
        bundle.info,
        mutual_information,
        quality_table,
    )
    interaction_strength = _compute_interaction_strength_proxies(
        bundle,
        feature_types=feature_types,
        mutual_information=mutual_information,
        random_state=random_state,
        feature_limit=interaction_feature_limit,
    )
    redundancy = _compute_redundancy_table(bundle.X, bundle.info)
    target_leakage = _compute_target_leakage_proxies(
        bundle,
        mutual_information=mutual_information,
        random_state=random_state,
    )

    summary_table = pd.DataFrame(
        [
            {
                "rows": bundle.X.shape[0],
                "features": bundle.X.shape[1],
                "numeric_features": len(feature_types["numeric"]),
                "categorical_features": len(feature_types["categorical"]),
                "overall_missing_fraction": missingness["columns"]["missing_fraction"].mean(),
                "near_constant_fraction": quality_summary["near_constant_fraction"],
                "noisy_feature_fraction": quality_summary["noisy_feature_fraction"],
                "max_interaction_uplift": interaction_strength["interaction_uplift"].max()
                if not interaction_strength.empty
                else np.nan,
                "max_redundancy": redundancy["abs_spearman_correlation"].max() if not redundancy.empty else np.nan,
                "top_single_feature_proxy": target_leakage["single_feature_balanced_accuracy"].max()
                if not target_leakage.empty
                else np.nan,
            }
        ]
    )

    return {
        "summary_table": summary_table,
        "numeric_feature_summary": numeric_summary.reset_index(drop=True),
        "categorical_feature_summary": categorical_summary.reset_index(drop=True),
        "missingness": missingness,
        "quality_table": quality_table.reset_index(drop=True),
        "interaction_strength_proxies": interaction_strength.reset_index(drop=True),
        "redundancy_table": redundancy.reset_index(drop=True),
        "target_leakage_proxies": target_leakage.reset_index(drop=True),
        "figures": {
            "numeric_histograms": _plot_numeric_histograms(
                bundle,
                feature_moments,
                max_columns=histogram_max_columns,
            ),
            "categorical_cardinality": _plot_categorical_cardinality(categorical_summary),
            "missingness_per_column": _plot_missingness(missingness["columns"]),
        },
    }


def evaluate_diversity_across_seeds(
    generator_fn: Callable[..., Any],
    generator_kwargs: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = tuple(range(10)),
    random_state: int = 0,
    model_availability: Mapping[str, bool] | None = None,
    include_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generate many datasets and summarize variability across seeds."""
    run_rows: list[dict[str, Any]] = []
    generator_kwargs = dict(generator_kwargs or {})

    for seed in seeds:
        dataset = generator_fn(**{**generator_kwargs, "random_state": int(seed)})
        bundle = coerce_tabular_dataset(dataset, name=f"seed_{seed}")
        run_rows.append(
            _summarize_generated_dataset(
                bundle=bundle,
                seed=int(seed),
                random_state=random_state,
                model_availability=model_availability,
                include_models=include_models,
            )
        )

    seed_metrics = pd.DataFrame(run_rows).sort_values("seed", kind="stable")
    numeric_summary = (
        seed_metrics.select_dtypes(include=[np.number])
        .agg(["mean", "std", "min", "max"])
        .T.reset_index()
        .rename(columns={"index": "metric"})
    )
    categorical_summary = _build_categorical_summary(
        seed_metrics,
        columns=[
            "difficulty_level",
            "graph_sparsity",
            "missingness_style",
            "dominant_model_family",
            "best_model",
        ],
    )

    return {
        "seed_metrics": seed_metrics.reset_index(drop=True),
        "aggregate_numeric_summary": numeric_summary.reset_index(drop=True),
        "aggregate_categorical_summary": categorical_summary.reset_index(drop=True),
        "figures": {
            "diversity_overview": _plot_diversity_overview(seed_metrics),
        },
    }


def evaluate_stress_regimes(
    generator_fn: Callable[..., Any],
    base_generator_kwargs: Mapping[str, Any] | None = None,
    regime_definitions: Mapping[str, Mapping[str, Any]] | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    random_state: int = 0,
    model_availability: Mapping[str, bool] | None = None,
    include_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate generator behavior under user-specified stress regimes."""
    base_generator_kwargs = dict(base_generator_kwargs or {})
    if regime_definitions is None:
        regime_definitions = build_default_stress_regimes(
            base_missing_rate=float(base_generator_kwargs.get("missing_rate", 0.05))
        )

    rows: list[dict[str, Any]] = []
    for regime_name, definition in regime_definitions.items():
        definition_kwargs = dict(definition.get("generator_kwargs", {}))
        regime_overrides = dict(base_generator_kwargs.get("regime_overrides", {}))
        regime_overrides.update(dict(definition.get("regime_overrides", {})))
        merged_generator_kwargs = {**base_generator_kwargs, **definition_kwargs}
        if regime_overrides:
            merged_generator_kwargs["regime_overrides"] = regime_overrides

        for seed in seeds:
            dataset = generator_fn(**{**merged_generator_kwargs, "random_state": int(seed)})
            bundle = coerce_tabular_dataset(dataset, name=f"{regime_name}_{seed}")
            row = _summarize_generated_dataset(
                bundle=bundle,
                seed=int(seed),
                random_state=random_state,
                model_availability=model_availability,
                include_models=include_models,
            )
            row["regime"] = regime_name
            rows.append(row)

    regime_seed_metrics = pd.DataFrame(rows).sort_values(["regime", "seed"], kind="stable")
    regime_summary = (
        regime_seed_metrics.groupby("regime", dropna=False)[
            [
                "difficulty_score",
                "class_balance",
                "minority_class_fraction",
                "overall_missing_fraction",
                "near_constant_fraction",
                "noisy_feature_fraction",
                "mean_abs_correlation",
                "best_balanced_accuracy",
                "simple_model_balanced_accuracy",
                "strong_model_balanced_accuracy",
            ]
        ]
        .agg(["mean", "std", "min", "max"])
        .pipe(_flatten_agg_columns)
        .reset_index()
    )
    dominant_family_table = _build_categorical_summary(
        regime_seed_metrics,
        columns=["regime", "dominant_model_family"],
    )

    return {
        "regime_seed_metrics": regime_seed_metrics.reset_index(drop=True),
        "regime_summary": regime_summary.reset_index(drop=True),
        "dominant_model_family_summary": dominant_family_table.reset_index(drop=True),
        "figures": {
            "stress_overview": _plot_stress_overview(regime_seed_metrics, regime_summary),
        },
    }


def _load_dataframe(path: Path) -> pd.DataFrame:
    """Load a dataframe from a supported local path."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported dataset file type: {path.suffix}")


def _finalize_bundle(
    x_frame: pd.DataFrame,
    y_series: pd.Series,
    name: str,
    info: Mapping[str, Any] | None,
) -> TabularDatasetBundle:
    """Validate bundle contents and align indices."""
    if len(x_frame) != len(y_series):
        raise ValueError("Feature dataframe and target series must have the same number of rows.")
    if y_series.isna().any():
        raise ValueError("Target series cannot contain missing values.")
    return TabularDatasetBundle(
        X=x_frame.reset_index(drop=True),
        y=y_series.reset_index(drop=True),
        name=name,
        info=dict(info or {}),
    )


def _coerce_named_datasets(
    datasets: Mapping[str, Any],
    default_target_column: str,
) -> dict[str, TabularDatasetBundle]:
    """Normalize a mapping of named datasets into bundles."""
    bundles: dict[str, TabularDatasetBundle] = {}
    for name, value in datasets.items():
        target_column = default_target_column
        dataset_object = value
        if isinstance(value, Mapping):
            dataset_object = value.get("dataset", value.get("path"))
            target_column = str(value.get("target_column", default_target_column))
        bundles[str(name)] = coerce_tabular_dataset(
            dataset_object,
            target_column=target_column,
            name=str(name),
        )
    return bundles


def _infer_feature_types(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Infer numeric and categorical columns for mixed-type modeling."""
    feature_metadata = dict((info or {}).get("feature_metadata", {}))
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []

    for column in x.columns:
        series = x[column]
        declared_type = str(feature_metadata.get(column, {}).get("feature_type", ""))

        if declared_type == "categorical":
            categorical_columns.append(column)
            continue
        if declared_type in {"continuous_numeric", "ordinal_numeric"}:
            numeric_columns.append(column)
            continue
        if pd.api.types.is_bool_dtype(series.dtype):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_categorical_dtype(series.dtype):
            categorical_columns.append(column)
            continue
        if pd.api.types.is_integer_dtype(series.dtype):
            non_missing_unique = series.nunique(dropna=True)
            unique_ratio = float(non_missing_unique / max(len(series), 1))
            if non_missing_unique <= 10 and unique_ratio <= 0.05:
                categorical_columns.append(column)
            else:
                numeric_columns.append(column)
            continue
        numeric_columns.append(column)

    return {
        "numeric": numeric_columns,
        "categorical": categorical_columns,
    }


def _build_modeling_preprocessor(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None = None,
) -> ColumnTransformer:
    """Create a reusable mixed-type preprocessing transformer."""
    feature_types = _infer_feature_types(x, info)
    transformers: list[tuple[str, Any, list[str]]] = []

    if feature_types["numeric"]:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                feature_types["numeric"],
            )
        )
    if feature_types["categorical"]:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                feature_types["categorical"],
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _analysis_frame(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[bool], dict[str, list[str]]]:
    """Create a numeric analysis frame plus discrete-feature mask."""
    feature_types = _infer_feature_types(x, info)
    encoded_columns: dict[str, np.ndarray] = {}
    discrete_mask: list[bool] = []

    for column in x.columns:
        series = x[column]
        if column in feature_types["categorical"]:
            filled = series.astype("string").fillna("__MISSING__")
            codes, _ = pd.factorize(filled, sort=True)
            encoded_columns[column] = codes.astype(float)
            discrete_mask.append(True)
        else:
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().any():
                filled_numeric = numeric.fillna(float(numeric.median()))
            else:
                filled_numeric = pd.Series(np.zeros(len(numeric), dtype=float), index=numeric.index)
            encoded_columns[column] = filled_numeric.to_numpy(dtype=float)
            discrete_mask.append(False)

    return pd.DataFrame(encoded_columns, index=x.index), discrete_mask, feature_types


def _compute_feature_moments(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute per-feature skew and kurtosis for numeric columns."""
    feature_types = _infer_feature_types(x, info)
    rows: list[dict[str, Any]] = []
    for column in feature_types["numeric"]:
        series = pd.to_numeric(x[column], errors="coerce")
        rows.append(
            {
                "feature": column,
                "skew": float(series.skew(skipna=True)),
                "kurtosis": float(series.kurt(skipna=True)),
                "mean": float(series.mean(skipna=True)),
                "std": float(series.std(skipna=True)),
                "missing_fraction": float(series.isna().mean()),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["feature", "skew", "kurtosis", "mean", "std", "missing_fraction"]
        ).set_index("feature")
    return pd.DataFrame(rows).set_index("feature").sort_index()


def _compute_missingness(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Summarize missingness at the column and row level."""
    column_table = pd.DataFrame(
        {
            "feature": x.columns,
            "missing_fraction": x.isna().mean().to_numpy(),
            "missing_count": x.isna().sum().to_numpy(),
            "non_missing_count": x.notna().sum().to_numpy(),
        }
    ).sort_values("missing_fraction", ascending=False, kind="stable")
    row_missing_fraction = x.isna().mean(axis=1)
    row_table = pd.DataFrame(
        {
            "row_index": np.arange(len(x)),
            "missing_fraction": row_missing_fraction.to_numpy(),
            "missing_count": x.isna().sum(axis=1).to_numpy(),
        }
    )
    return {
        "columns": column_table.reset_index(drop=True),
        "rows": row_table.reset_index(drop=True),
    }


def _compute_mutual_information(
    bundle: TabularDatasetBundle,
    random_state: int = 0,
) -> pd.DataFrame:
    """Estimate per-feature mutual information with the target."""
    analysis_frame, discrete_mask, _ = _analysis_frame(bundle.X, bundle.info)
    if analysis_frame.empty:
        return pd.DataFrame(columns=["feature", "mutual_information"])
    mi_values = mutual_info_classif(
        analysis_frame,
        bundle.y,
        discrete_features=discrete_mask,
        random_state=random_state,
    )
    return pd.DataFrame(
        {
            "feature": analysis_frame.columns,
            "mutual_information": mi_values,
        }
    ).sort_values("mutual_information", ascending=False, kind="stable")


def _compute_feature_quality_table(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None,
    mutual_information: pd.DataFrame,
    near_constant_threshold: float = 0.98,
    noisy_corr_threshold: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate near-constant and noisy-feature fractions."""
    analysis_frame, _, _ = _analysis_frame(x, info)
    if analysis_frame.shape[1] > 1:
        correlation_matrix = analysis_frame.corr(method="spearman").abs().fillna(0.0)
        diagonal_mask = np.eye(correlation_matrix.shape[0], dtype=bool)
        max_abs_corr = correlation_matrix.mask(diagonal_mask, other=0.0).max(axis=1)
    else:
        max_abs_corr = pd.Series(0.0, index=analysis_frame.columns)

    mi_lookup = mutual_information.set_index("feature")["mutual_information"].to_dict()
    if mutual_information.empty:
        mi_threshold = 0.0
    else:
        mi_threshold = max(0.01, float(mutual_information["mutual_information"].quantile(0.20)))

    rows: list[dict[str, Any]] = []
    for column in x.columns:
        value_distribution = x[column].value_counts(dropna=False, normalize=True)
        dominant_fraction = float(value_distribution.iloc[0]) if not value_distribution.empty else 1.0
        mi_value = float(mi_lookup.get(column, 0.0))
        max_corr = float(max_abs_corr.get(column, 0.0))
        near_constant = dominant_fraction >= near_constant_threshold or x[column].nunique(dropna=False) <= 1
        noisy_proxy = (mi_value <= mi_threshold) and (max_corr <= noisy_corr_threshold) and not near_constant
        rows.append(
            {
                "feature": column,
                "dominant_fraction": dominant_fraction,
                "nunique_including_missing": int(x[column].nunique(dropna=False)),
                "mutual_information": mi_value,
                "max_abs_spearman_corr": max_corr,
                "near_constant": bool(near_constant),
                "noisy_proxy": bool(noisy_proxy),
            }
        )

    quality_table = pd.DataFrame(rows).sort_values(
        by=["near_constant", "noisy_proxy", "mutual_information"],
        ascending=[False, False, True],
        kind="stable",
    )
    return quality_table, {
        "near_constant_fraction": float(quality_table["near_constant"].mean()) if not quality_table.empty else 0.0,
        "noisy_feature_fraction": float(quality_table["noisy_proxy"].mean()) if not quality_table.empty else 0.0,
    }


def _compute_correlation_profile(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute pairwise-correlation spectrum on an encoded feature view."""
    analysis_frame, _, _ = _analysis_frame(x, info)
    if analysis_frame.shape[1] <= 1:
        return {
            "matrix": (
                pd.DataFrame(np.eye(1), index=analysis_frame.columns, columns=analysis_frame.columns)
                if analysis_frame.shape[1] == 1
                else pd.DataFrame(index=analysis_frame.columns, columns=analysis_frame.columns, dtype=float)
            ),
            "spectrum": np.array([1.0]) if analysis_frame.shape[1] == 1 else np.array([], dtype=float),
            "pairwise_abs": np.array([], dtype=float),
        }

    correlation_matrix = analysis_frame.corr(method="spearman").fillna(0.0)
    eigenvalues = np.linalg.eigvalsh(correlation_matrix.to_numpy())
    upper_indices = np.triu_indices_from(correlation_matrix, k=1)
    pairwise_abs = np.abs(correlation_matrix.to_numpy()[upper_indices])
    return {
        "matrix": correlation_matrix,
        "spectrum": np.sort(np.real(eigenvalues))[::-1],
        "pairwise_abs": np.sort(pairwise_abs)[::-1],
    }


def _compute_categorical_cardinality_summary(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None,
    mutual_information: pd.DataFrame,
    quality_table: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize categorical feature cardinality and concentration."""
    feature_types = _infer_feature_types(x, info)
    mi_lookup = mutual_information.set_index("feature")["mutual_information"].to_dict()
    quality_lookup = quality_table.set_index("feature").to_dict(orient="index")
    rows: list[dict[str, Any]] = []

    for column in feature_types["categorical"]:
        series = x[column]
        value_counts = series.value_counts(dropna=False)
        rows.append(
            {
                "feature": column,
                "cardinality": int(series.nunique(dropna=True)),
                "dominant_fraction": float(value_counts.iloc[0] / len(series)) if len(series) else 1.0,
                "missing_fraction": float(series.isna().mean()),
                "mutual_information": float(mi_lookup.get(column, 0.0)),
                "near_constant": bool(quality_lookup.get(column, {}).get("near_constant", False)),
                "noisy_proxy": bool(quality_lookup.get(column, {}).get("noisy_proxy", False)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["cardinality", "mutual_information"],
        ascending=[False, False],
        kind="stable",
    ) if rows else pd.DataFrame(
        columns=[
            "feature",
            "cardinality",
            "dominant_fraction",
            "missing_fraction",
            "mutual_information",
            "near_constant",
            "noisy_proxy",
        ]
    )


def _discretize_series(series: pd.Series, is_categorical: bool, max_bins: int = 8) -> pd.Series:
    """Convert a feature into a discrete representation for interaction analysis."""
    if is_categorical:
        return series.astype("string").fillna("__MISSING__")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() <= 1 or numeric.nunique(dropna=True) <= 1:
        return pd.Series(["__CONSTANT__"] * len(series), index=series.index, dtype="string")

    bins = int(min(max_bins, max(2, numeric.nunique(dropna=True))))
    token_series = pd.Series("__MISSING__", index=series.index, dtype="string")
    non_missing = numeric.dropna()
    binned = pd.qcut(non_missing, q=bins, duplicates="drop")
    token_series.loc[non_missing.index] = binned.astype("string")
    return token_series.fillna("__MISSING__")


def _compute_interaction_strength_proxies(
    bundle: TabularDatasetBundle,
    feature_types: Mapping[str, list[str]],
    mutual_information: pd.DataFrame,
    random_state: int,
    feature_limit: int = 10,
) -> pd.DataFrame:
    """Estimate pairwise interaction strength by joint-MI uplift."""
    if bundle.X.shape[1] < 2:
        return pd.DataFrame(
            columns=[
                "feature_a",
                "feature_b",
                "mi_feature_a",
                "mi_feature_b",
                "joint_mutual_information",
                "interaction_uplift",
            ]
        )

    mi_lookup = mutual_information.set_index("feature")["mutual_information"].to_dict()
    ranked_features = mutual_information["feature"].tolist()[:feature_limit] if not mutual_information.empty else list(bundle.X.columns[:feature_limit])
    token_cache = {
        column: _discretize_series(
            bundle.X[column],
            is_categorical=column in feature_types["categorical"],
        )
        for column in ranked_features
    }
    rows: list[dict[str, Any]] = []
    for feature_a, feature_b in combinations(ranked_features, 2):
        joint_tokens = token_cache[feature_a].astype("string") + "||" + token_cache[feature_b].astype("string")
        joint_codes, _ = pd.factorize(joint_tokens, sort=False)
        joint_mi = mutual_info_classif(
            joint_codes.reshape(-1, 1),
            bundle.y,
            discrete_features=True,
            random_state=random_state,
        )[0]
        feature_a_mi = float(mi_lookup.get(feature_a, 0.0))
        feature_b_mi = float(mi_lookup.get(feature_b, 0.0))
        rows.append(
            {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "mi_feature_a": feature_a_mi,
                "mi_feature_b": feature_b_mi,
                "joint_mutual_information": float(joint_mi),
                "interaction_uplift": float(joint_mi - max(feature_a_mi, feature_b_mi)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["interaction_uplift", "joint_mutual_information"],
        ascending=[False, False],
        kind="stable",
    )


def _compute_redundancy_table(
    x: pd.DataFrame,
    info: Mapping[str, Any] | None,
) -> pd.DataFrame:
    """Estimate pairwise feature redundancy through encoded Spearman correlation."""
    analysis_frame, _, _ = _analysis_frame(x, info)
    if analysis_frame.shape[1] < 2:
        return pd.DataFrame(columns=["feature_a", "feature_b", "abs_spearman_correlation"])

    correlation_matrix = analysis_frame.corr(method="spearman").abs().fillna(0.0)
    rows: list[dict[str, Any]] = []
    for i, feature_a in enumerate(correlation_matrix.columns):
        for j, feature_b in enumerate(correlation_matrix.columns):
            if j <= i:
                continue
            rows.append(
                {
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "abs_spearman_correlation": float(correlation_matrix.iloc[i, j]),
                }
            )
    return pd.DataFrame(rows).sort_values(
        by="abs_spearman_correlation",
        ascending=False,
        kind="stable",
    )


def _compute_target_leakage_proxies(
    bundle: TabularDatasetBundle,
    mutual_information: pd.DataFrame,
    random_state: int,
) -> pd.DataFrame:
    """Estimate univariate target-leakage proxies."""
    x_train, x_test, y_train, y_test = _train_test_split(bundle.X, bundle.y, random_state, test_size=0.25)
    mi_lookup = mutual_information.set_index("feature")["mutual_information"].to_dict()
    rows: list[dict[str, Any]] = []

    for column in bundle.X.columns:
        single_feature_frame = bundle.X[[column]].copy()
        pipeline = Pipeline(
            [
                ("preprocess", _build_modeling_preprocessor(single_feature_frame, bundle.info)),
                ("model", DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=random_state)),
            ]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            pipeline.fit(x_train[[column]], y_train)
        predictions = pipeline.predict(x_test[[column]])
        rows.append(
            {
                "feature": column,
                "single_feature_balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "single_feature_accuracy": accuracy_score(y_test, predictions),
                "mutual_information": float(mi_lookup.get(column, 0.0)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["single_feature_balanced_accuracy", "mutual_information"],
        ascending=[False, False],
        kind="stable",
    )


def _profile_dataset(
    bundle: TabularDatasetBundle,
    random_state: int,
    model_availability: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Build the reusable profile used by several public evaluation functions."""
    feature_moments = _compute_feature_moments(bundle.X, bundle.info)
    mutual_information = _compute_mutual_information(bundle, random_state=random_state)
    quality_table, quality_summary = _compute_feature_quality_table(
        bundle.X,
        bundle.info,
        mutual_information,
    )
    model_behavior = evaluate_model_family_behavior(
        bundle,
        random_state=random_state,
        model_availability=model_availability,
        include_models=[
            "dummy_baseline",
            "logistic_regression",
            "random_forest",
            "xgboost",
            "lightgbm",
        ],
    )
    return {
        "feature_moments": feature_moments,
        "mutual_information": mutual_information,
        "quality_table": quality_table,
        "quality_summary": quality_summary,
        "missingness": _compute_missingness(bundle.X),
        "correlation": _compute_correlation_profile(bundle.X, bundle.info),
        "model_behavior": model_behavior["performance_table"],
        "class_separability": _summarize_class_separability(model_behavior["performance_table"]),
    }


def _summarize_class_separability(performance_table: pd.DataFrame) -> dict[str, Any]:
    """Summarize simple-vs-strong separability from model behavior output."""
    valid_rows = performance_table[performance_table["status"] == "ok"].copy()
    if valid_rows.empty:
        return {
            "simple_model": None,
            "simple_model_balanced_accuracy": np.nan,
            "strong_model": None,
            "strong_model_balanced_accuracy": np.nan,
            "best_model": None,
            "best_balanced_accuracy": np.nan,
        }

    simple_candidates = valid_rows[valid_rows["model"].isin(["dummy_baseline", "logistic_regression"])]
    strong_candidates = valid_rows[
        valid_rows["model"].isin(["random_forest", "xgboost", "lightgbm", "svm", "shallow_mlp"])
    ]
    if simple_candidates.empty:
        simple_candidates = valid_rows
    if strong_candidates.empty:
        strong_candidates = valid_rows

    simple_row = simple_candidates.sort_values("balanced_accuracy", ascending=False, kind="stable").iloc[0]
    strong_row = strong_candidates.sort_values("balanced_accuracy", ascending=False, kind="stable").iloc[0]
    best_row = valid_rows.sort_values("balanced_accuracy", ascending=False, kind="stable").iloc[0]
    return {
        "simple_model": simple_row["model"],
        "simple_model_balanced_accuracy": float(simple_row["balanced_accuracy"]),
        "strong_model": strong_row["model"],
        "strong_model_balanced_accuracy": float(strong_row["balanced_accuracy"]),
        "best_model": best_row["model"],
        "best_balanced_accuracy": float(best_row["balanced_accuracy"]),
    }


def _build_model_specs(
    model_availability: Mapping[str, bool] | None = None,
) -> list[ModelSpec]:
    """Build the ordered list of model families to evaluate."""
    availability = get_optional_model_availability(model_availability)
    model_specs: list[ModelSpec] = [
        ModelSpec(
            name="dummy_baseline",
            family="baseline",
            builder=lambda random_state, n_classes: DummyClassifier(strategy="prior"),
        ),
        ModelSpec(
            name="logistic_regression",
            family="linear",
            builder=lambda random_state, n_classes: LogisticRegression(
                max_iter=2000,
                random_state=random_state,
            ),
        ),
        ModelSpec(
            name="random_forest",
            family="tree_ensemble",
            builder=lambda random_state, n_classes: RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            name="svm",
            family="kernel",
            builder=lambda random_state, n_classes: SVC(
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=random_state,
            ),
        ),
        ModelSpec(
            name="shallow_mlp",
            family="neural",
            builder=lambda random_state, n_classes: MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=400,
                early_stopping=True,
                random_state=random_state,
            ),
        ),
    ]

    if availability.get("xgboost", False):
        model_specs.append(
            ModelSpec(
                name="xgboost",
                family="boosting",
                builder=_build_xgboost_classifier,
                optional_dependency="xgboost",
            )
        )
    if availability.get("lightgbm", False):
        model_specs.append(
            ModelSpec(
                name="lightgbm",
                family="boosting",
                builder=_build_lightgbm_classifier,
                optional_dependency="lightgbm",
            )
        )
    return model_specs


def _build_xgboost_classifier(random_state: int, n_classes: int) -> Any:
    """Create an XGBoost classifier lazily."""
    import xgboost as xgb

    params: dict[str, Any] = {
        "n_estimators": 250,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": 0,
    }
    if n_classes <= 2:
        params.update({"objective": "binary:logistic", "eval_metric": "logloss"})
    else:
        params.update(
            {
                "objective": "multi:softprob",
                "num_class": n_classes,
                "eval_metric": "mlogloss",
            }
        )
    return xgb.XGBClassifier(**params)


def _build_lightgbm_classifier(random_state: int, n_classes: int) -> Any:
    """Create a LightGBM classifier lazily."""
    import lightgbm as lgb

    params: dict[str, Any] = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if n_classes <= 2:
        params["objective"] = "binary"
    else:
        params.update({"objective": "multiclass", "num_class": n_classes})
    return lgb.LGBMClassifier(**params)


def _train_test_split(
    x: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a robust train-test split with stratification when feasible."""
    class_counts = y.value_counts()
    stratify = y if class_counts.min() >= 2 and y.nunique() > 1 else None
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def _prediction_scores(model: Pipeline, x: pd.DataFrame) -> np.ndarray | None:
    """Extract probability-like scores when the estimator supports them."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    if hasattr(model, "decision_function"):
        decision = model.decision_function(x)
        if decision.ndim == 1:
            probabilities = 1.0 / (1.0 + np.exp(-decision))
            return np.column_stack([1.0 - probabilities, probabilities])
        stabilized = decision - np.max(decision, axis=1, keepdims=True)
        exp_values = np.exp(stabilized)
        return exp_values / exp_values.sum(axis=1, keepdims=True)
    return None


def _safe_roc_auc(y_true: pd.Series, y_scores: np.ndarray | None) -> float:
    """Compute ROC AUC when probability-like scores are available."""
    if y_scores is None:
        return np.nan
    try:
        if y_scores.ndim == 1:
            return float(roc_auc_score(y_true, y_scores))
        if y_scores.shape[1] == 2:
            return float(roc_auc_score(y_true, y_scores[:, 1]))
        return float(roc_auc_score(y_true, y_scores, multi_class="ovr", average="macro"))
    except Exception:
        return np.nan


def _safe_log_loss(y_true: pd.Series, y_scores: np.ndarray | None, labels: np.ndarray) -> float:
    """Compute log loss when scores are available."""
    if y_scores is None:
        return np.nan
    try:
        return float(log_loss(y_true, y_scores, labels=labels))
    except Exception:
        return np.nan


def _distribution_distance(
    left: Sequence[float] | np.ndarray,
    right: Sequence[float] | np.ndarray,
    quantiles: int = 25,
) -> float:
    """Compare two 1D distributions by average absolute quantile gap."""
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    left_values = left_values[np.isfinite(left_values)]
    right_values = right_values[np.isfinite(right_values)]
    if left_values.size == 0 or right_values.size == 0:
        return np.nan
    grid = np.linspace(0.0, 1.0, quantiles)
    return float(np.mean(np.abs(np.quantile(left_values, grid) - np.quantile(right_values, grid))))


def _build_feature_moment_comparison(
    synthetic_moments: pd.DataFrame,
    real_moments: pd.DataFrame,
) -> pd.DataFrame:
    """Align per-feature moment summaries when schemas overlap, else compare by rank."""
    common_features = sorted(set(synthetic_moments.index).intersection(real_moments.index))
    if common_features:
        comparison = pd.DataFrame(
            {
                "feature": common_features,
                "matched": True,
                "synthetic_skew": synthetic_moments.loc[common_features, "skew"].to_numpy(),
                "real_skew": real_moments.loc[common_features, "skew"].to_numpy(),
                "synthetic_kurtosis": synthetic_moments.loc[common_features, "kurtosis"].to_numpy(),
                "real_kurtosis": real_moments.loc[common_features, "kurtosis"].to_numpy(),
            }
        )
    else:
        max_rows = max(len(synthetic_moments), len(real_moments))
        comparison = pd.DataFrame({"feature": [f"rank_{idx}" for idx in range(max_rows)], "matched": False})
        synthetic_sorted = synthetic_moments.sort_values("skew").reset_index(drop=True)
        real_sorted = real_moments.sort_values("skew").reset_index(drop=True)
        comparison["synthetic_skew"] = synthetic_sorted["skew"].reindex(range(max_rows)).to_numpy()
        comparison["real_skew"] = real_sorted["skew"].reindex(range(max_rows)).to_numpy()
        comparison["synthetic_kurtosis"] = (
            synthetic_moments.sort_values("kurtosis").reset_index(drop=True)["kurtosis"].reindex(range(max_rows)).to_numpy()
        )
        comparison["real_kurtosis"] = (
            real_moments.sort_values("kurtosis").reset_index(drop=True)["kurtosis"].reindex(range(max_rows)).to_numpy()
        )

    comparison["abs_skew_gap"] = np.abs(comparison["synthetic_skew"] - comparison["real_skew"])
    comparison["abs_kurtosis_gap"] = np.abs(comparison["synthetic_kurtosis"] - comparison["real_kurtosis"])
    return comparison.sort_values(
        by=["matched", "abs_skew_gap", "abs_kurtosis_gap"],
        ascending=[False, False, False],
        kind="stable",
    )


def _build_feature_alignment_comparison(
    synthetic_table: pd.DataFrame,
    real_table: pd.DataFrame,
    value_column: str,
) -> pd.DataFrame:
    """Compare aligned per-feature summaries with fallback to rank alignment."""
    synthetic_table = synthetic_table.copy()
    real_table = real_table.copy()
    if value_column not in synthetic_table.columns or value_column not in real_table.columns:
        return pd.DataFrame(columns=["feature", "matched", "synthetic_value", "real_value", "abs_gap"])

    synthetic_table = synthetic_table.rename(columns={value_column: "synthetic_value"})
    real_table = real_table.rename(columns={value_column: "real_value"})

    if "feature" in synthetic_table.columns:
        synthetic_table = synthetic_table.set_index("feature")
    if "feature" in real_table.columns:
        real_table = real_table.set_index("feature")

    common_features = sorted(set(synthetic_table.index).intersection(real_table.index))
    if common_features:
        comparison = pd.DataFrame(
            {
                "feature": common_features,
                "matched": True,
                "synthetic_value": synthetic_table.loc[common_features, "synthetic_value"].to_numpy(),
                "real_value": real_table.loc[common_features, "real_value"].to_numpy(),
            }
        )
    else:
        max_rows = max(len(synthetic_table), len(real_table))
        comparison = pd.DataFrame({"feature": [f"rank_{idx}" for idx in range(max_rows)], "matched": False})
        comparison["synthetic_value"] = (
            synthetic_table["synthetic_value"].sort_values(ascending=False).reset_index(drop=True).reindex(range(max_rows)).to_numpy()
        )
        comparison["real_value"] = (
            real_table["real_value"].sort_values(ascending=False).reset_index(drop=True).reindex(range(max_rows)).to_numpy()
        )
    comparison["abs_gap"] = np.abs(comparison["synthetic_value"] - comparison["real_value"])
    return comparison.sort_values(by="abs_gap", ascending=False, kind="stable")


def _summarize_generated_dataset(
    bundle: TabularDatasetBundle,
    seed: int,
    random_state: int,
    model_availability: Mapping[str, bool] | None = None,
    include_models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute the per-run summary used by diversity and stress evaluations."""
    mutual_information = _compute_mutual_information(bundle, random_state=random_state)
    quality_table, quality_summary = _compute_feature_quality_table(
        bundle.X,
        bundle.info,
        mutual_information,
    )
    correlation = _compute_correlation_profile(bundle.X, bundle.info)
    model_behavior = evaluate_model_family_behavior(
        bundle,
        random_state=random_state,
        model_availability=model_availability,
        include_models=include_models,
    )
    class_separability = _summarize_class_separability(model_behavior["performance_table"])
    dataset_regime = dict(bundle.info.get("dataset_regime", {}))

    class_distribution = bundle.y.value_counts(normalize=True)
    majority_fraction = float(class_distribution.max()) if not class_distribution.empty else np.nan
    minority_fraction = float(class_distribution.min()) if not class_distribution.empty else np.nan

    return {
        "seed": seed,
        "rows": bundle.X.shape[0],
        "features": bundle.X.shape[1],
        "difficulty_level": bundle.info.get("difficulty_level", dataset_regime.get("difficulty")),
        "difficulty_score": float(bundle.info.get("difficulty", dataset_regime.get("difficulty_score", np.nan))),
        "graph_sparsity": dataset_regime.get("graph_sparsity"),
        "missingness_style": dataset_regime.get("missingness_style"),
        "class_balance": majority_fraction,
        "minority_class_fraction": minority_fraction,
        "overall_missing_fraction": float(bundle.X.isna().mean().mean()),
        "near_constant_fraction": quality_summary["near_constant_fraction"],
        "noisy_feature_fraction": quality_summary["noisy_feature_fraction"],
        "mean_abs_correlation": float(np.nanmean(correlation["pairwise_abs"])) if correlation["pairwise_abs"].size else 0.0,
        "dominant_model_family": model_behavior["dominant_model_family"],
        "best_model": class_separability["best_model"],
        "best_balanced_accuracy": class_separability["best_balanced_accuracy"],
        "simple_model_balanced_accuracy": class_separability["simple_model_balanced_accuracy"],
        "strong_model_balanced_accuracy": class_separability["strong_model_balanced_accuracy"],
    }


def _build_categorical_summary(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Build a tall categorical-count summary table."""
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        counts = frame[column].fillna("__MISSING__").value_counts(dropna=False)
        total = counts.sum()
        for category, count in counts.items():
            rows.append(
                {
                    "column": column,
                    "category": category,
                    "count": int(count),
                    "fraction": float(count / total) if total else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _flatten_agg_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten pandas aggregate column MultiIndexes."""
    flattened = frame.copy()
    flattened.columns = [
        column if not isinstance(column, tuple) else "_".join(str(part) for part in column if part)
        for column in flattened.columns
    ]
    return flattened


def _plot_model_performance(performance_table: pd.DataFrame) -> Figure:
    """Create a model-performance summary figure."""
    figure, axis = plt.subplots(figsize=(10, 4))
    valid_rows = performance_table[performance_table["status"] == "ok"].copy()
    if valid_rows.empty:
        axis.text(0.5, 0.5, "No successful model fits.", ha="center", va="center")
        axis.set_axis_off()
        return figure

    plot_rows = valid_rows.sort_values("balanced_accuracy", ascending=True, kind="stable")
    axis.barh(plot_rows["model"], plot_rows["balanced_accuracy"], color="#4477AA", alpha=0.9, label="Balanced accuracy")
    axis.scatter(plot_rows["macro_f1"], plot_rows["model"], color="#CC6677", label="Macro F1", zorder=3)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Score")
    axis.set_title("Model-Family Behavior")
    axis.legend(loc="lower right")
    figure.tight_layout()
    return figure


def _plot_family_summary(family_summary: pd.DataFrame) -> Figure:
    """Create a family-level aggregate performance figure."""
    figure, axis = plt.subplots(figsize=(8, 4))
    if family_summary.empty:
        axis.text(0.5, 0.5, "No family summary available.", ha="center", va="center")
        axis.set_axis_off()
        return figure

    plot_rows = family_summary.sort_values("balanced_accuracy_max", ascending=True, kind="stable")
    axis.barh(plot_rows["family"], plot_rows["balanced_accuracy_max"], color="#228833", alpha=0.85)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Best balanced accuracy")
    axis.set_title("Best Score by Model Family")
    figure.tight_layout()
    return figure


def _plot_numeric_histograms(
    bundle: TabularDatasetBundle,
    feature_moments: pd.DataFrame,
    max_columns: int,
) -> Figure:
    """Create a grid of numeric histograms."""
    selected_columns = feature_moments.sort_values("std", ascending=False, kind="stable").head(max_columns).index.tolist()
    if not selected_columns:
        return _message_figure("No numeric columns available for histogram checks.")

    n_columns = min(3, len(selected_columns))
    n_rows = int(np.ceil(len(selected_columns) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(5 * n_columns, 3.2 * n_rows))
    axes_array = np.atleast_1d(axes).reshape(-1)

    for axis, column in zip(axes_array, selected_columns):
        series = pd.to_numeric(bundle.X[column], errors="coerce")
        axis.hist(series.dropna(), bins=30, color="#4477AA", alpha=0.85)
        axis.set_title(column)
        axis.set_ylabel("Count")

    for axis in axes_array[len(selected_columns):]:
        axis.set_axis_off()

    figure.suptitle("Numeric Histogram Checks", y=1.02)
    figure.tight_layout()
    return figure


def _plot_categorical_cardinality(categorical_summary: pd.DataFrame) -> Figure:
    """Create a categorical-cardinality plot."""
    if categorical_summary.empty:
        return _message_figure("No categorical columns available for cardinality checks.")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_rows = categorical_summary.sort_values("cardinality", ascending=False, kind="stable")
    axes[0].bar(plot_rows["feature"], plot_rows["cardinality"], color="#DDCC77")
    axes[0].set_title("Categorical Cardinality by Feature")
    axes[0].tick_params(axis="x", rotation=60)
    axes[0].set_ylabel("Distinct non-missing levels")

    axes[1].hist(plot_rows["cardinality"], bins=min(10, max(3, plot_rows["cardinality"].nunique())), color="#AA4499")
    axes[1].set_title("Cardinality Distribution")
    axes[1].set_xlabel("Cardinality")
    axes[1].set_ylabel("Feature count")

    figure.tight_layout()
    return figure


def _plot_missingness(column_missingness: pd.DataFrame) -> Figure:
    """Create a missingness-per-column bar plot."""
    figure, axis = plt.subplots(figsize=(10, 4))
    if column_missingness.empty:
        axis.text(0.5, 0.5, "No columns available.", ha="center", va="center")
        axis.set_axis_off()
        return figure

    plot_rows = column_missingness.sort_values("missing_fraction", ascending=False, kind="stable")
    axis.bar(plot_rows["feature"], plot_rows["missing_fraction"], color="#66CCEE")
    axis.set_ylim(0.0, min(1.0, max(0.05, float(plot_rows["missing_fraction"].max() * 1.1))))
    axis.set_ylabel("Missing fraction")
    axis.set_title("Missingness per Column")
    axis.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    return figure


def _plot_real_comparison_overview(
    synthetic_profile: Mapping[str, Any],
    real_profile: Mapping[str, Any],
    real_name: str,
) -> Figure:
    """Plot synthetic-versus-real overview distributions."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].hist(
        synthetic_profile["feature_moments"]["skew"].dropna(),
        bins=20,
        alpha=0.6,
        label="synthetic",
        color="#4477AA",
    )
    axes[0, 0].hist(
        real_profile["feature_moments"]["skew"].dropna(),
        bins=20,
        alpha=0.6,
        label=real_name,
        color="#CC6677",
    )
    axes[0, 0].set_title("Skew Distribution")
    axes[0, 0].legend()

    axes[0, 1].hist(
        synthetic_profile["correlation"]["pairwise_abs"],
        bins=20,
        alpha=0.6,
        label="synthetic",
        color="#4477AA",
    )
    axes[0, 1].hist(
        real_profile["correlation"]["pairwise_abs"],
        bins=20,
        alpha=0.6,
        label=real_name,
        color="#CC6677",
    )
    axes[0, 1].set_title("Pairwise Absolute Correlations")
    axes[0, 1].legend()

    axes[1, 0].hist(
        synthetic_profile["missingness"]["columns"]["missing_fraction"],
        bins=20,
        alpha=0.6,
        label="synthetic",
        color="#4477AA",
    )
    axes[1, 0].hist(
        real_profile["missingness"]["columns"]["missing_fraction"],
        bins=20,
        alpha=0.6,
        label=real_name,
        color="#CC6677",
    )
    axes[1, 0].set_title("Column Missingness")
    axes[1, 0].legend()

    axes[1, 1].hist(
        synthetic_profile["mutual_information"]["mutual_information"],
        bins=20,
        alpha=0.6,
        label="synthetic",
        color="#4477AA",
    )
    axes[1, 1].hist(
        real_profile["mutual_information"]["mutual_information"],
        bins=20,
        alpha=0.6,
        label=real_name,
        color="#CC6677",
    )
    axes[1, 1].set_title("Mutual Information with Target")
    axes[1, 1].legend()

    figure.suptitle(f"Synthetic vs {real_name}", y=1.02)
    figure.tight_layout()
    return figure


def _plot_feature_alignment(
    feature_moments: pd.DataFrame,
    mutual_information: pd.DataFrame,
    real_name: str,
) -> Figure:
    """Plot aligned feature comparisons when available."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    if not feature_moments.empty:
        matched_rows = feature_moments[feature_moments["matched"]].copy()
        if matched_rows.empty:
            axes[0].plot(feature_moments["synthetic_skew"].to_numpy(), label="synthetic skew")
            axes[0].plot(feature_moments["real_skew"].to_numpy(), label=f"{real_name} skew")
            axes[0].set_title("Rank-Aligned Skew")
        else:
            axes[0].scatter(matched_rows["real_skew"], matched_rows["synthetic_skew"], alpha=0.8, color="#4477AA")
            axes[0].set_title("Matched-Feature Skew")
            axes[0].set_xlabel(f"{real_name} skew")
            axes[0].set_ylabel("synthetic skew")
    else:
        axes[0].text(0.5, 0.5, "No moment comparison available.", ha="center", va="center")
        axes[0].set_axis_off()

    if not mutual_information.empty:
        matched_rows = mutual_information[mutual_information["matched"]].copy()
        if matched_rows.empty:
            axes[1].plot(mutual_information["synthetic_value"].to_numpy(), label="synthetic")
            axes[1].plot(mutual_information["real_value"].to_numpy(), label=real_name)
            axes[1].set_title("Rank-Aligned Mutual Information")
        else:
            axes[1].scatter(matched_rows["real_value"], matched_rows["synthetic_value"], alpha=0.8, color="#CC6677")
            axes[1].set_title("Matched-Feature Mutual Information")
            axes[1].set_xlabel(f"{real_name} MI")
            axes[1].set_ylabel("synthetic MI")
    else:
        axes[1].text(0.5, 0.5, "No MI comparison available.", ha="center", va="center")
        axes[1].set_axis_off()

    for axis in axes:
        if axis.axison:
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()

    figure.tight_layout()
    return figure


def _plot_diversity_overview(seed_metrics: pd.DataFrame) -> Figure:
    """Plot diversity-across-seeds summary views."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].hist(seed_metrics["class_balance"].dropna(), bins=15, color="#4477AA")
    axes[0, 0].set_title("Majority-Class Fraction")

    axes[0, 1].scatter(
        seed_metrics["difficulty_score"],
        seed_metrics["best_balanced_accuracy"],
        c=seed_metrics["overall_missing_fraction"],
        cmap="viridis",
    )
    axes[0, 1].set_title("Difficulty vs Best Accuracy")
    axes[0, 1].set_xlabel("Difficulty score")
    axes[0, 1].set_ylabel("Best balanced accuracy")

    dominant_counts = seed_metrics["dominant_model_family"].fillna("__MISSING__").value_counts()
    axes[1, 0].bar(dominant_counts.index.astype(str), dominant_counts.to_numpy(), color="#228833")
    axes[1, 0].set_title("Dominant Model Family")
    axes[1, 0].tick_params(axis="x", rotation=45)

    axes[1, 1].scatter(
        seed_metrics["overall_missing_fraction"],
        seed_metrics["best_balanced_accuracy"],
        color="#CC6677",
        alpha=0.8,
    )
    axes[1, 1].set_title("Missingness vs Best Accuracy")
    axes[1, 1].set_xlabel("Overall missing fraction")
    axes[1, 1].set_ylabel("Best balanced accuracy")

    figure.tight_layout()
    return figure


def _plot_stress_overview(regime_seed_metrics: pd.DataFrame, regime_summary: pd.DataFrame) -> Figure:
    """Plot stress-regime evaluation results."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))

    performance_rows = regime_summary.sort_values("best_balanced_accuracy_mean", ascending=False, kind="stable")
    axes[0, 0].bar(performance_rows["regime"], performance_rows["best_balanced_accuracy_mean"], color="#4477AA")
    axes[0, 0].set_title("Mean Best Accuracy by Regime")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylim(0.0, 1.0)

    axes[0, 1].bar(performance_rows["regime"], performance_rows["overall_missing_fraction_mean"], color="#66CCEE")
    axes[0, 1].set_title("Mean Missingness by Regime")
    axes[0, 1].tick_params(axis="x", rotation=45)

    for regime, group in regime_seed_metrics.groupby("regime"):
        axes[1, 0].scatter(
            group["difficulty_score"],
            group["best_balanced_accuracy"],
            alpha=0.7,
            label=regime,
        )
    axes[1, 0].set_title("Difficulty vs Accuracy")
    axes[1, 0].set_xlabel("Difficulty score")
    axes[1, 0].set_ylabel("Best balanced accuracy")
    axes[1, 0].legend(fontsize=8)

    family_counts = (
        regime_seed_metrics.groupby(["regime", "dominant_model_family"]).size().unstack(fill_value=0)
    )
    if not family_counts.empty:
        bottom = np.zeros(len(family_counts), dtype=float)
        for family in family_counts.columns:
            values = family_counts[family].to_numpy(dtype=float)
            axes[1, 1].bar(family_counts.index.astype(str), values, bottom=bottom, label=str(family))
            bottom += values
        axes[1, 1].set_title("Dominant Model Families by Regime")
        axes[1, 1].tick_params(axis="x", rotation=45)
        axes[1, 1].legend(fontsize=8)
    else:
        axes[1, 1].text(0.5, 0.5, "No dominant family data.", ha="center", va="center")
        axes[1, 1].set_axis_off()

    figure.tight_layout()
    return figure


def _message_figure(message: str) -> Figure:
    """Create a placeholder figure with a centered message."""
    figure, axis = plt.subplots(figsize=(6, 3))
    axis.text(0.5, 0.5, message, ha="center", va="center")
    axis.set_axis_off()
    figure.tight_layout()
    return figure


__all__ = [
    "build_default_stress_regimes",
    "coerce_tabular_dataset",
    "evaluate_diversity_across_seeds",
    "evaluate_feature_realism",
    "evaluate_model_family_behavior",
    "evaluate_real_data_comparison",
    "evaluate_stress_regimes",
    "get_optional_model_availability",
]
