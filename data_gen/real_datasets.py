"""Helpers for downloading and preparing real benchmark datasets from OpenML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.datasets import fetch_openml


@dataclass(frozen=True)
class OpenMLDatasetSpec:
    """Configuration for a single OpenML dataset materialized to local storage."""

    name: str
    openml_id: int
    target_column: str
    filename: str


COMMON_OPENML_CLASSIFICATION_DATASETS: dict[str, OpenMLDatasetSpec] = {
    "adult": OpenMLDatasetSpec(
        name="adult",
        openml_id=1590,
        target_column="class",
        filename="adult.csv",
    ),
    "credit_g": OpenMLDatasetSpec(
        name="credit_g",
        openml_id=31,
        target_column="class",
        filename="credit_g.csv",
    ),
}


def prepare_common_openml_classification_datasets(
    output_dir: str | Path,
    dataset_names: Iterable[str] | None = None,
    overwrite: bool = False,
) -> dict[str, dict[str, Path | str]]:
    """Download selected OpenML datasets, save them as CSV, and return notebook-ready specs."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    cache_dir = output_path / "_sklearn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    selected_names = list(dataset_names or COMMON_OPENML_CLASSIFICATION_DATASETS.keys())
    dataset_sources: dict[str, dict[str, Path | str]] = {}

    for dataset_name in selected_names:
        if dataset_name not in COMMON_OPENML_CLASSIFICATION_DATASETS:
            available = ", ".join(sorted(COMMON_OPENML_CLASSIFICATION_DATASETS))
            raise ValueError(
                f"Unsupported OpenML dataset '{dataset_name}'. Available datasets: {available}."
            )

        spec = COMMON_OPENML_CLASSIFICATION_DATASETS[dataset_name]
        dataset_path = output_path / spec.filename
        if overwrite or not dataset_path.exists():
            frame = _fetch_openml_frame(spec=spec, cache_dir=cache_dir)
            frame.to_csv(dataset_path, index=False)

        dataset_sources[dataset_name] = {
            "path": dataset_path,
            "target_column": spec.target_column,
        }

    return dataset_sources


def _fetch_openml_frame(spec: OpenMLDatasetSpec, cache_dir: Path) -> pd.DataFrame:
    """Fetch an OpenML dataset as a single dataframe with the target column attached."""
    bunch = fetch_openml(
        data_id=spec.openml_id,
        as_frame=True,
        data_home=str(cache_dir),
    )

    frame = getattr(bunch, "frame", None)
    if frame is None:
        data = pd.DataFrame(bunch.data).copy()
        target = pd.Series(bunch.target, name=spec.target_column)
        frame = pd.concat([data.reset_index(drop=True), target.reset_index(drop=True)], axis=1)
    else:
        frame = pd.DataFrame(frame).copy()
        if spec.target_column not in frame.columns:
            frame[spec.target_column] = pd.Series(bunch.target, name=spec.target_column)

    if spec.target_column not in frame.columns:
        raise ValueError(
            f"OpenML dataset '{spec.name}' did not include expected target column '{spec.target_column}'."
        )

    frame.columns = [str(column) for column in frame.columns]
    frame = frame.loc[frame[spec.target_column].notna()].reset_index(drop=True)
    return frame
