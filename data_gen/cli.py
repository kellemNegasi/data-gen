"""Command-line entrypoint for previewing generated synthetic datasets.

This keeps executable behavior separate from the generation logic so the core
package can be imported cleanly from other modules or notebooks.
"""

from __future__ import annotations

from .dataset import generate_scm_binary_classification_dataset


def main() -> None:
    """Generate an example dataset and print a compact summary."""
    ds = generate_scm_binary_classification_dataset(
        n_samples=800,
        n_features=10,
        n_nodes=22,
        n_roots=4,
        missing_rate=0.03,
        uninformative_fraction=0.25,
        categorical_fraction=0.3,
        random_state=42,
    )

    print("Dataset info:")
    for key, value in ds.info.items():
        print(f"  {key}: {value}")

    print("\nX shape:", ds.X.shape)
    print("y distribution:")
    print(ds.y.value_counts(normalize=True).sort_index())

    print("\nHead of X:")
    print(ds.X.head())
