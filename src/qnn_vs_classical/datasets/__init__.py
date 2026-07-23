from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from . import breast_cancer, digits, fashion_mnist, heart, ionosphere
from .common import DatasetBundle
from .openml_tabular import OPENML_SPECS, load_openml_dataset

DEFAULT_DATASETS = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")

# The ten extended OpenML binary-tabular datasets (see openml_tabular.py) that
# grow the diagnostic-validation suite from n=5 to n=15 datasets.
EXTENDED_DATASETS = tuple(OPENML_SPECS.keys())

# The full validation suite: original five + extended ten.
ALL_DATASETS = DEFAULT_DATASETS + EXTENDED_DATASETS

_LOADERS: dict[str, Callable[..., DatasetBundle]] = {
    "heart": heart.load_dataset,
    "heart_disease": heart.load_dataset,
    "digits": digits.load_dataset,
    "fashion_mnist": fashion_mnist.load_dataset,
    "fashion-mnist": fashion_mnist.load_dataset,
    "breast_cancer": breast_cancer.load_dataset,
    "breast-cancer": breast_cancer.load_dataset,
    "ionosphere": ionosphere.load_dataset,
    # Extended OpenML datasets, each bound to its registry key.
    **{key: partial(load_openml_dataset, key) for key in OPENML_SPECS},
}


def canonical_dataset_name(name: str) -> str:
    """Normalize user-facing dataset aliases to output directory names."""

    normalized = name.strip().lower().replace("-", "_")
    if normalized == "heart_disease":
        return "heart"
    if normalized not in {key.replace("-", "_") for key in _LOADERS}:
        raise ValueError(
            f"Unknown dataset {name!r}. Available datasets: {', '.join(ALL_DATASETS)}"
        )
    return normalized


def load_dataset(
    name: str,
    *,
    classes: Sequence[int] | None = None,
    test_size: float = 0.25,
    split_seed: int = 2027,
    data_dir: str | Path | None = None,
    preprocessing_variant: str = "baseline",
) -> DatasetBundle:
    """Load a named binary dataset through the shared experiment interface."""

    canonical = canonical_dataset_name(name)
    loader = _LOADERS[canonical]
    if canonical in {"digits", "fashion_mnist"}:
        return loader(
            classes=classes,
            test_size=test_size,
            split_seed=split_seed,
            data_dir=data_dir,
            preprocessing_variant=preprocessing_variant,
        )
    return loader(
        test_size=test_size,
        split_seed=split_seed,
        data_dir=data_dir,
        preprocessing_variant=preprocessing_variant,
    )
