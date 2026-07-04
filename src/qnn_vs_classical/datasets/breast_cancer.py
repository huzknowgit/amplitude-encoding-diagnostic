from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer

from .common import DatasetBundle, make_dataset_bundle


def load_dataset(
    test_size: float = 0.25,
    split_seed: int = 2027,
    preprocessing_variant: str = "baseline",
    **_: object,
) -> DatasetBundle:
    """Load Breast Cancer Wisconsin with train-only standardization."""

    data = load_breast_cancer()
    return make_dataset_bundle(
        raw_X=np.asarray(data.data, dtype=np.float32),
        labels=np.asarray(data.target, dtype=np.int64),
        classes=None,
        dataset_name="breast_cancer",
        display_name="Breast Cancer Wisconsin",
        source="sklearn.datasets.load_breast_cancer",
        test_size=test_size,
        split_seed=split_seed,
        standardize=True,
        image_shape=None,
        preprocessing=(),
        preprocessing_variant=preprocessing_variant,
    )
