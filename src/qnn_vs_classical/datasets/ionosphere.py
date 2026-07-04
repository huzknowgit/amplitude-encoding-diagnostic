from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

from .common import DatasetBundle, make_dataset_bundle


def load_dataset(
    test_size: float = 0.25,
    split_seed: int = 2027,
    data_dir: str | Path | None = None,
    preprocessing_variant: str = "baseline",
    **_: object,
) -> DatasetBundle:
    """Load the binary UCI Ionosphere task from OpenML with train-only scaling."""

    data_home = Path(data_dir) / "openml" if data_dir is not None else Path("data") / "openml"
    data = fetch_openml(data_id=59, as_frame=False, parser="auto", data_home=str(data_home))
    return make_dataset_bundle(
        raw_X=np.asarray(data.data, dtype=np.float32),
        labels=np.asarray(data.target),
        classes=None,
        dataset_name="ionosphere",
        display_name="Ionosphere",
        source="sklearn.datasets.fetch_openml(data_id=59)",
        test_size=test_size,
        split_seed=split_seed,
        standardize=True,
        image_shape=None,
        preprocessing=(),
        preprocessing_variant=preprocessing_variant,
    )
