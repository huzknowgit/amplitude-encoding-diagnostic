"""Config-driven loaders for the extended OpenML binary-tabular datasets.

These datasets expand the diagnostic-validation suite from the original five to
fifteen, so the class-mean diagnostic can be correlated with the QNN/classical
accuracy gap at a dataset-level sample size large enough to test significance
honestly (and to validate the *frozen* decision thresholds prospectively on
datasets they were not tuned on).

Each dataset is fetched from OpenML by ``data_id`` as a dataframe. Categorical /
object feature columns are one-hot encoded; explicit identifier columns (e.g.
``molecule_name`` in Musk) are dropped. Everything downstream (binarization,
train-only scaling, padding to a power-of-two amplitude dimension, amplitude
normalization) is handled by :func:`make_dataset_bundle`, exactly as for the
original five datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from .common import DatasetBundle, make_dataset_bundle


@dataclass(frozen=True)
class OpenMLSpec:
    """Registry entry for an OpenML binary-tabular dataset."""

    key: str
    data_id: int
    display_name: str
    drop_columns: tuple[str, ...] = ()


# Verified 2026-07-22: all ten fetch cleanly as binary tasks with no missing
# values; encoded amplitude dimension / qubit count noted for reference.
OPENML_SPECS: dict[str, OpenMLSpec] = {
    "sonar": OpenMLSpec("sonar", 40, "Sonar (Mines vs Rocks)"),  # 60f -> 6q
    "diabetes": OpenMLSpec("diabetes", 37, "Pima Indians Diabetes"),  # 8f -> 3q
    "banknote": OpenMLSpec("banknote", 1462, "Banknote Authentication"),  # 4f -> 2q
    "qsar_biodeg": OpenMLSpec("qsar_biodeg", 1494, "QSAR Biodegradation"),  # 41f -> 6q
    "blood_transfusion": OpenMLSpec(
        "blood_transfusion", 1464, "Blood Transfusion Service Center"
    ),  # 4f -> 2q
    "climate_crashes": OpenMLSpec(
        "climate_crashes", 40994, "Climate Model Simulation Crashes"
    ),  # 18f -> 5q
    "spambase": OpenMLSpec("spambase", 44, "Spambase"),  # 57f -> 6q
    "credit_g": OpenMLSpec("credit_g", 31, "German Credit (Statlog)"),  # 61f (1-hot) -> 6q
    "musk": OpenMLSpec("musk", 1116, "Musk (Version 1)", drop_columns=("molecule_name",)),  # 166f -> 8q
    "parkinsons": OpenMLSpec("parkinsons", 1488, "Parkinsons"),  # 22f -> 5q
}


def _encode_features(frame: pd.DataFrame, drop_columns: tuple[str, ...]) -> np.ndarray:
    """Drop identifier columns, one-hot encode categoricals, return a float matrix."""

    frame = frame.drop(
        columns=[c for c in drop_columns if c in frame.columns], errors="ignore"
    )
    categorical = [
        c for c in frame.columns if str(frame[c].dtype) in ("object", "category")
    ]
    if categorical:
        frame = pd.get_dummies(frame, columns=categorical, dummy_na=False)
    matrix = frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Non-finite feature values after encoding; imputation would be required."
        )
    return matrix.astype(np.float32)


def load_openml_dataset(
    key: str,
    *,
    test_size: float = 0.25,
    split_seed: int = 2027,
    data_dir: str | Path | None = None,
    preprocessing_variant: str = "baseline",
    **_: object,
) -> DatasetBundle:
    """Load one registered OpenML binary-tabular dataset by registry ``key``."""

    spec = OPENML_SPECS[key]
    data_home = (
        Path(data_dir) / "openml" if data_dir is not None else Path("data") / "openml"
    )
    data = fetch_openml(
        data_id=spec.data_id, as_frame=True, parser="auto", data_home=str(data_home)
    )
    raw_X = _encode_features(data.data, spec.drop_columns)
    labels = np.asarray(data.target)
    return make_dataset_bundle(
        raw_X=raw_X,
        labels=labels,
        classes=None,
        dataset_name=spec.key,
        display_name=spec.display_name,
        source=f"sklearn.datasets.fetch_openml(data_id={spec.data_id})",
        test_size=test_size,
        split_seed=split_seed,
        standardize=True,
        image_shape=None,
        preprocessing=(),
        preprocessing_variant=preprocessing_variant,
    )
