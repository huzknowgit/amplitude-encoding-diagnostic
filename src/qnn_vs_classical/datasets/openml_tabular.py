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
from .offline_raw import load_raw, save_raw


@dataclass(frozen=True)
class OpenMLSpec:
    """Registry entry for an OpenML binary-tabular dataset."""

    key: str
    data_id: int
    display_name: str
    drop_columns: tuple[str, ...] = ()
    max_per_class: int | None = None
    """Cap on samples per class, applied before splitting.

    Several of the Phase 4 additions run to tens of thousands of rows, where the
    QNN arm's runtime becomes the binding constraint rather than anything
    scientific. Capping follows the precedent already set for Fashion-MNIST
    (1,600 per class, documented in the diagnostics) and is applied *before* the
    train/test split with a fixed seed, so the cap cannot interact with the
    split. It is recorded per dataset rather than applied globally.
    """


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
    "musk": OpenMLSpec(
        "musk", 1116, "Musk (Version 1)", drop_columns=("molecule_name",)
    ),  # 166f -> 8q
    "parkinsons": OpenMLSpec("parkinsons", 1488, "Parkinsons"),  # 22f -> 5q
}

# Phase 4 expansion. Every entry below was validated mechanically by
# ``scripts/probe_openml_candidates.py`` (2026-08-11): fetched by data_id and
# checked for a binary target, no missing values after one-hot encoding, at
# least 8 features (required by the SVD-8 arm), at most 512, at least 200
# samples, and a minority class of at least 5%. Six further candidates were
# probed and rejected -- breast_w, credit_approval and jm1 for missing values;
# phoneme, mozilla4 and wilt for having fewer than 8 features -- and are
# recorded in ``outputs/a2_phase4/openml_candidate_probe.json`` rather than
# silently dropped. Sizes below are as fetched, before any cap.
_LARGE_CAP = 1500

OPENML_SPECS.update(
    {
        "bank_marketing": OpenMLSpec(
            "bank_marketing", 1461, "Bank Marketing", max_per_class=_LARGE_CAP
        ),  # 45211x51
        "kr_vs_kp": OpenMLSpec("kr_vs_kp", 3, "Chess (King-Rook vs King-Pawn)"),  # 3196x73
        "ilpd": OpenMLSpec("ilpd", 1480, "Indian Liver Patient"),  # 583x11
        "wdbc": OpenMLSpec("wdbc", 1510, "Breast Cancer Wisconsin (Diagnostic)"),  # 569x30
        "phishing_websites": OpenMLSpec(
            "phishing_websites", 4534, "Phishing Websites", max_per_class=_LARGE_CAP
        ),  # 11055x68
        "eeg_eye_state": OpenMLSpec(
            "eeg_eye_state", 1471, "EEG Eye State", max_per_class=_LARGE_CAP
        ),  # 14980x14
        "churn": OpenMLSpec("churn", 40701, "Churn", max_per_class=_LARGE_CAP),  # 5000x33
        "steel_plates_fault": OpenMLSpec(
            "steel_plates_fault", 1504, "Steel Plates Fault"
        ),  # 1941x33
        "ozone_level": OpenMLSpec("ozone_level", 1487, "Ozone Level 8hr"),  # 2534x72
        "hill_valley": OpenMLSpec("hill_valley", 1479, "Hill-Valley"),  # 1212x100
        "kc1": OpenMLSpec("kc1", 1067, "KC1 Software Defect"),  # 2109x21
        "kc2": OpenMLSpec("kc2", 1063, "KC2 Software Defect"),  # 522x21
        "pc1": OpenMLSpec("pc1", 1068, "PC1 Software Defect"),  # 1109x21
        "pc3": OpenMLSpec("pc3", 1050, "PC3 Software Defect"),  # 1563x37
        "pc4": OpenMLSpec("pc4", 1049, "PC4 Software Defect"),  # 1458x37
        "madelon": OpenMLSpec("madelon", 1485, "Madelon"),  # 2600x500
        "scene": OpenMLSpec("scene", 312, "Scene"),  # 2407x304
        "electricity": OpenMLSpec(
            "electricity", 151, "Electricity", max_per_class=_LARGE_CAP
        ),  # 45312x14
    }
)


def _subsample_per_class(
    raw_X: np.ndarray, labels: np.ndarray, max_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cap each class at ``max_per_class`` rows, deterministically."""

    rng = np.random.default_rng(seed)
    keep = []
    for value in pd.unique(labels):
        idx = np.flatnonzero(labels == value)
        if len(idx) > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        keep.append(idx)
    selected = np.sort(np.concatenate(keep))
    return raw_X[selected], labels[selected]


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
    # The offline cache stores the post-encode but PRE-subsample arrays, so it
    # is independent of split_seed; subsampling is re-applied below either way.
    cached = load_raw(spec.key, data_dir)
    if cached is not None:
        raw_X, labels = cached
    else:
        data_home = (
            Path(data_dir) / "openml" if data_dir is not None else Path("data") / "openml"
        )
        data = fetch_openml(
            data_id=spec.data_id, as_frame=True, parser="auto", data_home=str(data_home)
        )
        raw_X = _encode_features(data.data, spec.drop_columns)
        labels = np.asarray(data.target)
        save_raw(spec.key, raw_X, labels, data_dir)
        reloaded = load_raw(spec.key, data_dir)  # parity with the hit path
        if reloaded is None:
            raise RuntimeError(f"offline cache for {spec.key!r} did not round-trip")
        raw_X, labels = reloaded

    if spec.max_per_class is not None:
        raw_X, labels = _subsample_per_class(
            raw_X, labels, spec.max_per_class, seed=split_seed
        )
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
