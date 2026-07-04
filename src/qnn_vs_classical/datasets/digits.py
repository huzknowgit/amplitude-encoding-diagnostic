from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from .common import DatasetBundle, amplitude_normalize, make_dataset_bundle


def load_dataset(
    classes: Sequence[int] | None = None,
    test_size: float = 0.25,
    split_seed: int = 2027,
    preprocessing_variant: str = "baseline",
    **_: object,
) -> DatasetBundle:
    """Load the existing 3-vs-8 sklearn digits amplitude-encoding task."""

    resolved_classes = (3, 8) if classes is None else (int(classes[0]), int(classes[1]))
    if len(resolved_classes) != 2:
        raise ValueError("This experiment currently expects exactly two classes.")

    class_a, class_b = resolved_classes
    digits = load_digits()
    mask = np.isin(digits.target, [class_a, class_b])
    raw_X = digits.images[mask].reshape(-1, 64).astype(np.float32) / 16.0
    labels = digits.target[mask].astype(np.int64)
    y = (labels == class_b).astype(np.float32)

    if preprocessing_variant != "baseline":
        # Remedy arms go through the shared factory (same split parameters and
        # stratification, so the train/test partition is identical); the
        # baseline keeps the original hand-built path byte-for-byte.
        return make_dataset_bundle(
            raw_X=raw_X,
            labels=labels,
            classes=resolved_classes,
            dataset_name="digits",
            display_name="Digits 3 vs 8",
            source="sklearn.datasets.load_digits",
            test_size=test_size,
            split_seed=split_seed,
            standardize=False,
            image_shape=(8, 8),
            preprocessing=("scale_pixels_by_16",),
            preprocessing_variant=preprocessing_variant,
        )

    split = train_test_split(
        raw_X,
        y,
        labels,
        test_size=test_size,
        random_state=split_seed,
        stratify=y,
    )
    raw_X_train, raw_X_test, y_train, y_test, train_labels, test_labels = split

    return DatasetBundle(
        X_train=amplitude_normalize(raw_X_train),
        y_train=y_train.astype(np.float32),
        X_test=amplitude_normalize(raw_X_test),
        y_test=y_test.astype(np.float32),
        raw_X_train=raw_X_train.astype(np.float32),
        raw_X_test=raw_X_test.astype(np.float32),
        train_labels=train_labels,
        test_labels=test_labels,
        classes=(class_a, class_b),
        dataset_name="digits",
        display_name="Digits 3 vs 8",
        source="sklearn.datasets.load_digits",
        original_feature_count=64,
        encoded_feature_count=64,
        input_dimension=64,
        n_qubits=6,
        image_shape=(8, 8),
        preprocessing=("scale_pixels_by_16", "amplitude_normalize"),
    )
