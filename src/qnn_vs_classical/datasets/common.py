from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..remedies import PositiveOrthantScaler, append_bias_feature

PREPROCESSING_VARIANTS = ("baseline", "bias_pad", "positive_orthant")


@dataclass(frozen=True)
class DatasetBundle:
    """Fixed train/test split plus metadata for a binary dataset."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    raw_X_train: np.ndarray
    raw_X_test: np.ndarray
    train_labels: np.ndarray
    test_labels: np.ndarray
    classes: tuple[object, object]
    dataset_name: str = "digits"
    display_name: str = "Digits"
    source: str = "sklearn.datasets.load_digits"
    original_feature_count: int = 64
    encoded_feature_count: int = 64
    input_dimension: int = 64
    n_qubits: int = 6
    image_shape: tuple[int, int] | None = (8, 8)
    preprocessing: tuple[str, ...] = field(default_factory=tuple)


def amplitude_normalize(X: np.ndarray) -> np.ndarray:
    """Normalize each sample to unit length for amplitude encoding."""

    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Cannot amplitude-normalize zero-norm samples.")
    return (X / norms).astype(np.float32)


def power_of_two_dimension(feature_count: int) -> int:
    """Return the smallest power-of-two dimension that can hold feature_count."""

    if feature_count < 1:
        raise ValueError("feature_count must be positive")
    return 1 << (int(feature_count) - 1).bit_length()


def qubits_for_dimension(feature_count: int) -> int:
    """Return the number of amplitude qubits for a power-of-two feature count."""

    if feature_count < 1 or feature_count & (feature_count - 1):
        raise ValueError(f"feature_count must be a positive power of two, got {feature_count}")
    return int(feature_count.bit_length() - 1)


def pad_features_to_power_of_two(X: np.ndarray) -> np.ndarray:
    """Right-pad feature vectors with zeros so amplitude encoding is well-defined."""

    X = np.asarray(X, dtype=np.float32)
    encoded_dim = power_of_two_dimension(X.shape[1])
    if X.shape[1] == encoded_dim:
        return X.astype(np.float32, copy=False)

    padded = np.zeros((X.shape[0], encoded_dim), dtype=np.float32)
    padded[:, : X.shape[1]] = X
    return padded


def binary_targets(
    labels: Sequence[object] | np.ndarray,
    classes: Sequence[object] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[object, object]]:
    """Filter labels to a deterministic binary task and encode the second class as 1."""

    labels_array = np.asarray(labels)
    if classes is None:
        unique = sorted(np.unique(labels_array).tolist(), key=lambda value: str(value))
        if len(unique) != 2:
            raise ValueError(f"Expected exactly two classes, got {unique}")
        class_a, class_b = unique[0], unique[1]
    else:
        if len(classes) != 2:
            raise ValueError("This experiment currently expects exactly two classes.")
        class_a, class_b = classes[0], classes[1]

    mask = np.isin(labels_array, [class_a, class_b])
    filtered_labels = labels_array[mask]
    if len(np.unique(filtered_labels)) != 2:
        raise ValueError(f"Classes {class_a!r} and {class_b!r} were not both present.")

    y = (filtered_labels == class_b).astype(np.float32)
    return mask, y, (class_a, class_b)


def make_dataset_bundle(
    *,
    raw_X: np.ndarray,
    labels: Sequence[object] | np.ndarray,
    classes: Sequence[object] | None,
    dataset_name: str,
    display_name: str,
    source: str,
    test_size: float,
    split_seed: int,
    standardize: bool,
    image_shape: tuple[int, int] | None,
    preprocessing: Sequence[str],
    preprocessing_variant: str = "baseline",
) -> DatasetBundle:
    """Create the fixed split, optional scaler fit on train only, padding, and amplitudes.

    Design decision (documented limitation): when ``standardize`` is set, the
    StandardScaler is fit on the *full* training split, even though the
    experiment later simulates training on subsets of it. This keeps the input
    representation identical across fraction conditions (so accuracy changes
    are attributable to the models' data efficiency, not to noisier scaler
    statistics) and applies equally to both models, preserving fairness. In a
    deployment scenario with genuinely scarce data the scaler would be fit on
    the subset only; see the report's threats-to-validity section.

    ``preprocessing_variant`` selects a symmetry-breaking remedy (see
    ``remedies.py``): "positive_orthant" replaces standardization with a
    train-fit min-max map into [0.05, 1] so class means cannot become
    antipodal; "bias_pad" keeps the dataset's usual scaling and then appends
    a constant 1.0 feature, so no two encoded states can be antipodal.
    """

    if preprocessing_variant not in PREPROCESSING_VARIANTS:
        raise ValueError(
            f"Unknown preprocessing_variant {preprocessing_variant!r}; "
            f"expected one of {PREPROCESSING_VARIANTS}"
        )

    raw_X = np.asarray(raw_X, dtype=np.float32)
    mask, y, resolved_classes = binary_targets(labels, classes)
    filtered_X = raw_X[mask]
    filtered_labels = np.asarray(labels)[mask]

    split = train_test_split(
        filtered_X,
        y,
        filtered_labels,
        test_size=test_size,
        random_state=split_seed,
        stratify=y,
    )
    raw_X_train, raw_X_test, y_train, y_test, train_labels, test_labels = split

    preprocessed_train = raw_X_train.astype(np.float32, copy=False)
    preprocessed_test = raw_X_test.astype(np.float32, copy=False)

    steps = list(preprocessing)
    if preprocessing_variant == "positive_orthant":
        # Remedy: replaces standardization entirely (its point is to avoid the
        # centering that produces antipodal class means).
        orthant_scaler = PositiveOrthantScaler()
        preprocessed_train = orthant_scaler.fit_transform(preprocessed_train).astype(np.float32)
        preprocessed_test = orthant_scaler.transform(preprocessed_test).astype(np.float32)
        steps.append("positive_orthant_minmax_train_split_only")
    elif standardize:
        scaler = StandardScaler()
        preprocessed_train = scaler.fit_transform(preprocessed_train).astype(np.float32)
        preprocessed_test = scaler.transform(preprocessed_test).astype(np.float32)
        steps.append("standardize_train_split_only")

    if preprocessing_variant == "bias_pad":
        # Remedy: appended AFTER any standardization (a constant column would
        # otherwise be zeroed by the scaler), before padding/normalization.
        preprocessed_train = append_bias_feature(preprocessed_train).astype(np.float32)
        preprocessed_test = append_bias_feature(preprocessed_test).astype(np.float32)
        steps.append("append_bias_feature_1.0")

    encoded_train = pad_features_to_power_of_two(preprocessed_train)
    encoded_test = pad_features_to_power_of_two(preprocessed_test)
    encoded_dim = int(encoded_train.shape[1])
    n_qubits = qubits_for_dimension(encoded_dim)
    if encoded_dim != preprocessed_train.shape[1]:
        steps.append(f"zero_pad_to_{encoded_dim}")

    return DatasetBundle(
        X_train=amplitude_normalize(encoded_train),
        y_train=y_train.astype(np.float32),
        X_test=amplitude_normalize(encoded_test),
        y_test=y_test.astype(np.float32),
        raw_X_train=encoded_train.astype(np.float32),
        raw_X_test=encoded_test.astype(np.float32),
        train_labels=train_labels,
        test_labels=test_labels,
        classes=resolved_classes,
        dataset_name=dataset_name,
        display_name=display_name,
        source=source,
        original_feature_count=int(raw_X.shape[1]),
        encoded_feature_count=encoded_dim,
        input_dimension=encoded_dim,
        n_qubits=n_qubits,
        image_shape=image_shape,
        preprocessing=tuple(steps),
    )


def stratified_subset_indices(
    y: np.ndarray,
    fraction: float,
    seed: int,
    min_per_class: int = 1,
) -> np.ndarray:
    """Choose a deterministic stratified subset of a fixed training pool."""

    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    indices: list[int] = []

    for class_value in sorted(np.unique(y).tolist()):
        class_indices = np.flatnonzero(y == class_value)
        if fraction >= 1.0:
            take = len(class_indices)
        else:
            take = int(round(len(class_indices) * fraction))
            take = max(min_per_class, take)
            take = min(take, len(class_indices))
        indices.extend(rng.choice(class_indices, size=take, replace=False).tolist())

    subset = np.asarray(indices, dtype=np.int64)
    rng.shuffle(subset)
    return subset


def _json_class_value(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def dataset_diagnostics(bundle: DatasetBundle) -> dict[str, object]:
    """Return JSON-friendly checks for preprocessing, dimensions, and class balance."""

    train_norms = np.linalg.norm(bundle.X_train, axis=1)
    test_norms = np.linalg.norm(bundle.X_test, axis=1)
    class_a, class_b = bundle.classes
    diagnostics: dict[str, object] = {
        "dataset": bundle.source,
        "dataset_name": bundle.dataset_name,
        "display_name": bundle.display_name,
        "classes": [_json_class_value(class_a), _json_class_value(class_b)],
        "image_shape": list(bundle.image_shape) if bundle.image_shape else None,
        "feature_count": bundle.input_dimension,
        "original_feature_count": bundle.original_feature_count,
        "encoded_feature_count": bundle.encoded_feature_count,
        "qubits_for_amplitude_encoding": bundle.n_qubits,
        "train_size": int(bundle.X_train.shape[0]),
        "test_size": int(bundle.X_test.shape[0]),
        "train_class_counts": {
            str(class_a): int(np.sum(bundle.train_labels == class_a)),
            str(class_b): int(np.sum(bundle.train_labels == class_b)),
        },
        "test_class_counts": {
            str(class_a): int(np.sum(bundle.test_labels == class_a)),
            str(class_b): int(np.sum(bundle.test_labels == class_b)),
        },
        "preprocessing": list(bundle.preprocessing),
        "pre_amplitude_feature_range_train": [
            float(np.min(bundle.raw_X_train)),
            float(np.max(bundle.raw_X_train)),
        ],
        "amplitude_norm_range_train": [
            float(np.min(train_norms)),
            float(np.max(train_norms)),
        ],
        "amplitude_norm_range_test": [
            float(np.min(test_norms)),
            float(np.max(test_norms)),
        ],
    }
    return diagnostics
