"""Tests for dataset preprocessing, encoding, and subset selection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.data import (
    amplitude_normalize,
    load_dataset,
    pad_features_to_power_of_two,
    power_of_two_dimension,
    qubits_for_dimension,
    stratified_subset_indices,
)
from qnn_vs_classical.datasets.common import binary_targets


def test_amplitude_normalize_produces_unit_vectors() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 16)).astype(np.float32)
    normalized = amplitude_normalize(x)
    norms = np.linalg.norm(normalized, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_amplitude_normalize_rejects_zero_vectors() -> None:
    with pytest.raises(ValueError, match="zero-norm"):
        amplitude_normalize([[0.0] * 64])


@pytest.mark.parametrize(
    ("features", "expected"), [(1, 1), (2, 2), (3, 4), (13, 16), (30, 32), (34, 64), (64, 64)]
)
def test_power_of_two_dimension(features: int, expected: int) -> None:
    assert power_of_two_dimension(features) == expected


def test_qubits_for_dimension_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError):
        qubits_for_dimension(48)
    assert qubits_for_dimension(64) == 6


def test_padding_appends_zeros_only() -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    padded = pad_features_to_power_of_two(x)
    assert padded.shape == (2, 4)
    assert np.array_equal(padded[:, :3], x)
    assert np.all(padded[:, 3] == 0.0)


def test_binary_targets_requires_both_classes() -> None:
    with pytest.raises(ValueError, match="not both present"):
        binary_targets(np.array([1, 1, 1]), classes=(1, 2))


def test_stratified_subset_is_deterministic_and_stratified() -> None:
    y = np.array([0.0] * 80 + [1.0] * 20)
    first = stratified_subset_indices(y, fraction=0.25, seed=42)
    second = stratified_subset_indices(y, fraction=0.25, seed=42)
    assert np.array_equal(first, second)
    assert len(first) == 25
    assert np.sum(y[first] == 0.0) == 20
    assert np.sum(y[first] == 1.0) == 5
    assert len(np.unique(first)) == len(first)


def test_stratified_subset_keeps_min_per_class() -> None:
    y = np.array([0.0] * 95 + [1.0] * 5)
    subset = stratified_subset_indices(y, fraction=0.05, seed=0)
    assert np.sum(y[subset] == 1.0) >= 1


def test_stratified_subset_rejects_bad_fraction() -> None:
    y = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="fraction"):
        stratified_subset_indices(y, fraction=0.0, seed=0)


def test_digits_loader_matches_expected_shape() -> None:
    bundle = load_dataset("digits")
    assert bundle.input_dimension == 64
    assert bundle.n_qubits == 6
    assert set(np.unique(bundle.y_train)) == {0.0, 1.0}
    # Fixed split must be reproducible.
    again = load_dataset("digits")
    assert np.array_equal(bundle.X_train, again.X_train)
    assert np.array_equal(bundle.y_test, again.y_test)


def test_breast_cancer_loader_uses_power_of_two_amplitudes() -> None:
    bundle = load_dataset("breast_cancer")
    assert bundle.original_feature_count == 30
    assert bundle.input_dimension == 32
    assert bundle.n_qubits == 5
    assert set(bundle.y_train.tolist()) == {0.0, 1.0}
    assert torch.allclose(
        torch.linalg.vector_norm(torch.as_tensor(bundle.X_train), dim=1),
        torch.ones(bundle.X_train.shape[0]),
        atol=1e-6,
    )


def test_unknown_dataset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("mnist_full")
