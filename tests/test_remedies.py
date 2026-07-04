"""Tests for the amplitude-encoding symmetry-breaking preprocessing remedies."""

from __future__ import annotations

import numpy as np
import pytest

from qnn_vs_classical.remedies import PositiveOrthantScaler, append_bias_feature


def _unit_rows(X: np.ndarray) -> np.ndarray:
    """Replicate amplitude_normalize row semantics locally (x / ‖x‖)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / norms


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------- #
# append_bias_feature
# --------------------------------------------------------------------------- #
def test_append_bias_feature_shape_and_column() -> None:
    X = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = append_bias_feature(X)
    assert out.shape == (2, 4)
    assert np.array_equal(out[:, :3], X)
    assert np.all(out[:, 3] == 1.0)


def test_append_bias_feature_does_not_mutate_input() -> None:
    X = np.arange(6, dtype=np.float32).reshape(2, 3)
    original = X.copy()
    _ = append_bias_feature(X)
    assert np.array_equal(X, original)


def test_append_bias_feature_custom_value() -> None:
    X = np.zeros((3, 2), dtype=np.float32)
    out = append_bias_feature(X, value=2.5)
    assert out.shape == (3, 3)
    assert np.all(out[:, 2] == 2.5)


def test_append_bias_feature_rejects_zero_value() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        append_bias_feature(np.ones((2, 2), dtype=np.float32), value=0.0)


def test_append_bias_feature_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="2D"):
        append_bias_feature(np.ones(4, dtype=np.float32))


def test_append_bias_breaks_antipodal_symmetry() -> None:
    """Certificate: after the bias remedy, no antipodal pair survives.

    Build antipodal pairs (X and -X), apply append_bias_feature, then unit
    normalize rows. Assert (a) no pair has cosine near -1, and (b) the class
    means of the {x} and {-x} clusters are no longer antipodal.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5)).astype(np.float32)
    neg = -X

    x_hat = _unit_rows(append_bias_feature(X))
    y_hat = _unit_rows(append_bias_feature(neg))

    # (a) Every mirrored pair is strictly off the antipodal ray.
    pair_cosines = np.sum(x_hat * y_hat, axis=1)
    assert float(pair_cosines.min()) > -1.0 + 1e-3

    # (b) Cluster means are no longer antipodal.
    mean_x = x_hat.mean(axis=0)
    mean_y = y_hat.mean(axis=0)
    assert _cosine(mean_x, mean_y) > -0.99


# --------------------------------------------------------------------------- #
# PositiveOrthantScaler
# --------------------------------------------------------------------------- #
def test_scaler_respects_range_on_train() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 6)).astype(np.float32)
    scaler = PositiveOrthantScaler(feature_range=(0.05, 1.0))
    scaled = scaler.fit_transform(X)
    assert float(scaled.min()) >= 0.05 - 1e-6
    assert float(scaled.max()) <= 1.0 + 1e-6


def test_scaler_uses_train_stats_for_transform() -> None:
    """transform must use the TRAIN min/max, not recompute per array."""
    X_train = np.array([[0.0], [10.0]], dtype=np.float32)
    scaler = PositiveOrthantScaler(feature_range=(0.05, 1.0))
    scaler.fit(X_train)

    # A test value at the train midpoint maps to the range midpoint.
    mid = scaler.transform(np.array([[5.0]], dtype=np.float32))
    assert mid[0, 0] == pytest.approx(0.525, abs=1e-5)

    # A test value beyond the train max is NOT clipped (exceeds high bound).
    beyond = scaler.transform(np.array([[20.0]], dtype=np.float32))
    assert beyond[0, 0] > 1.0


def test_scaler_constant_feature_maps_to_midpoint() -> None:
    X = np.array([[3.0, 1.0], [3.0, 2.0], [3.0, 3.0]], dtype=np.float32)
    scaler = PositiveOrthantScaler(feature_range=(0.05, 1.0))
    scaled = scaler.fit_transform(X)
    assert not np.any(np.isnan(scaled))
    # Constant column 0 -> midpoint of [0.05, 1.0] == 0.525.
    assert np.allclose(scaled[:, 0], 0.525, atol=1e-5)


def test_scaler_is_deterministic() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    a = PositiveOrthantScaler().fit_transform(X)
    b = PositiveOrthantScaler().fit_transform(X)
    assert np.array_equal(a, b)


def test_scaler_preserves_monotone_ordering() -> None:
    """Scaling is monotone per feature: input order is preserved."""
    X = np.array([[1.0], [4.0], [2.0], [3.0]], dtype=np.float32)
    scaled = PositiveOrthantScaler().fit_transform(X)
    input_order = np.argsort(X[:, 0])
    output_order = np.argsort(scaled[:, 0])
    assert np.array_equal(input_order, output_order)


def test_scaler_requires_fit_before_transform() -> None:
    with pytest.raises(ValueError, match="fit"):
        PositiveOrthantScaler().transform(np.ones((2, 2), dtype=np.float32))


def test_scaler_rejects_bad_feature_range() -> None:
    with pytest.raises(ValueError, match="positive"):
        PositiveOrthantScaler(feature_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="increasing"):
        PositiveOrthantScaler(feature_range=(0.5, 0.5))


def test_positivity_certificate_class_means_cosine_positive() -> None:
    """Certificate: on a z-scored antipodal toy set, the positive-orthant

    scaler makes the cosine between the means of any binary split strictly
    positive (no antipodal class means possible).
    """
    rng = np.random.default_rng(3)
    base = rng.normal(size=(30, 5)).astype(np.float32)
    # z-scored antipodal clusters: class 0 around +m, class 1 around -m.
    m = rng.normal(size=(1, 5)).astype(np.float32) * 3.0
    class0 = base + m
    class1 = -base - m  # mirror cluster; means are antipodal before the remedy.
    X = np.vstack([class0, class1])
    y = np.array([0] * 30 + [1] * 30)

    # Before remedy: class means are (near) antipodal.
    raw_mean0 = _unit_rows(X)[y == 0].mean(axis=0)
    raw_mean1 = _unit_rows(X)[y == 1].mean(axis=0)
    assert _cosine(raw_mean0, raw_mean1) < 0.0

    # After remedy: all coords positive => any-split mean cosine strictly > 0.
    scaled = _unit_rows(PositiveOrthantScaler().fit_transform(X))
    assert float(scaled.min()) > 0.0
    mean0 = scaled[y == 0].mean(axis=0)
    mean1 = scaled[y == 1].mean(axis=0)
    assert _cosine(mean0, mean1) > 0.0
