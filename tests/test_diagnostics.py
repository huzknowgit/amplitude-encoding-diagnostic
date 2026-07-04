"""Tests for pre-training encoding diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from qnn_vs_classical.datasets.common import DatasetBundle
from qnn_vs_classical.diagnostics import (
    class_mean_cosine,
    class_mean_density,
    class_mean_trace_distance,
    encoding_diagnostics,
    helstrom_ceiling,
    trace_distance,
)


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_orthogonal_clusters_give_trace_distance_one() -> None:
    # Two noiseless clusters on orthogonal axes -> pure orthogonal states.
    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    assert class_mean_trace_distance(X, y) == pytest.approx(1.0, abs=1e-9)
    assert class_mean_cosine(X, y) == pytest.approx(0.0, abs=1e-9)


def test_antipodal_clusters_give_trace_distance_zero() -> None:
    # x and -x encode to the same density matrix: rho(x) == rho(-x).
    base = _unit(np.array([[0.6, 0.8], [0.8, 0.6]]))
    X = np.vstack([base, -base])
    y = np.array([0, 0, 1, 1])
    assert class_mean_trace_distance(X, y) == pytest.approx(0.0, abs=1e-9)
    assert class_mean_cosine(X, y) == pytest.approx(-1.0, abs=1e-9)


def test_trace_distance_is_symmetric_and_zero_on_identical_states() -> None:
    rng = np.random.default_rng(0)
    v0 = rng.normal(size=(5,))
    v1 = rng.normal(size=(5,))
    rho0 = np.outer(v0, v0)
    rho1 = np.outer(v1, v1)
    assert trace_distance(rho0, rho1) == pytest.approx(trace_distance(rho1, rho0), abs=1e-12)
    assert trace_distance(rho0, rho0) == pytest.approx(0.0, abs=1e-12)


def test_trace_distance_in_unit_interval_for_density_matrices() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = _unit(rng.normal(size=(1, 8)))[0]
        b = _unit(rng.normal(size=(1, 8)))[0]
        distance = trace_distance(np.outer(a, a), np.outer(b, b))
        assert -1e-12 <= distance <= 1.0 + 1e-9


def test_class_mean_density_is_symmetric_and_matches_manual() -> None:
    X = _unit(np.array([[1.0, 2.0], [2.0, -1.0], [0.0, 1.0]]))
    y = np.array([0, 0, 1])
    rho0 = class_mean_density(X, y, 0)
    assert np.allclose(rho0, rho0.T)
    manual = (np.outer(X[0], X[0]) + np.outer(X[1], X[1])) / 2.0
    assert np.allclose(rho0, manual)


def test_class_mean_density_rejects_absent_label() -> None:
    X = _unit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="No samples"):
        class_mean_density(X, y, 2)


def test_helstrom_ceiling_endpoints() -> None:
    assert helstrom_ceiling(0.0) == pytest.approx(0.5)
    assert helstrom_ceiling(1.0) == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.1, 0.37, 0.9, 1.3])
def test_known_value_two_pure_states_at_angle_alpha(alpha: float) -> None:
    # One pure sample per class at angle alpha. Class means are the pure states
    # themselves; the trace distance of two pure states |a>, |b> equals
    # sqrt(1 - |<a|b>|^2) = |sin(alpha)| (here <a|b> = cos(alpha)).
    a = np.array([1.0, 0.0])
    b = np.array([np.cos(alpha), np.sin(alpha)])
    X = np.vstack([a, b])
    y = np.array([0, 1])
    assert class_mean_trace_distance(X, y) == pytest.approx(abs(np.sin(alpha)), abs=1e-9)
    assert class_mean_cosine(X, y) == pytest.approx(np.cos(alpha), abs=1e-9)


def test_class_mean_cosine_rejects_zero_norm_mean() -> None:
    # A class whose samples cancel to a zero-norm mean makes cosine undefined.
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 0, 1])
    with pytest.raises(ValueError, match="zero norm"):
        class_mean_cosine(X, y)


def _tiny_bundle(X: np.ndarray, y: np.ndarray) -> DatasetBundle:
    X = _unit(X).astype(np.float32)
    y = y.astype(np.float32)
    return DatasetBundle(
        X_train=X,
        y_train=y,
        X_test=X,
        y_test=y,
        raw_X_train=X,
        raw_X_test=X,
        train_labels=y,
        test_labels=y,
        classes=(0, 1),
        dataset_name="synthetic",
        display_name="Synthetic",
        source="test",
        original_feature_count=X.shape[1],
        encoded_feature_count=X.shape[1],
        input_dimension=X.shape[1],
        n_qubits=2,
        image_shape=None,
    )


def test_encoding_diagnostics_returns_all_keys_in_range() -> None:
    rng = np.random.default_rng(7)
    # A separable-ish synthetic task with enough samples for 5-fold CV.
    class0 = rng.normal(loc=[2.0, 0.0, 0.0, 0.0], scale=0.3, size=(30, 4))
    class1 = rng.normal(loc=[0.0, 2.0, 0.0, 0.0], scale=0.3, size=(30, 4))
    X = np.vstack([class0, class1])
    y = np.array([0] * 30 + [1] * 30)
    bundle = _tiny_bundle(X, y)

    diagnostics = encoding_diagnostics(bundle)

    expected_keys = {
        "cos_class_means",
        "trace_distance",
        "helstrom_ceiling",
        "linear_logreg_cv_accuracy",
        "even_quadratic_logreg_cv_accuracy",
    }
    assert set(diagnostics) == expected_keys
    assert all(isinstance(value, float) for value in diagnostics.values())
    assert -1.0 - 1e-9 <= diagnostics["cos_class_means"] <= 1.0 + 1e-9
    assert 0.0 - 1e-9 <= diagnostics["trace_distance"] <= 1.0 + 1e-9
    assert diagnostics["helstrom_ceiling"] == pytest.approx(
        0.5 * (1.0 + diagnostics["trace_distance"])
    )
    assert 0.0 <= diagnostics["linear_logreg_cv_accuracy"] <= 1.0
    assert 0.0 <= diagnostics["even_quadratic_logreg_cv_accuracy"] <= 1.0
