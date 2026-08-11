"""Correctness tests for the group-indexed diagnostic (A2 Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.diagnostics import class_mean_trace_distance
from qnn_vs_classical.group_diagnostics import (
    amplitude_group_action,
    amplitude_states,
    angle_group_action,
    angle_states,
    encoded_trace_distance,
    invariance_collision,
    sign_flip_action,
    verify_amplitude_reduction,
)
from qnn_vs_classical.models_angle import AngleQNN


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = np.repeat([0, 1], 30)
    X[y == 1] += 0.8
    return X, y


def test_angle_states_match_the_model_state_preparation(toy):
    """The encoding here must be the same map ``AngleQNN`` applies."""

    X, _ = toy
    model = AngleQNN(n_features=X.shape[1], n_layers=1)
    with torch.no_grad():
        reference = model._encode(torch.as_tensor(X, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(angle_states(X), reference, atol=1e-6)


def test_states_are_unit_norm(toy):
    X, _ = toy
    for states in (amplitude_states(X), angle_states(X)):
        np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-12)


def test_reduces_to_the_companion_diagnostic(toy):
    """``T_amplitude`` is A1's ``T``; this is what licenses reusing its evidence."""

    X, y = toy
    assert verify_amplitude_reduction(X, y) == pytest.approx(0.0, abs=1e-15)
    assert encoded_trace_distance(X, y, "amplitude") == pytest.approx(
        class_mean_trace_distance(amplitude_states(X), y), abs=1e-15
    )


@pytest.mark.parametrize("encoding", ["amplitude", "angle"])
def test_invariant_under_its_own_group(encoding, toy):
    X, y = toy
    rng = np.random.default_rng(1)
    action = {"amplitude": amplitude_group_action, "angle": angle_group_action}[encoding]
    baseline = encoded_trace_distance(X, y, encoding)
    moved = encoded_trace_distance(action(X, rng), y, encoding)
    assert moved == pytest.approx(baseline, abs=1e-12)


def test_sign_flip_separates_the_two_groups(toy):
    """``x -> -x`` is in ``G_amplitude`` but not in ``G_angle`` -- the key asymmetry."""

    X, y = toy
    rng = np.random.default_rng(2)
    flipped = sign_flip_action(X, rng)
    assert encoded_trace_distance(flipped, y, "amplitude") == pytest.approx(
        encoded_trace_distance(X, y, "amplitude"), abs=1e-12
    )
    assert abs(
        encoded_trace_distance(flipped, y, "angle")
        - encoded_trace_distance(X, y, "angle")
    ) > 1e-3


def test_collision_is_the_negative_cosine_clipped(toy):
    X, y = toy
    antipodal = np.vstack([np.ones((5, 3)), -np.ones((5, 3))])
    labels = np.repeat([0, 1], 5)
    assert invariance_collision(antipodal, labels) == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= invariance_collision(*toy) <= 1.0
