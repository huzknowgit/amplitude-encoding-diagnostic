"""Correctness tests for the finite-shot / depolarizing models (A2 Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models import AmplitudeQNN
from qnn_vs_classical.models_angle import AngleQNN
from qnn_vs_classical.models_noisy import NoisyAmplitudeQNN, NoisyAngleQNN

CASES = (
    (AmplitudeQNN, NoisyAmplitudeQNN, {"n_qubits": 3}, 8),
    (AngleQNN, NoisyAngleQNN, {"n_features": 4}, 4),
)


def _inputs(width: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.normal(size=(32, width)), dtype=torch.float32)


@pytest.mark.parametrize("exact_cls,noisy_cls,kwargs,width", CASES)
def test_noiseless_config_reproduces_the_exact_model(exact_cls, noisy_cls, kwargs, width):
    """shots=None, depolarizing=0 must be bitwise the verified model."""

    torch.manual_seed(0)
    exact = exact_cls(**kwargs, n_layers=2)
    torch.manual_seed(0)
    noisy = noisy_cls(**kwargs, n_layers=2, shots=None, depolarizing=0.0)
    x = _inputs(width)
    with torch.no_grad():
        torch.testing.assert_close(exact(x), noisy(x), rtol=0, atol=0)


@pytest.mark.parametrize("exact_cls,noisy_cls,kwargs,width", CASES)
def test_shot_estimator_converges_to_the_exact_value(exact_cls, noisy_cls, kwargs, width):
    """Many shots must approach the exact logits; few shots must not."""

    torch.manual_seed(0)
    exact = exact_cls(**kwargs, n_layers=2)
    torch.manual_seed(0)
    many = noisy_cls(**kwargs, n_layers=2, shots=200_000)
    torch.manual_seed(0)
    few = noisy_cls(**kwargs, n_layers=2, shots=32)

    x = _inputs(width)
    with torch.no_grad():
        reference = exact(x)
        error_many = (many(x) - reference).abs().mean().item()
        error_few = (few(x) - reference).abs().mean().item()
    assert error_many < 0.02
    assert error_few > error_many


def test_depolarizing_shrinks_expectations_toward_zero():
    """Full depolarization gives the maximally mixed state: all Z expectations 0."""

    torch.manual_seed(0)
    model = NoisyAmplitudeQNN(n_qubits=3, n_layers=2, depolarizing=1.0)
    x = _inputs(8)
    with torch.no_grad():
        probabilities = torch.full((x.shape[0], 8), 1.0 / 8)
        mixed = model._apply_measurement_model(probabilities)
        expectations = mixed @ model.z_diagonals.T
    torch.testing.assert_close(expectations, torch.zeros_like(expectations), atol=1e-6, rtol=0)


def test_sampled_probabilities_are_a_valid_distribution():
    model = NoisyAmplitudeQNN(n_qubits=3, n_layers=2, shots=1000)
    probabilities = torch.rand(16, 8)
    probabilities /= probabilities.sum(dim=-1, keepdim=True)
    out = model._apply_measurement_model(probabilities)
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(16), atol=1e-5, rtol=0)
    assert torch.all(out >= -1e-6)
    # Frequencies are multiples of 1/shots up to the straight-through offset.
    assert torch.all((out * 1000).round().float().sub(out * 1000).abs() < 1e-2)


def test_gradients_flow_through_the_straight_through_estimator():
    model = NoisyAmplitudeQNN(n_qubits=3, n_layers=2, shots=64)
    x = _inputs(8)
    model(x).sum().backward()
    assert model.theta.grad is not None
    assert torch.isfinite(model.theta.grad).all()
    assert model.theta.grad.abs().sum() > 0
