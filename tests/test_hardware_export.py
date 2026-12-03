"""Cross-framework check: Qiskit circuits must reproduce the project simulator.

This is an independent third implementation of the same model (after the
dense-NumPy reference in ``test_quantum_correctness.py``), written against a
different framework's endianness and gate conventions. Agreement here is the
evidence that the circuits submitted to hardware are the trained model.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models import AmplitudeQNN
from qnn_vs_classical.models_angle import AngleQNN

qiskit = pytest.importorskip("qiskit")

from qnn_vs_classical.hardware_export import (  # noqa: E402
    amplitude_circuit,
    angle_circuit,
    model_logit,
    z_expectations,
)


@pytest.mark.parametrize("n_qubits,n_layers", [(1, 1), (2, 2), (3, 3), (4, 2)])
def test_amplitude_circuit_matches_simulator(n_qubits, n_layers):
    torch.manual_seed(n_qubits * 10 + n_layers)
    model = AmplitudeQNN(n_qubits=n_qubits, n_layers=n_layers)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 2**n_qubits))
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    with torch.no_grad():
        reference = model(torch.as_tensor(x, dtype=torch.float32)).numpy()

    theta = model.theta.detach().numpy()
    for row, expected in zip(x, reference, strict=True):
        circuit = amplitude_circuit(row, theta, n_qubits)
        logit = model_logit(model, z_expectations(circuit, n_qubits))
        assert logit == pytest.approx(float(expected), abs=2e-5)


@pytest.mark.parametrize("n_features,n_layers", [(2, 2), (3, 1), (4, 3)])
def test_angle_circuit_matches_simulator(n_features, n_layers):
    torch.manual_seed(n_features * 7 + n_layers)
    model = AngleQNN(n_features=n_features, n_layers=n_layers)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, n_features))

    with torch.no_grad():
        reference = model(torch.as_tensor(x, dtype=torch.float32)).numpy()

    theta = model.theta.detach().numpy()
    for row, expected in zip(x, reference, strict=True):
        circuit = angle_circuit(row, theta, n_features)
        logit = model_logit(model, z_expectations(circuit, n_features))
        assert logit == pytest.approx(float(expected), abs=2e-5)
