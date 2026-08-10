"""Verification of the angle-encoding simulator against an independent reference.

Mirrors ``tests/test_quantum_correctness.py``: the reference builds the encoded
state and every gate with NumPy Kronecker products, independently of the torch
implementation, so agreement validates the RY state preparation, the big-endian
bit ordering, the shared variational layers, and the readout together.

The non-evenness test is the scientifically load-bearing one: it certifies that
``AngleQNN`` is *not* invariant under ``x -> -x``, which is the property that
makes it a valid contrast against amplitude encoding in the cross-encoding
dissociation experiment.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models import AmplitudeQNN
from qnn_vs_classical.models_angle import AngleQNN, angle_parameter_count


def _kron_all(mats: list[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for mat in mats:
        out = np.kron(out, mat)
    return out


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


def _cnot(n: int, control: int, target: int) -> np.ndarray:
    dim = 2**n
    unitary = np.zeros((dim, dim), dtype=complex)
    control_mask = 1 << (n - control - 1)
    target_mask = 1 << (n - target - 1)
    for i in range(dim):
        j = i ^ target_mask if i & control_mask else i
        unitary[j, i] = 1.0
    return unitary


def _reference_logits(qnn: AngleQNN, x: np.ndarray) -> np.ndarray:
    """Dense NumPy reference: prepare |0..0>, RY-encode, then run the ansatz."""

    n, layers = qnn.n_qubits, qnn.n_layers
    theta = qnn.theta.detach().numpy().astype(np.float64)

    # State preparation: apply RY(x_i) to qubit i of |0...0>, sample by sample.
    states = []
    for row in x:
        psi = np.zeros(2**n, dtype=complex)
        psi[0] = 1.0
        for qubit in range(n):
            mats = [np.eye(2, dtype=complex)] * n
            mats[qubit] = _ry(float(row[qubit]))
            psi = _kron_all(mats) @ psi
        states.append(psi)
    psi = np.stack(states)

    for layer in range(layers):
        for qubit in range(n):
            mats = [np.eye(2, dtype=complex)] * n
            mats[qubit] = _ry(theta[layer, qubit, 0])
            psi = psi @ _kron_all(mats).T
            mats[qubit] = _rz(theta[layer, qubit, 1])
            psi = psi @ _kron_all(mats).T
        if n >= 2:
            for qubit in range(n):
                psi = psi @ _cnot(n, qubit, (qubit + 1) % n).T

    probabilities = np.abs(psi) ** 2
    z_diagonals = np.array(
        [[1 if (i & (1 << (n - q - 1))) == 0 else -1 for i in range(2**n)] for q in range(n)]
    )
    expectations = probabilities @ z_diagonals.T
    weights = qnn.readout_weights.detach().numpy().astype(np.float64)
    return expectations @ weights + float(qnn.readout_bias.detach())


@pytest.mark.parametrize(("n_features", "n_layers"), [(1, 2), (2, 1), (3, 4), (4, 3), (6, 5)])
def test_angle_qnn_matches_dense_reference(n_features: int, n_layers: int) -> None:
    torch.manual_seed(11)
    qnn = AngleQNN(n_features=n_features, n_layers=n_layers)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, n_features)).astype(np.float32)
    reference = _reference_logits(qnn, x)
    actual = qnn(torch.as_tensor(x)).detach().numpy()
    assert np.abs(actual - reference).max() < 1e-5


def test_encoded_state_is_normalized() -> None:
    torch.manual_seed(5)
    qnn = AngleQNN(n_features=4, n_layers=2)
    x = torch.randn(7, 4)
    state = qnn._encode(x)
    norms = state.abs().square().sum(dim=-1)
    assert torch.allclose(norms, torch.ones(7), atol=1e-5)


def test_forward_preserves_probability_mass() -> None:
    torch.manual_seed(6)
    qnn = AngleQNN(n_features=3, n_layers=3)
    x = torch.randn(4, 3)
    state = qnn._encode(x)
    for layer in range(qnn.n_layers):
        state = state @ qnn._layer_unitaries()[layer].T
    assert torch.allclose(state.abs().square().sum(dim=-1), torch.ones(4), atol=1e-5)


def test_angle_logit_is_not_even() -> None:
    """The scientific certificate: f(x) != f(-x), unlike amplitude encoding.

    Amplitude encoding satisfies rho(x) = rho(-x) exactly, so its logit is even.
    Angle encoding must not be, or it would be useless as a contrast in the
    cross-encoding dissociation test.
    """

    torch.manual_seed(13)
    qnn = AngleQNN(n_features=4, n_layers=3)
    x = torch.randn(16, 4)
    forward = qnn(x)
    flipped = qnn(-x)
    assert (forward - flipped).abs().max() > 1e-3


def test_amplitude_logit_is_even_by_contrast() -> None:
    """Companion to the above: AmplitudeQNN *is* exactly even, as theory requires."""

    torch.manual_seed(13)
    qnn = AmplitudeQNN(n_qubits=3, n_layers=3)
    x = torch.randn(16, 8)
    assert (qnn(x) - qnn(-x)).abs().max() < 1e-5


def test_autograd_matches_finite_differences() -> None:
    torch.manual_seed(2)
    qnn = AngleQNN(n_features=3, n_layers=2)
    rng = np.random.default_rng(1)
    x = torch.as_tensor(rng.normal(size=(4, 3)).astype(np.float32))
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss_fn(qnn(x), y).backward()
    assert qnn.theta.grad is not None
    autograd = qnn.theta.grad.clone()

    eps = 1e-3
    finite = torch.zeros_like(autograd)
    with torch.no_grad():
        for index in np.ndindex(*qnn.theta.shape):
            original = qnn.theta[index].item()
            qnn.theta[index] = original + eps
            loss_plus = loss_fn(qnn(x), y).item()
            qnn.theta[index] = original - eps
            loss_minus = loss_fn(qnn(x), y).item()
            qnn.theta[index] = original
            finite[index] = (loss_plus - loss_minus) / (2 * eps)
    assert (autograd - finite).abs().max().item() < 1e-3


def test_parameter_count_matches_module() -> None:
    qnn = AngleQNN(n_features=5, n_layers=4)
    expected = angle_parameter_count(5, 4)
    actual = sum(p.numel() for p in qnn.parameters() if p.requires_grad)
    assert actual == expected


def test_rejects_wrong_feature_count() -> None:
    qnn = AngleQNN(n_features=4, n_layers=2)
    with pytest.raises(ValueError, match="Expected 4 features"):
        qnn(torch.randn(2, 5))
