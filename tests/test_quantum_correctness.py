"""Verification of the statevector simulator against an independent reference.

The reference builds full dense unitaries with NumPy Kronecker products,
completely independently of the torch implementation, so agreement here
validates gate matrices, bit-ordering conventions, entangler composition,
and the fused-layer optimization all at once.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models import AmplitudeQNN, _cnot_permutation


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


def _reference_logits(qnn: AmplitudeQNN, x: np.ndarray) -> np.ndarray:
    n, layers = qnn.n_qubits, qnn.n_layers
    theta = qnn.theta.detach().numpy().astype(np.float64)
    psi = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(complex)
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


@pytest.mark.parametrize(("n_qubits", "n_layers"), [(1, 2), (2, 1), (3, 4), (4, 3), (6, 5)])
def test_qnn_matches_dense_reference(n_qubits: int, n_layers: int) -> None:
    torch.manual_seed(7)
    qnn = AmplitudeQNN(n_qubits=n_qubits, n_layers=n_layers)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2**n_qubits)).astype(np.float32)
    reference = _reference_logits(qnn, x)
    actual = qnn(torch.as_tensor(x)).detach().numpy()
    assert np.abs(actual - reference).max() < 1e-5


def test_layer_unitaries_are_unitary() -> None:
    torch.manual_seed(1)
    qnn = AmplitudeQNN(n_qubits=4, n_layers=3)
    unitaries = qnn._layer_unitaries().detach()
    identity = torch.eye(16, dtype=torch.complex64)
    for layer in range(3):
        u = unitaries[layer]
        assert torch.allclose(u.conj().T @ u, identity, atol=1e-5)


def test_forward_preserves_probability_mass() -> None:
    torch.manual_seed(2)
    qnn = AmplitudeQNN(n_qubits=5, n_layers=4)
    x = torch.randn(9, 32)
    state = (x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)).to(torch.complex64)
    for layer_unitary in qnn._layer_unitaries().detach():
        state = state @ layer_unitary.T
    total = state.abs().square().sum(dim=-1)
    assert torch.allclose(total, torch.ones(9), atol=1e-5)


def test_autograd_matches_finite_differences() -> None:
    torch.manual_seed(4)
    qnn = AmplitudeQNN(n_qubits=3, n_layers=2)
    rng = np.random.default_rng(1)
    x = torch.as_tensor(rng.normal(size=(4, 8)).astype(np.float32))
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


def test_cnot_permutation_rejects_control_equal_target() -> None:
    with pytest.raises(ValueError, match="must differ"):
        _cnot_permutation(2, 0, 0)


def test_cnot_permutation_is_involution() -> None:
    perm = _cnot_permutation(3, 0, 2)
    assert torch.equal(perm[perm], torch.arange(8))


def test_single_qubit_model_is_deterministic() -> None:
    torch.manual_seed(0)
    qnn = AmplitudeQNN(n_qubits=1, n_layers=2)
    x = torch.tensor([[0.6, 0.8]])
    assert torch.equal(qnn(x), qnn(x))


def test_qnn_rejects_wrong_dimension_and_zero_input() -> None:
    qnn = AmplitudeQNN(n_qubits=3, n_layers=1)
    with pytest.raises(ValueError, match="Expected 8 amplitudes"):
        qnn(torch.ones(1, 7))
    with pytest.raises(ValueError, match="zero-norm"):
        qnn(torch.zeros(1, 8))
