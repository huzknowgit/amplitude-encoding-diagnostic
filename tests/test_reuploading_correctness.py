"""Verification of the re-uploading classifier against an independent reference.

The reference builds full dense unitaries with NumPy Kronecker products, entirely
independently of the torch implementation, so agreement validates the affine
angle maps, gate matrices, bit-ordering, entangler composition, and the batched
per-sample fused-layer construction all at once. The symmetry certificate
(``test_logit_is_not_even``) is the paper's central claim made concrete: unlike
``AmplitudeQNN``, this model's logit is genuinely non-even in the input.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models_reuploading import (
    ReuploadingQNN,
    coverage_layers,
    reuploading_parameter_count,
)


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


def _reference_logits(model: ReuploadingQNN, x: np.ndarray) -> np.ndarray:
    n, layers, n_features = model.n_qubits, model.n_layers, model.n_features
    weight = model.angle_weight.detach().numpy().astype(np.float64)
    bias = model.angle_bias.detach().numpy().astype(np.float64)
    batch = x.shape[0]

    # Start from |0...0>: amplitude 1 on basis state 0.
    psi = np.zeros((batch, 2**n), dtype=complex)
    psi[:, 0] = 1.0

    def angle(sample: int, layer: int, qubit: int, rot: int) -> float:
        slot = 2 * n * layer + 2 * qubit + rot
        feat = slot % n_features
        return float(weight[layer, qubit, rot] * x[sample, feat] + bias[layer, qubit, rot])

    for sample in range(batch):
        state = psi[sample]
        for layer in range(layers):
            for qubit in range(n):
                mats = [np.eye(2, dtype=complex)] * n
                mats[qubit] = _ry(angle(sample, layer, qubit, 0))
                state = _kron_all(mats) @ state
                mats[qubit] = _rz(angle(sample, layer, qubit, 1))
                state = _kron_all(mats) @ state
            if n >= 2:
                for qubit in range(n):
                    state = _cnot(n, qubit, (qubit + 1) % n) @ state
        psi[sample] = state

    probabilities = np.abs(psi) ** 2
    z_diagonals = np.array(
        [[1 if (i & (1 << (n - q - 1))) == 0 else -1 for i in range(2**n)] for q in range(n)]
    )
    expectations = probabilities @ z_diagonals.T
    weights = model.readout_weights.detach().numpy().astype(np.float64)
    return expectations @ weights + float(model.readout_bias.detach())


@pytest.mark.parametrize(
    ("n_qubits", "n_layers", "n_features"),
    [(2, 3, 4), (3, 3, 5), (4, 3, 13), (6, 6, 64)],
)
def test_matches_dense_reference(n_qubits: int, n_layers: int, n_features: int) -> None:
    torch.manual_seed(7)
    model = ReuploadingQNN(n_qubits=n_qubits, n_layers=n_layers, n_features=n_features)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, n_features)).astype(np.float32)
    reference = _reference_logits(model, x)
    actual = model(torch.as_tensor(x)).detach().numpy()
    assert np.abs(actual - reference).max() < 1e-4


def test_autograd_matches_finite_differences() -> None:
    torch.manual_seed(4)
    model = ReuploadingQNN(n_qubits=3, n_layers=2, n_features=5)
    rng = np.random.default_rng(1)
    x = torch.as_tensor(rng.normal(size=(4, 5)).astype(np.float32))
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss_fn(model(x), y).backward()

    params = {
        "angle_weight": model.angle_weight,
        "angle_bias": model.angle_bias,
        "readout_weights": model.readout_weights,
        "readout_bias": model.readout_bias,
    }
    eps = 1e-3
    for name, param in params.items():
        assert param.grad is not None, name
        autograd = param.grad.clone()
        finite = torch.zeros_like(autograd)
        with torch.no_grad():
            for index in np.ndindex(*param.shape):
                original = param[index].item()
                param[index] = original + eps
                loss_plus = loss_fn(model(x), y).item()
                param[index] = original - eps
                loss_minus = loss_fn(model(x), y).item()
                param[index] = original
                finite[index] = (loss_plus - loss_minus) / (2 * eps)
        assert (autograd - finite).abs().max().item() < 1e-3, name


def test_forward_preserves_probability_mass() -> None:
    torch.manual_seed(2)
    model = ReuploadingQNN(n_qubits=5, n_layers=4, n_features=30)
    x = torch.randn(9, 30)
    features = x.to(torch.float32)
    gathered = features[:, model.feature_index.reshape(-1)].reshape(9, 4, 5, 2)
    angles = model.angle_weight * gathered + model.angle_bias
    state = torch.zeros(9, 32, dtype=torch.complex64)
    state[:, 0] = 1.0
    unitaries = model._batched_layer_unitaries(angles)
    for layer in range(4):
        state = torch.einsum("bij,bj->bi", unitaries[:, layer], state)
    total = state.abs().square().sum(dim=-1)
    assert torch.allclose(total, torch.ones(9), atol=1e-5)


def test_logit_is_not_even() -> None:
    """Symmetry certificate: the logit must NOT satisfy f(x) = f(-x).

    This is the paper's whole point -- amplitude encoding forces an even logit,
    but re-uploading does not, so sign information survives.
    """

    torch.manual_seed(11)
    model = ReuploadingQNN(n_qubits=4, n_layers=3, n_features=10)
    rng = np.random.default_rng(3)
    x = torch.as_tensor(rng.normal(size=(16, 10)).astype(np.float32))
    with torch.no_grad():
        f_pos = model(x)
        f_neg = model(-x)
    assert (f_pos - f_neg).abs().max().item() > 0.01


def test_every_feature_is_covered_at_coverage_depth() -> None:
    for n_features, n_qubits in [(13, 4), (30, 5), (34, 6), (64, 6)]:
        n_layers = coverage_layers(n_features, n_qubits)
        model = ReuploadingQNN(
            n_qubits=n_qubits, n_layers=n_layers, n_features=n_features
        )
        hit = set(model.feature_index.reshape(-1).tolist())
        assert hit == set(range(n_features)), (n_features, n_qubits)


@pytest.mark.parametrize(
    ("n_features", "n_qubits", "expected"),
    [(13, 4, 3), (30, 5, 3), (34, 6, 3), (64, 6, 6), (100, 4, 13)],
)
def test_coverage_layers_values(n_features: int, n_qubits: int, expected: int) -> None:
    assert coverage_layers(n_features, n_qubits) == expected


def test_coverage_layers_respects_minimum() -> None:
    # 4 features on 6 qubits needs 1 layer, but the floor keeps it at 3.
    assert coverage_layers(4, 6) == 3
    assert coverage_layers(4, 6, minimum=1) == 1


@pytest.mark.parametrize(
    ("n_qubits", "n_layers", "expected"),
    [(4, 3, 53), (5, 3, 66), (6, 3, 79), (6, 6, 151)],
)
def test_reuploading_parameter_count_values(
    n_qubits: int, n_layers: int, expected: int
) -> None:
    assert reuploading_parameter_count(n_qubits, n_layers) == expected
    model = ReuploadingQNN(n_qubits=n_qubits, n_layers=n_layers, n_features=13)
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert actual == expected


def test_deterministic_under_fixed_seed() -> None:
    torch.manual_seed(0)
    model = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    x = torch.randn(4, 5)
    assert torch.equal(model(x), model(x))

    torch.manual_seed(0)
    model_a = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    torch.manual_seed(0)
    model_b = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    xb = torch.randn(4, 5)
    assert torch.equal(model_a(xb), model_b(xb))


def test_batch_shape_handling() -> None:
    torch.manual_seed(1)
    model = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    x_single = torch.randn(5)
    x_batch = torch.randn(7, 5)
    out_single = model(x_single)
    out_batch = model(x_batch)
    assert out_single.shape == ()
    assert out_batch.shape == (7,)
    # A (1, D) input yields a length-1 vector, and its value matches the
    # squeezed 1-D path on the same features.
    out_row = model(x_single.unsqueeze(0))
    assert out_row.shape == (1,)
    assert torch.allclose(out_row.squeeze(0), out_single, atol=1e-6)


def test_accepts_padded_input() -> None:
    torch.manual_seed(1)
    model = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    x = torch.randn(4, 5)
    padded = torch.cat([x, torch.randn(4, 3)], dim=-1)  # D = 8 > n_features = 5
    # Padding columns are never indexed (idx < n_features), so the logit is
    # unchanged regardless of the padding values.
    assert torch.allclose(model(x), model(padded), atol=1e-6)


def test_rejects_too_few_features() -> None:
    model = ReuploadingQNN(n_qubits=3, n_layers=3, n_features=5)
    with pytest.raises(ValueError, match="at least 5 features"):
        model(torch.randn(4, 4))


def test_trainability_on_sign_toy_problem() -> None:
    """30 Adam steps on a sign-of-feature-0 problem must reduce BCE materially.

    AmplitudeQNN provably cannot learn this (its logit is even in x); the
    re-uploading model can, which is exactly what this smoke test proves.
    """

    torch.manual_seed(0)
    model = ReuploadingQNN(n_qubits=4, n_layers=3, n_features=6)
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(128, 6)).astype(np.float32))
    y = (x[:, 0] > 0).float()

    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    initial = loss_fn(model(x), y).item()
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    final = loss_fn(model(x), y).item()
    assert final < 0.8 * initial, (initial, final)
