"""Model definitions: the classical baseline and the statevector-simulated QNN.

Both models emit a single binary logit and are trained with identical procedure
(see ``train.py``). Parameter-count matching helpers keep the comparison fair.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters that require gradients."""

    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def qnn_parameter_count(n_qubits: int, n_layers: int) -> int:
    """Return the trainable parameter count for the amplitude QNN.

    2 rotation angles per qubit per layer, plus an (n_qubits + 1)-parameter
    linear readout.
    """

    return n_layers * n_qubits * 2 + n_qubits + 1


def classical_parameter_count(input_dim: int, hidden_units: int) -> int:
    """Return the parameter count for ClassicalTinyNN without instantiating it.

    hidden * (input + 1) weights+biases in layer one, (hidden + 1) in layer two,
    which simplifies to hidden * (input + 2) + 1.
    """

    return hidden_units * (input_dim + 2) + 1


def matched_classical_hidden_units(input_dim: int, target_parameter_count: int) -> int:
    """Pick the hidden width whose parameter count is closest to the target.

    Ties are broken toward the smaller width. Exact matching is only possible
    when (target - 1) is divisible by (input_dim + 2); otherwise the nearest
    achievable count is used and the residual mismatch is reported in the
    experiment outputs.
    """

    if input_dim < 1:
        raise ValueError("input_dim must be positive")
    if target_parameter_count < 1:
        raise ValueError("target_parameter_count must be positive")

    raw_width = (target_parameter_count - 1) / (input_dim + 2)
    candidates = {
        1,
        max(1, math.floor(raw_width)),
        max(1, math.ceil(raw_width)),
    }
    return min(
        candidates,
        key=lambda width: (
            abs(classical_parameter_count(input_dim, width) - target_parameter_count),
            width,
        ),
    )


class ClassicalTinyNN(nn.Module):
    """Small parameter-matched classical neural baseline (input -> hidden -> 1, tanh)."""

    def __init__(self, input_dim: int = 64, hidden_units: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float()).squeeze(-1)


def _fused_rotation_gates(theta: torch.Tensor) -> torch.Tensor:
    """Build all fused RZ(theta_z) @ RY(theta_y) gates in one vectorized pass.

    With RY(t) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]] and
    RZ(t) = diag(e^{-i t/2}, e^{+i t/2}), the product is

        RZ @ RY = [[e^{-i z} cos y, -e^{-i z} sin y],
                   [e^{+i z} sin y,  e^{+i z} cos y]]

    with y = theta_y / 2 and z = theta_z / 2.

    Args:
        theta: real tensor of shape (n_layers, n_qubits, 2); [..., 0] is the RY
            angle and [..., 1] the RZ angle.

    Returns:
        complex64 tensor of shape (n_layers, n_qubits, 2, 2).
    """

    half_y = 0.5 * theta[..., 0]
    half_z = 0.5 * theta[..., 1]
    cos_y = torch.cos(half_y)
    sin_y = torch.sin(half_y)
    phase_plus = torch.complex(torch.cos(half_z), torch.sin(half_z))
    phase_minus = phase_plus.conj()
    top = torch.stack((phase_minus * cos_y, -phase_minus * sin_y), dim=-1)
    bottom = torch.stack((phase_plus * sin_y, phase_plus * cos_y), dim=-1)
    return torch.stack((top, bottom), dim=-2)


def _cnot_permutation(n_qubits: int, control: int, target: int) -> torch.Tensor:
    """Return the basis-state index permutation implementing CNOT(control, target).

    Uses big-endian ordering: qubit 0 is the most significant bit of the basis
    index. CNOT is an involution, so the permutation equals its own inverse.
    """

    if control == target:
        raise ValueError("CNOT control and target qubits must differ.")
    if not (0 <= control < n_qubits and 0 <= target < n_qubits):
        raise ValueError("CNOT qubit indices out of range.")

    dim = 2**n_qubits
    perm = torch.empty(dim, dtype=torch.long)
    control_mask = 1 << (n_qubits - control - 1)
    target_mask = 1 << (n_qubits - target - 1)
    for old_index in range(dim):
        new_index = old_index ^ target_mask if old_index & control_mask else old_index
        perm[new_index] = old_index
    return perm


def _compose_permutations(perms: list[torch.Tensor]) -> torch.Tensor:
    """Compose index permutations so one gather applies them all in sequence.

    Applying p1 then p2 to a state s gives s[p1][p2] == s[p1[p2]], so the
    sequential application of p1, p2, ..., pk collapses to a single permutation.
    """

    combined = perms[0]
    for perm in perms[1:]:
        combined = combined[perm]
    return combined


def _z_diagonals(n_qubits: int) -> torch.Tensor:
    """Per-qubit Pauli-Z diagonal (+1 for bit 0, -1 for bit 1), big-endian."""

    dim = 2**n_qubits
    indices = torch.arange(dim)
    diagonals = []
    for qubit in range(n_qubits):
        mask = 1 << (n_qubits - qubit - 1)
        values = torch.where(indices & mask == 0, 1.0, -1.0)
        diagonals.append(values)
    return torch.stack(diagonals).float()


class AmplitudeQNN(nn.Module):
    """Statevector-simulated variational quantum classifier.

    Input vectors are interpreted as real amplitudes of an ``n_qubits`` register
    (big-endian). Each variational layer applies RY then RZ on every qubit
    followed by a ring of CNOT entanglers (q -> q+1 mod n). The binary logit is
    a trainable linear readout over per-qubit Z expectations.

    Implementation notes (verified against an independent dense-unitary
    reference, see tests/test_quantum_correctness.py):

    - Each layer's operation is assembled as one dense 2^n x 2^n unitary: all
      per-qubit RY/RZ pairs are fused into 2x2 matrices (RZ @ RY) in a single
      vectorized pass, combined per layer with differentiable Kronecker
      products (batched across layers via einsum), and the ring of CNOT
      permutations is precomposed into a single row permutation of that
      matrix. The layer then costs one (batch, 2^n) @ (2^n, 2^n) matmul. All
      fusions are mathematically exact; they only reduce tensor-op count
      (~20x fewer autograd nodes than gate-by-gate application; verified
      ~6x wall-clock speedup on CPU).
    - complex64 is used throughout; for these shallow circuits the logit error
      versus a float64 reference is ~1e-7, far below any effect size of
      interest, and autograd gradients match finite differences.
    """

    ring_perm: torch.Tensor
    z_diagonals: torch.Tensor

    def __init__(self, n_qubits: int = 6, n_layers: int = 5) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be positive")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        # Scale down the angle init with circuit size to avoid starting deep in
        # a scrambled (barren-plateau-like) regime; see report for diagnostics.
        init_scale = 1.0 / math.sqrt(n_qubits * n_layers)
        self.theta = nn.Parameter(init_scale * torch.randn(n_layers, n_qubits, 2))
        self.readout_weights = nn.Parameter(torch.ones(n_qubits) / n_qubits)
        self.readout_bias = nn.Parameter(torch.zeros(()))

        # A ring needs at least 2 qubits; with 1 qubit there is nothing to entangle.
        if n_qubits >= 2:
            ring = [
                _cnot_permutation(n_qubits, q, (q + 1) % n_qubits) for q in range(n_qubits)
            ]
            ring_perm = _compose_permutations(ring)
        else:
            ring_perm = torch.arange(2, dtype=torch.long)
        self.register_buffer("ring_perm", ring_perm, persistent=False)
        self.register_buffer("z_diagonals", _z_diagonals(n_qubits), persistent=False)

    def _layer_unitaries(self) -> torch.Tensor:
        """Assemble every layer (fused RY/RZ rotations + CNOT ring) as dense unitaries.

        Kronecker order matches the big-endian convention: qubit 0 is the
        leftmost factor (most significant bit). Row-permuting the rotation
        unitary by ``ring_perm`` left-multiplies it by the ring's permutation
        matrix, i.e. the entanglers act after the rotations.

        Returns:
            complex64 tensor of shape (n_layers, 2^n, 2^n).
        """

        gates = _fused_rotation_gates(self.theta)  # (L, n, 2, 2)
        unitaries = gates[:, 0]
        dim = 2
        for qubit in range(1, self.n_qubits):
            # Batched Kronecker product across layers.
            unitaries = torch.einsum("lab,lcd->lacbd", unitaries, gates[:, qubit]).reshape(
                self.n_layers, dim * 2, dim * 2
            )
            dim *= 2
        if self.n_qubits >= 2:
            unitaries = unitaries[:, self.ring_perm]
        return unitaries

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_dim = 2**self.n_qubits
        if x.shape[-1] != expected_dim:
            raise ValueError(f"Expected {expected_dim} amplitudes, got {x.shape[-1]}")

        amplitudes = x.to(device=self.theta.device, dtype=torch.float32)
        norms = torch.linalg.vector_norm(amplitudes, dim=-1, keepdim=True)
        if torch.any(norms <= 1e-12):
            raise ValueError("AmplitudeQNN received a zero-norm input vector.")
        state = (amplitudes / norms).to(torch.complex64)

        unitaries = self._layer_unitaries()
        for layer in range(self.n_layers):
            # Row vectors: state' = state @ U^T applies state' = U state per sample.
            state = state @ unitaries[layer].T

        probabilities = state.abs().square().float()
        return self._readout(probabilities)

    def _apply_measurement_model(self, probabilities: torch.Tensor) -> torch.Tensor:
        """Measurement model applied to the exact outcome distribution.

        The base model reads out exact expectation values, so this is the
        identity and the numerics are unchanged. Subclasses (see
        :mod:`qnn_vs_classical.models_noisy`) override it to inject finite-shot
        sampling or depolarizing noise without touching the verified circuit
        simulation above.
        """

        return probabilities

    def _readout(self, probabilities: torch.Tensor) -> torch.Tensor:
        """Per-qubit Z expectations through the trainable linear readout."""

        probabilities = self._apply_measurement_model(probabilities)
        expectations = probabilities @ self.z_diagonals.to(probabilities.device).T
        return expectations @ self.readout_weights + self.readout_bias
