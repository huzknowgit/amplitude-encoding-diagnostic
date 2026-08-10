"""Static angle-encoding variational classifier.

This model exists to isolate the *encoding* as the experimental variable. It
shares :class:`~qnn_vs_classical.models.AmplitudeQNN`'s variational ansatz
exactly -- the same RY/RZ-per-qubit layers, the same CNOT ring, the same
trainable linear readout over per-qubit Z expectations -- and differs from it in
one respect only: how the classical data enters the circuit.

``AmplitudeQNN`` writes a normalized d-vector into the 2**n amplitudes of an
n-qubit register, which makes the encoded density invariant under ``x -> -x``.
``AngleQNN`` instead prepares the product state

    |psi(x)> = tensor_i ( cos(x_i / 2) |0> + sin(x_i / 2) |1> )

by applying ``RY(x_i)`` to qubit ``i`` of ``|0...0>``. One qubit carries one
feature, so the register is ``n_features`` qubits wide rather than
``log2(n_features)``. Crucially the map ``x -> |psi(x)>`` is *not* even: flipping
the sign of a feature flips the sign of its ``sin`` amplitude, which is not a
global phase, so the amplitude encoding's rho(x) = rho(-x) collapse has no
analogue here. That is precisely the property the cross-encoding dissociation
test needs.

Cost note: unlike the data re-uploading model, the data-dependent part is only
the state preparation. The variational layers are *shared* across the batch, so
the per-layer dense unitary is built once per forward pass rather than once per
sample, and the model costs about the same as ``AmplitudeQNN`` at equal qubit
count. This is what makes an 8-qubit angle-encoding arm tractable where an
8-qubit re-uploading arm is not.

Verified against an independent dense-NumPy reference in
``tests/test_angle_correctness.py``.
"""

from __future__ import annotations

import torch
from torch import nn

from .models import AmplitudeQNN


class AngleQNN(AmplitudeQNN):
    """Angle-encoded variational classifier sharing AmplitudeQNN's ansatz.

    Args:
        n_features: number of input features; one qubit is allocated per
            feature, so the register is ``n_features`` qubits wide.
        n_layers: number of variational layers (identical semantics to
            :class:`AmplitudeQNN`).
    """

    def __init__(self, n_features: int, n_layers: int = 5) -> None:
        if n_features < 1:
            raise ValueError("n_features must be positive")
        super().__init__(n_qubits=n_features, n_layers=n_layers)
        self.n_features = n_features

    def _encode(self, features: torch.Tensor) -> torch.Tensor:
        """Prepare the angle-encoded product state.

        Applies ``RY(x_i)`` to qubit ``i`` of ``|0...0>``. Because
        ``RY(t)|0> = cos(t/2)|0> + sin(t/2)|1>``, the register state is the
        Kronecker product of the per-qubit pairs, built big-endian so qubit 0 is
        the most significant factor -- matching the convention in
        :meth:`AmplitudeQNN._layer_unitaries`.

        Args:
            features: real tensor of shape ``(B, n_features)``.

        Returns:
            complex64 tensor of shape ``(B, 2**n_features)``.
        """

        half = 0.5 * features
        # (B, n, 2): per-qubit amplitudes [cos(x/2), sin(x/2)].
        pairs = torch.stack((torch.cos(half), torch.sin(half)), dim=-1)

        state = pairs[:, 0]  # (B, 2)
        for qubit in range(1, self.n_features):
            state = torch.einsum("bd,be->bde", state, pairs[:, qubit]).reshape(
                features.shape[0], -1
            )
        return state.to(torch.complex64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {x.shape[-1]}"
            )

        features = x.to(device=self.theta.device, dtype=torch.float32)
        state = self._encode(features)

        unitaries = self._layer_unitaries()
        for layer in range(self.n_layers):
            state = state @ unitaries[layer].T

        probabilities = state.abs().square().float()
        expectations = probabilities @ self.z_diagonals.to(probabilities.device).T
        return expectations @ self.readout_weights + self.readout_bias


def angle_parameter_count(n_features: int, n_layers: int) -> int:
    """Trainable parameter count: ``2 * n_layers * n_features + n_features + 1``.

    Identical in form to :func:`qnn_vs_classical.models.qnn_parameter_count`,
    since the ansatz is shared; only the qubit count differs (one qubit per
    feature rather than ``log2`` of the feature count).
    """

    return 2 * n_layers * n_features + n_features + 1
