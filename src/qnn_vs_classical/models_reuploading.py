"""Data re-uploading quantum classifier (Pérez-Salinas et al., Quantum 4, 226).

This module implements the paper's *principled* remedy for the parity pathology
of :class:`~qnn_vs_classical.models.AmplitudeQNN`. Amplitude encoding maps a real
feature vector ``x`` to a normalized state whose density matrix satisfies
``rho(x) = rho(-x)`` (global sign is an unobservable phase), so the amplitude
QNN's logit is provably an *even* function: ``f(x) = f(-x)``. Any task whose
label depends on the sign of a feature is therefore unlearnable by that model.

The re-uploading classifier avoids this. The circuit starts from ``|0...0>`` and
the input enters *only* through the rotation angles -- never as amplitudes. Each
rotation angle is an affine function ``w * x[idx] + b`` of a single feature, and
because ``RY``/``RZ`` are not even in their angle, the resulting logit is a
genuinely non-even function of ``x``. See ``tests/test_reuploading_correctness.py``
for the symmetry certificate that makes this concrete.

Circuit structure (mirrors ``AmplitudeQNN`` for a fair, apples-to-apples
comparison):

- ``n_layers`` layers, each applying a per-qubit fused ``RZ @ RY`` rotation
  followed by the *same* ring of CNOT entanglers (``q -> q+1 mod n``).
- Per layer/qubit there are two rotations (``RY`` then ``RZ``), each an
  independent affine map of one feature. Slot ``s = 2*n*l + 2*q + r`` (with
  ``r = 0`` for ``RY``, ``r = 1`` for ``RZ``) owns a trainable scalar weight
  ``w_s`` and bias ``b_s``; the feature it reads is ``idx(s) = s mod n_features``
  (round-robin over the *original* pre-padding feature count).
- Readout is identical in style to ``AmplitudeQNN``: per-qubit ``<Z>``
  expectations feed a trainable linear map to a single binary logit.

Because the angles are data-dependent, the layer unitaries are *per-sample*
(unlike ``AmplitudeQNN``, whose unitaries are shared across the batch). The
implementation reuses the exact module-level gate/permutation helpers of
``models.py`` and extends the batched-Kronecker assembly with an extra leading
batch dimension.

Parameter-count context (approximate matching; the classical control anchors the
comparison, and circuit depth is dictated by feature coverage rather than by
forcing equality with the amplitude baseline):

============  =========  ========  =====================  ======================
Dataset       n_feat.    n_qubits  ReuploadingQNN params  AmplitudeQNN params
============  =========  ========  =====================  ======================
heart         13         4         L=3 -> 53              45
breast        30         5         L=3 -> 66              56
ionosphere    34         6         L=3 -> 79              67
digits        64         6         L=6 -> 151             67
fashion       64         6         L=6 -> 151             67
============  =========  ========  =====================  ======================

Re-uploading param count is ``4*L*n + n + 1`` (two affine params -- weight and
bias -- per rotation, two rotations per qubit per layer, plus the ``n + 1``
linear readout). The depth ``L`` above is ``coverage_layers(n_features,
n_qubits)``, the smallest depth that lets every original feature reach at least
one rotation slot. The amplitude baseline's counts are ``2*L*n + n + 1`` at its
own tuned depths. The two families are not forced to identical widths; the
matched classical network remains the primary fairness anchor.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .models import (
    _cnot_permutation,
    _compose_permutations,
    _fused_rotation_gates,
    _z_diagonals,
)


def coverage_layers(n_features: int, n_qubits: int, minimum: int = 3) -> int:
    """Return the smallest depth that lets every feature reach a rotation slot.

    Each layer exposes ``2 * n_qubits`` rotation slots (two per qubit). With
    round-robin feature assignment, ``ceil(n_features / (2 * n_qubits))`` layers
    suffice to cover all features at least once; the result is floored at
    ``minimum`` so shallow circuits still have some expressive depth.
    """

    if n_features < 1:
        raise ValueError("n_features must be positive")
    if n_qubits < 1:
        raise ValueError("n_qubits must be positive")
    needed = math.ceil(n_features / (2 * n_qubits))
    return max(minimum, needed)


def reuploading_parameter_count(n_qubits: int, n_layers: int) -> int:
    """Return the trainable parameter count for :class:`ReuploadingQNN`.

    Two affine parameters (weight and bias) per rotation, two rotations per
    qubit per layer, plus an ``(n_qubits + 1)``-parameter linear readout::

        4 * n_layers * n_qubits + n_qubits + 1
    """

    return 4 * n_layers * n_qubits + n_qubits + 1


class ReuploadingQNN(nn.Module):
    """Data re-uploading variational classifier with a non-even logit.

    The register is initialized to ``|0...0>``; features enter only through
    per-rotation affine angle maps ``angle_s(x) = w_s * x[idx(s)] + b_s``. Each
    of ``n_layers`` layers applies fused per-qubit ``RZ @ RY`` rotations then the
    same CNOT ring as :class:`~qnn_vs_classical.models.AmplitudeQNN`. The binary
    logit is a trainable linear readout over per-qubit Z expectations.

    Verified against an independent dense-unitary NumPy reference and finite
    differences (see ``tests/test_reuploading_correctness.py``), exactly as the
    amplitude model is.

    Args:
        n_qubits: number of qubits in the register.
        n_layers: number of re-uploading layers.
        n_features: the *pre-padding* feature count. ``forward`` accepts inputs
            with ``D >= n_features`` columns (zero padding is ignored) and reads
            feature ``s mod n_features`` for slot ``s``.
    """

    ring_perm: torch.Tensor
    z_diagonals: torch.Tensor
    feature_index: torch.Tensor

    def __init__(self, n_qubits: int, n_layers: int, n_features: int) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be positive")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if n_features < 1:
            raise ValueError("n_features must be positive")

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_features = n_features

        # Angle weights/biases live on the (L, n, 2) rotation grid: index
        # [..., 0] is the RY angle, [..., 1] the RZ angle -- matching the layout
        # that _fused_rotation_gates consumes.
        init_scale = 1.0 / math.sqrt(n_qubits * n_layers)
        self.angle_weight = nn.Parameter(init_scale * torch.randn(n_layers, n_qubits, 2))
        self.angle_bias = nn.Parameter(init_scale * torch.randn(n_layers, n_qubits, 2))
        self.readout_weights = nn.Parameter(torch.ones(n_qubits) / n_qubits)
        self.readout_bias = nn.Parameter(torch.zeros(()))

        # Round-robin feature index per slot s = 2*n*l + 2*q + r, laid out on the
        # (L, n, 2) grid so it broadcasts against the angle tensors directly.
        slots = torch.arange(n_layers * n_qubits * 2, dtype=torch.long)
        feature_index = (slots % n_features).reshape(n_layers, n_qubits, 2)
        self.register_buffer("feature_index", feature_index, persistent=False)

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

    def _batched_layer_unitaries(self, angles: torch.Tensor) -> torch.Tensor:
        """Assemble per-sample layer unitaries from data-dependent angles.

        Mirrors ``AmplitudeQNN._layer_unitaries`` but carries a leading batch
        dimension: the fused rotations vary per sample, so each (sample, layer)
        pair has its own dense unitary.

        Args:
            angles: real tensor of shape ``(B, L, n, 2)`` of rotation angles.

        Returns:
            complex64 tensor of shape ``(B, L, 2^n, 2^n)``.
        """

        batch = angles.shape[0]
        # _fused_rotation_gates expects (L, n, 2); fold batch into the layer axis.
        gates = _fused_rotation_gates(angles.reshape(batch * self.n_layers, self.n_qubits, 2))
        gates = gates.reshape(batch, self.n_layers, self.n_qubits, 2, 2)  # (B, L, n, 2, 2)

        unitaries = gates[:, :, 0]  # (B, L, 2, 2)
        dim = 2
        for qubit in range(1, self.n_qubits):
            # Batched Kronecker product across the (batch, layer) grid.
            unitaries = torch.einsum(
                "pqab,pqcd->pqacbd", unitaries, gates[:, :, qubit]
            ).reshape(batch, self.n_layers, dim * 2, dim * 2)
            dim *= 2
        if self.n_qubits >= 2:
            unitaries = unitaries[:, :, self.ring_perm]
        return unitaries

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False
        if x.shape[-1] < self.n_features:
            raise ValueError(
                f"Expected at least {self.n_features} features, got {x.shape[-1]}"
            )

        features = x.to(device=self.angle_weight.device, dtype=torch.float32)
        batch = features.shape[0]

        # Gather each slot's feature: (B, L, n, 2). feature_index broadcasts over
        # the batch; index_select over the feature axis then reshapes to the grid.
        gathered = features[:, self.feature_index.reshape(-1)]
        gathered = gathered.reshape(batch, self.n_layers, self.n_qubits, 2)
        angles = self.angle_weight * gathered + self.angle_bias  # (B, L, n, 2)

        # Start from |0...0>: amplitude 1 on basis state 0, zero elsewhere.
        state = torch.zeros(batch, 2**self.n_qubits, dtype=torch.complex64, device=features.device)
        state[:, 0] = 1.0

        unitaries = self._batched_layer_unitaries(angles)  # (B, L, 2^n, 2^n)
        for layer in range(self.n_layers):
            # state' = U state per sample: einsum over the row index of U.
            state = torch.einsum("bij,bj->bi", unitaries[:, layer], state)

        probabilities = state.abs().square().float()
        expectations = probabilities @ self.z_diagonals.to(probabilities.device).T
        logits = expectations @ self.readout_weights + self.readout_bias
        if squeeze_batch:
            return logits.squeeze(0)
        return logits
