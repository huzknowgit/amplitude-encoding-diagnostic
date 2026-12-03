"""Multiclass heads for both encodings -- A2 Phase 4.

The suite is otherwise all-binary, which is a standing objection to it. The
extension needed is small and is deliberately confined to the *readout*: the
state preparation, the variational ansatz, and the per-qubit Z expectations are
untouched, so the multiclass models inherit the verified circuit simulation and
differ from their binary counterparts only in mapping ``n_qubits`` expectation
values to ``K`` logits instead of one.

This placement is the point, not a convenience. The framework's claim is that
the encoding fixes the hypothesis class and everything downstream lives inside
the ceiling it sets. A ``K``-way readout is downstream, so the claim predicts
that the multiclass models remain bounded by the *same* encoding ceiling, now
measured as a ``K``-way classification accuracy.

Note which instrument survives the generalization. The ceiling probe is a
classifier accuracy and so is multiclass-native -- it needs no modification at
all. The trace distance ``T_E`` is a two-state quantity and does not generalize
without a choice (pairwise, one-vs-rest, or a multi-hypothesis discrimination
bound), each of which is a different object. That asymmetry is a further reason
to report the probe rather than ``T``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from .models import AmplitudeQNN
from .models_angle import AngleQNN


class MulticlassHeadMixin:
    """Replaces the scalar readout with a ``(n_qubits, n_classes)`` linear map."""

    # Provided by the QNN base class this mixin is combined with.
    n_qubits: int
    z_diagonals: torch.Tensor
    _apply_measurement_model: Callable[[torch.Tensor], torch.Tensor]

    def __init__(self, *args, n_classes: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        self.n_classes = n_classes
        # Match the binary head's initialization scale so the multiclass runs
        # are not accidentally advantaged or handicapped at initialization.
        self.readout_weights = nn.Parameter(
            torch.ones(self.n_qubits, n_classes) / self.n_qubits
        )
        self.readout_bias = nn.Parameter(torch.zeros(n_classes))

    def _readout(self, probabilities: torch.Tensor) -> torch.Tensor:
        probabilities = self._apply_measurement_model(probabilities)
        expectations = probabilities @ self.z_diagonals.to(probabilities.device).T
        return expectations @ self.readout_weights + self.readout_bias


class MulticlassAmplitudeQNN(MulticlassHeadMixin, AmplitudeQNN):
    """Amplitude-encoded classifier with a ``K``-way readout."""


class MulticlassAngleQNN(MulticlassHeadMixin, AngleQNN):
    """Angle-encoded classifier with a ``K``-way readout."""


class MulticlassClassicalNN(nn.Module):
    """Parameter-matched classical control with a ``K``-way head.

    Mirrors :class:`~qnn_vs_classical.models.ClassicalTinyNN` (one hidden ReLU
    layer) so the comparison stays like-for-like.
    """

    def __init__(self, input_dim: int, hidden_units: int, n_classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def multiclass_parameter_count(n_qubits: int, n_layers: int, n_classes: int) -> int:
    """Trainable parameters: ansatz plus the ``K``-way readout."""

    return 2 * n_layers * n_qubits + n_qubits * n_classes + n_classes


def matched_hidden_units(input_dim: int, target_params: int, n_classes: int) -> int:
    """Hidden width making the classical control's parameter count closest to target.

    Solves ``h * (input_dim + 1 + n_classes) + n_classes = target`` over the
    integers and clamps to at least one unit.
    """

    per_unit = input_dim + 1 + n_classes
    return max(1, round((target_params - n_classes) / per_unit))
