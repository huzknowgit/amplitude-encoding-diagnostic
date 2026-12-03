"""Export trained models to Qiskit circuits -- A2 Phase 4 hardware arm.

A simulator-only submission invites the "this is ML methodology, not quantum
information" objection, so the headline conditions should run on real hardware.
Submitting to a device requires the user's own IBM Quantum account, which this
code does not have; what it *can* do without one is build the circuits and prove
they are the same model.

That proof is the point of this module, and it has independent value. The
circuits are constructed here from a trained :class:`AmplitudeQNN` or
:class:`AngleQNN` and checked against the project's own PyTorch statevector
simulator (``tests/test_hardware_export.py``). Agreement to ~1e-6 is a *third*
independent implementation check, after the dense-NumPy reference already used
in ``tests/test_quantum_correctness.py`` -- and this one is written against a
different framework's conventions, so it catches the class of error a
same-author reimplementation would not.

**Endianness.** The project simulator is big-endian: qubit 0 is the most
significant Kronecker factor, so basis index ``b`` has qubit ``q`` in bit
``n - 1 - q``. Qiskit is little-endian. Every conversion here is explicit;
:func:`statevector_to_project_order` is the single place the reordering happens.
"""

from __future__ import annotations

import numpy as np

try:  # Qiskit is optional: the rest of the project must import without it.
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation

    QISKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where qiskit is absent
    QISKIT_AVAILABLE = False
    QuantumCircuit = object  # type: ignore[assignment,misc,unused-ignore]


def _require_qiskit() -> None:
    if not QISKIT_AVAILABLE:
        raise ImportError(
            "qiskit is required for hardware export; install it with `pip install qiskit`"
        )


def statevector_to_project_order(amplitudes: np.ndarray, n_qubits: int) -> np.ndarray:
    """Reindex a Qiskit (little-endian) statevector into project (big-endian) order."""

    return np.asarray(amplitudes).reshape([2] * n_qubits).transpose().reshape(-1)


def _append_ansatz(circuit: QuantumCircuit, theta: np.ndarray, n_qubits: int) -> None:
    """Append the shared RY/RZ + CNOT-ring ansatz.

    ``theta`` has shape ``(n_layers, n_qubits, 2)``, matching the model
    parameter.

    Qubit indices are *not* remapped here. The endianness conversion is carried
    entirely by the bit-reversal applied to the state on the way in and out
    (:func:`statevector_to_project_order`), which already makes Qiskit qubit
    ``j`` correspond to project qubit ``j``. Remapping the indices as well
    would flip the convention twice and silently produce a different circuit --
    which is exactly the error this module's test caught.
    """

    n_layers = theta.shape[0]
    for layer in range(n_layers):
        for q in range(n_qubits):
            circuit.ry(float(theta[layer, q, 0]), q)
            circuit.rz(float(theta[layer, q, 1]), q)
        if n_qubits >= 2:
            # Ring: control q, target (q+1) mod n, applied for q = 0..n-1 in
            # that order (verified against the simulator's fused layer unitary).
            for q in range(n_qubits):
                circuit.cx(q, (q + 1) % n_qubits)


def amplitude_circuit(
    amplitudes: np.ndarray, theta: np.ndarray, n_qubits: int
) -> QuantumCircuit:
    """Circuit for one amplitude-encoded sample: state preparation then ansatz."""

    _require_qiskit()
    state = np.asarray(amplitudes, dtype=np.float64)
    state = state / np.linalg.norm(state)
    # Undo the big-endian convention so Qiskit prepares the same physical state.
    little_endian = state.reshape([2] * n_qubits).transpose().reshape(-1)

    circuit = QuantumCircuit(n_qubits)
    circuit.append(StatePreparation(little_endian), range(n_qubits))
    _append_ansatz(circuit, np.asarray(theta), n_qubits)
    return circuit


def angle_circuit(features: np.ndarray, theta: np.ndarray, n_qubits: int) -> QuantumCircuit:
    """Circuit for one angle-encoded sample: ``RY(x_q)`` per qubit then ansatz."""

    _require_qiskit()
    circuit = QuantumCircuit(n_qubits)
    for q, value in enumerate(np.asarray(features, dtype=np.float64)):
        circuit.ry(float(value), q)
    _append_ansatz(circuit, np.asarray(theta), n_qubits)
    return circuit


def z_expectations(circuit: QuantumCircuit, n_qubits: int) -> np.ndarray:
    """Exact per-qubit ``<Z>`` in *project* qubit order, via statevector simulation."""

    _require_qiskit()
    from qiskit.quantum_info import Statevector

    probabilities = np.abs(np.asarray(Statevector(circuit).data)) ** 2
    probabilities = statevector_to_project_order(probabilities, n_qubits)
    indices = np.arange(2**n_qubits)
    return np.array(
        [
            float(
                np.sum(
                    probabilities
                    * np.where((indices >> (n_qubits - 1 - q)) & 1, -1.0, 1.0)
                )
            )
            for q in range(n_qubits)
        ]
    )


def model_logit(model, expectations: np.ndarray) -> float:
    """Apply a trained model's linear readout to per-qubit Z expectations."""

    weights = model.readout_weights.detach().numpy()
    bias = model.readout_bias.detach().numpy()
    return float(np.asarray(expectations) @ weights + bias)
