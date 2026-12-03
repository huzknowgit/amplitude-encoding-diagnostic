"""The hardware arm's shot-based readout, checked offline against the simulator.

The QPU budget is ten minutes and is not refundable, so every claim the runner
depends on is pinned here first. Two things are being defended:

* **bit ordering** -- three conventions meet in ``expectations_from_counts``
  (see its module docstring) and getting it wrong produces plausible-looking
  numbers rather than a crash. ``test_single_basis_state_ordering`` pins it
  exactly, per basis state, against the simulator's own ``z_diagonals``;
* **the end-to-end path** -- counts to logits to balanced accuracy must
  reproduce the statevector model as shots grow.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from qnn_vs_classical.models import AmplitudeQNN, _z_diagonals
from qnn_vs_classical.models_angle import AngleQNN

qiskit = pytest.importorskip("qiskit")

from qnn_vs_classical.hardware_export import (  # noqa: E402
    amplitude_circuit,
    angle_circuit,
    model_logit,
    statevector_to_project_order,
    z_expectations,
)
from qnn_vs_classical.hardware_run import (  # noqa: E402
    counts_from_pub,
    expectations_from_counts,
    logits_from_counts,
    sample_counts,
    stratified_subsample,
)


def _project_probabilities(circuit, n_qubits: int) -> np.ndarray:
    from qiskit.quantum_info import Statevector

    probabilities = np.abs(np.asarray(Statevector(circuit).data)) ** 2
    return statevector_to_project_order(probabilities, n_qubits)


def _near_exact_counts(probabilities: np.ndarray, n_qubits: int, scale: int = 10**7):
    """Counts proportional to an exact distribution: deterministic, ~1e-7 error.

    Sampling would force a loose statistical tolerance; this keeps the ordering
    assertions tight enough that only a real convention error can fail them.
    """

    counts: dict[str, int] = {}
    for index, probability in enumerate(probabilities):
        count = int(round(float(probability) * scale))
        if count:
            counts[format(index, f"0{n_qubits}b")[::-1]] = count
    return counts


# --------------------------------------------------------------------------
# Bit ordering
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5])
def test_single_basis_state_ordering(n_qubits):
    """One basis state at a time: Z per qubit must match the simulator exactly.

    This is the decisive ordering test. If Qiskit's key convention were read
    backwards, every qubit's sign would flip for asymmetric states and this
    would fail for n >= 2 -- including the reversal-symmetric small cases that
    let the original endianness bug through at n = 1 and n = 2.
    """

    diagonals = _z_diagonals(n_qubits).numpy()  # (n_qubits, 2**n) in project order
    for index in range(2**n_qubits):
        qiskit_key = format(index, f"0{n_qubits}b")[::-1]
        measured = expectations_from_counts({qiskit_key: 1}, n_qubits)
        expected = diagonals[:, index]
        assert measured == pytest.approx(expected, abs=0.0)


def test_ordering_is_not_symmetric_under_reversal():
    """Guard the guard: the n=3 fixture must actually distinguish the two
    conventions, so a passing suite means something."""

    n_qubits = 3
    index = 0b001  # asymmetric under bit reversal
    key = format(index, f"0{n_qubits}b")[::-1]
    correct = expectations_from_counts({key: 1}, n_qubits)
    reversed_key = expectations_from_counts({key[::-1]: 1}, n_qubits)
    assert not np.allclose(correct, reversed_key)


def test_rejects_wrong_width_key():
    with pytest.raises(ValueError, match="expected 3"):
        expectations_from_counts({"01": 5}, 3)


def test_rejects_empty_counts():
    with pytest.raises(ValueError, match="empty counts"):
        expectations_from_counts({}, 3)


# --------------------------------------------------------------------------
# Agreement with the verified simulator
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits,n_layers", [(2, 2), (3, 3), (4, 2)])
def test_counts_readout_matches_exact_amplitude(n_qubits, n_layers):
    torch.manual_seed(n_qubits * 10 + n_layers)
    model = AmplitudeQNN(n_qubits=n_qubits, n_layers=n_layers)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 2**n_qubits))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    theta = model.theta.detach().numpy()

    with torch.no_grad():
        reference = model(torch.as_tensor(x, dtype=torch.float32)).numpy()

    for row, expected in zip(x, reference, strict=True):
        circuit = amplitude_circuit(row, theta, n_qubits)
        probabilities = _project_probabilities(circuit, n_qubits)

        exact = z_expectations(circuit, n_qubits)
        from_counts = expectations_from_counts(
            _near_exact_counts(probabilities, n_qubits), n_qubits
        )
        assert from_counts == pytest.approx(exact, abs=1e-5)
        assert model_logit(model, from_counts) == pytest.approx(float(expected), abs=1e-4)


@pytest.mark.parametrize("n_features,n_layers", [(3, 2), (4, 3)])
def test_counts_readout_matches_exact_angle(n_features, n_layers):
    torch.manual_seed(n_features * 7 + n_layers)
    model = AngleQNN(n_features=n_features, n_layers=n_layers)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, n_features))
    theta = model.theta.detach().numpy()

    with torch.no_grad():
        reference = model(torch.as_tensor(x, dtype=torch.float32)).numpy()

    for row, expected in zip(x, reference, strict=True):
        circuit = angle_circuit(row, theta, n_features)
        probabilities = _project_probabilities(circuit, n_features)
        from_counts = expectations_from_counts(
            _near_exact_counts(probabilities, n_features), n_features
        )
        assert model_logit(model, from_counts) == pytest.approx(float(expected), abs=1e-4)


def test_sampled_counts_converge_to_exact():
    """The dry-run sampler must be unbiased: error shrinks as 1/sqrt(shots)."""

    n_qubits = 3
    torch.manual_seed(4)
    model = AmplitudeQNN(n_qubits=n_qubits, n_layers=3)
    rng = np.random.default_rng(2)
    x = rng.normal(size=2**n_qubits)
    x /= np.linalg.norm(x)
    circuit = amplitude_circuit(x, model.theta.detach().numpy(), n_qubits)
    probabilities = _project_probabilities(circuit, n_qubits)
    exact = z_expectations(circuit, n_qubits)

    errors = []
    for shots in (1024, 65536):
        counts = sample_counts(probabilities, shots, n_qubits, seed=0)
        assert sum(counts.values()) == shots
        errors.append(
            float(np.max(np.abs(expectations_from_counts(counts, n_qubits) - exact)))
        )
    assert errors[0] < 0.15
    assert errors[1] < errors[0]
    assert errors[1] < 0.02


def test_logits_from_counts_batches():
    n_qubits = 2
    torch.manual_seed(9)
    model = AmplitudeQNN(n_qubits=n_qubits, n_layers=2)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 2**n_qubits))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    theta = model.theta.detach().numpy()

    counts_list = [
        _near_exact_counts(
            _project_probabilities(amplitude_circuit(row, theta, n_qubits), n_qubits),
            n_qubits,
        )
        for row in x
    ]
    with torch.no_grad():
        reference = model(torch.as_tensor(x, dtype=torch.float32)).numpy()
    assert logits_from_counts(model, counts_list, n_qubits) == pytest.approx(
        reference, abs=1e-4
    )


# --------------------------------------------------------------------------
# Result parsing -- the device's return shape, without a device
# --------------------------------------------------------------------------


def _pub(**fields):
    """A stand-in for a SamplerV2 pub result carrying a real DataBin."""

    from qiskit.primitives.containers import DataBin

    class _PubResult:
        def __init__(self, data):
            self.data = data

    return _PubResult(DataBin(**fields))


def _bit_array(samples, num_bits):
    from qiskit.primitives.containers import BitArray

    return BitArray.from_samples(samples, num_bits=num_bits)


@pytest.mark.parametrize("register", ["meas", "c", "some_unexpected_name"])
def test_counts_from_pub_finds_the_register(register):
    """measure_all names it 'meas', but the fallback must cope with any name.

    Uses genuine DataBin/BitArray objects, so this covers the real return shape
    even though no account is available to run a job.
    """

    array = _bit_array(["001", "001", "010", "111"], 3)
    counts = counts_from_pub(_pub(**{register: array}))
    assert counts == {"001": 2, "010": 1, "111": 1}


def test_counts_from_pub_round_trips_to_expectations():
    """End to end: a device-shaped result must yield the hand-computed Z values."""

    array = _bit_array(["001", "001", "010", "111"], 3)
    counts = counts_from_pub(_pub(meas=array))
    # Qiskit keys are highest-clbit-first, so project qubit q is char 2 - q:
    #   q0 -> '1','1','0','1' -> (-1-1+1-1)/4 = -0.5
    #   q1 -> '0','0','1','1' -> (+1+1-1-1)/4 =  0.0
    #   q2 -> '0','0','0','1' -> (+1+1+1-1)/4 = +0.5
    assert expectations_from_counts(counts, 3) == pytest.approx([-0.5, 0.0, 0.5])


def test_counts_from_pub_raises_when_absent():
    with pytest.raises(RuntimeError, match="could not find a counts field"):
        counts_from_pub(_pub(nothing_useful=np.zeros(3)))


# --------------------------------------------------------------------------
# Subsampling
# --------------------------------------------------------------------------


def test_subsample_keeps_both_classes_on_severe_imbalance():
    y = np.array([0] * 950 + [1] * 50)
    idx = stratified_subsample(y, 60, seed=0)
    assert len(idx) <= 60
    assert set(np.unique(y[idx])) == {0, 1}
    assert (y[idx] == 1).sum() >= 2


def test_subsample_is_deterministic_and_sorted():
    y = np.array([0] * 100 + [1] * 100)
    first = stratified_subsample(y, 40, seed=7)
    second = stratified_subsample(y, 40, seed=7)
    assert np.array_equal(first, second)
    assert np.array_equal(first, np.sort(first))
    assert len(np.unique(first)) == len(first)


def test_subsample_returns_everything_when_budget_exceeds_n():
    y = np.array([0, 1, 0, 1])
    assert np.array_equal(stratified_subsample(y, 10), np.arange(4))


def test_subsample_roughly_proportional():
    y = np.array([0] * 800 + [1] * 200)
    idx = stratified_subsample(y, 100, seed=1)
    minority = (y[idx] == 1).sum()
    assert 15 <= minority <= 25


def test_subsample_rejects_degenerate_budget():
    with pytest.raises(ValueError):
        stratified_subsample(np.array([0, 1, 0, 1]), 1)
