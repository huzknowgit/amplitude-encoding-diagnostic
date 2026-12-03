"""Shot-based readout for the hardware arm -- everything that must be *correct*.

:mod:`hardware_export` builds the circuits and reads them out *exactly*, via a
statevector. A device returns bitstrings instead, so the logit has to be
reconstructed from counts. That reconstruction is the only genuinely new
scientific logic in the hardware arm, and it is isolated here, away from the
IBM Runtime call sites, so it can be tested offline against the verified
simulator (``tests/test_hardware_run.py``). There is no second chance with a
10-minute QPU budget: the rule is that nothing which can be checked locally is
allowed to be checked for the first time on the device.

**Bit ordering -- the one thing most likely to be silently wrong.**
Three conventions meet here and only the middle one is a no-op:

1. The project simulator is big-endian: qubit ``q`` sits in bit
   ``n - 1 - q`` of the basis index (see ``models._z_diagonals``).
2. Qiskit qubit ``j`` *is* project qubit ``j``. ``hardware_export`` carries the
   endianness entirely in the state it prepares, deliberately not by remapping
   indices -- remapping as well flips the convention twice, which is the bug
   its test caught.
3. A Qiskit counts key is a string whose **leftmost character is the highest
   classical bit**. With ``measure_all()`` mapping qubit ``i`` to clbit ``i``,
   project qubit ``q`` is therefore character ``n - 1 - q`` of the key.

:func:`expectations_from_counts` is the single place (3) is applied, and
``test_hardware_run.py`` pins it against ``hardware_export.z_expectations`` to
1e-12 on exact probabilities, so an ordering error cannot survive the test.
"""

from __future__ import annotations

import numpy as np


def expectations_from_counts(counts: dict[str, int], n_qubits: int) -> np.ndarray:
    """Per-qubit ``<Z>`` in *project* qubit order, estimated from measured counts.

    Args:
        counts: measured bitstring -> occurrences, as returned by Qiskit. Keys
            may contain spaces (Qiskit separates multiple classical registers);
            they are stripped.
        n_qubits: register width. Keys must be exactly this long after stripping.

    Returns:
        Array of shape ``(n_qubits,)`` holding ``<Z_q>`` for project qubit ``q``.

    Raises:
        ValueError: on empty counts or a key whose width does not match. Both
            are silent-corruption risks rather than crashes if left unchecked,
            so they are hard errors.
    """

    total = 0
    accumulator = np.zeros(n_qubits, dtype=np.float64)
    for key, count in counts.items():
        bits = key.replace(" ", "")
        if len(bits) != n_qubits:
            raise ValueError(
                f"counts key {key!r} has {len(bits)} bits, expected {n_qubits}"
            )
        for q in range(n_qubits):
            # Leftmost character is the highest clbit, so project qubit q is at
            # index n - 1 - q. See the module docstring.
            accumulator[q] += count if bits[n_qubits - 1 - q] == "0" else -count
        total += count
    if total == 0:
        raise ValueError("empty counts: cannot estimate expectations")
    return accumulator / total


def logits_from_counts(model, counts_list, n_qubits: int) -> np.ndarray:
    """Apply the trained linear readout to a list of per-circuit counts."""

    from .hardware_export import model_logit

    return np.array(
        [
            model_logit(model, expectations_from_counts(counts, n_qubits))
            for counts in counts_list
        ]
    )


def counts_from_pub(pub_result) -> dict[str, int]:
    """Extract counts from a SamplerV2 pub result, across API shapes.

    ``measure_all`` names the classical register ``meas``, but the accessor has
    moved between qiskit-ibm-runtime versions, so this tries the documented name
    and then falls back to whichever field of the data bin carries counts. Kept
    here rather than in the runner script so it can be tested against real
    ``DataBin``/``BitArray`` objects without an IBM account.
    """

    data = pub_result.data
    if hasattr(data, "meas"):
        return data.meas.get_counts()
    for name in ("c", "cr", "c0"):
        if hasattr(data, name):
            return getattr(data, name).get_counts()
    try:
        for _, value in data.items():
            if hasattr(value, "get_counts"):
                return value.get_counts()
    except (AttributeError, TypeError):
        pass
    raise RuntimeError(
        f"could not find a counts field on the result data bin: {dir(data)}"
    )


def stratified_subsample(
    y: np.ndarray, max_samples: int, seed: int = 0
) -> np.ndarray:
    """Indices of a class-balanced subsample, deterministic for a given seed.

    Balanced accuracy is undefined if a class vanishes, and a minority class of
    5% could easily vanish under a naive random draw of 150 from 2000. So the
    per-class share is allocated proportionally, then floored at one sample and
    at least two per class where the data allow it.

    Returns every index (sorted) when ``max_samples`` is at least ``len(y)``.
    """

    y = np.asarray(y)
    n = len(y)
    if max_samples >= n:
        return np.arange(n)
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2 to keep both classes")

    rng = np.random.default_rng(seed)
    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("subsampling needs at least two classes present")

    # Proportional allocation, with a floor of 2 per class so neither class can
    # be represented by a single point (which makes its recall 0 or 1).
    quota = np.maximum(2, np.floor(max_samples * class_counts / n).astype(int))
    quota = np.minimum(quota, class_counts)

    # Proportional allocation plus a floor can overshoot; trim from the largest
    # classes first, never below the floor.
    while quota.sum() > max_samples:
        order = np.argsort(-quota)
        for idx in order:
            if quota[idx] > 2:
                quota[idx] -= 1
                break
        else:
            break  # every class is already at the floor

    picked: list[np.ndarray] = []
    for cls, take in zip(classes, quota, strict=True):
        members = np.flatnonzero(y == cls)
        picked.append(rng.choice(members, size=int(take), replace=False))
    return np.sort(np.concatenate(picked))


def sample_counts(
    probabilities: np.ndarray, shots: int, n_qubits: int, seed: int = 0
) -> dict[str, int]:
    """Draw counts from an exact outcome distribution, in Qiskit key format.

    Used by the offline dry run so the full pipeline -- including
    :func:`expectations_from_counts` -- is exercised end to end without a
    device. ``probabilities`` is indexed in *project* (big-endian) order.
    """

    rng = np.random.default_rng(seed)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 0.0, None)
    probabilities = probabilities / probabilities.sum()
    draws = rng.multinomial(shots, probabilities)

    counts: dict[str, int] = {}
    for index, count in enumerate(draws):
        if count:
            # Project basis index -> bitstring with qubit 0 leftmost, then
            # reverse so the key is in Qiskit's highest-clbit-first order.
            project_bits = format(index, f"0{n_qubits}b")
            counts[project_bits[::-1]] = int(count)
    return counts
