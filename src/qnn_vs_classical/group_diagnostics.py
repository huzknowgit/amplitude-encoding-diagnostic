"""Encoding-generic (group-indexed) pre-training diagnostics -- A2 Phase 3.

The companion study (A1) defines its diagnostic for one encoding only. Amplitude
encoding sends ``x`` to ``rho(x) = psi psi^T`` with ``psi = x / ||x||``, which is
invariant under the sign flip ``x -> -x``; the diagnostic is the trace distance
``T`` between the two class-mean densities, and the cosine between the raw class
means is its cheap surrogate. Both objects are written in terms of the *input*
vectors, so neither transfers to another encoding as stated.

This module restates the diagnostic in a form that does transfer. For an
encoding ``E : X -> states`` define the class-mean states

    rho_c(E) = E_{x ~ P_c} [ rho_E(x)],     c in {0, 1}

and the **encoding-indexed diagnostic**

    T_E = (1/2) || rho_0(E) - rho_1(E) ||_1 .

Two facts make this the right general object.

*It is exactly A1's quantity for amplitude encoding.* ``rho_E(x) = x x^T`` on
unit-norm rows, so ``rho_c`` is the second-moment matrix of class ``c`` and
``T_E`` coincides with :func:`~qnn_vs_classical.diagnostics.class_mean_trace_distance`
to machine precision. :func:`verify_amplitude_reduction` checks this on data;
A1's 15-dataset evidence therefore reads as the ``G = Z_2`` special case of the
present instrument rather than as separate work.

*It is automatically invariant under whatever group the encoding quotients out.*
``T_E`` is a functional of ``rho_E`` alone, so if ``g`` satisfies
``rho_E(g . x) = rho_E(x)`` then relabelling the data by ``g`` leaves ``T_E``
unchanged -- no group needs to be supplied by hand. The group is a *property of
the encoding*, recovered rather than assumed:

- amplitude: ``G = {+1, -1}`` acting by ``x -> -x`` (global sign is a global
  phase), extended by positive rescaling, which normalization removes.
- angle (``RY(x_j)`` per feature): ``G = (2 pi Z)^d`` acting by per-feature
  shifts. A single ``x_j -> x_j + 2 pi`` negates both amplitudes of qubit ``j``,
  a global phase on the product state, so ``rho`` is unchanged. Critically the
  group contains **no reflection through the origin**: ``x -> -x`` maps
  ``sin(x_j / 2) -> -sin(x_j / 2)`` on each qubit independently, which is not a
  global phase for ``d >= 2``.

That structural difference -- one group identifies antipodal points, the other
does not -- is what the Phase 2 dissociation measures empirically, and it is the
mechanism the design principle in :func:`invariance_collision` formalizes.

The companion "ceiling" probe generalizes the same way. A variational model
reading per-qubit ``Z`` expectations computes ``<Z_q> = psi^T A_q psi``, linear
in ``rho_E(x)``, so the achievable function class is the span of linear
functionals of ``rho_E`` -- with the quadratic kernel ``k(x, x') = <psi, psi'>^2``
as its RKHS (the class Zajac's Theorem 4.1 identifies for amplitude encoding).
:func:`invariant_probe_accuracy` fits that class directly for any encoding; for
amplitude it reproduces A1's even-quadratic probe.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from .diagnostics import trace_distance

# Matches the companion study's probe configuration so numbers are comparable.
_CV_FOLDS = 5
_CV_SEED = 0
# Regularization grid for the ceiling probe (see the split-probe docstring).
_PROBE_C_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)


# --------------------------------------------------------------------------
# Encodings: x (n, d) -> state amplitudes (n, D), rows unit-norm and real.
# --------------------------------------------------------------------------


def amplitude_states(X: np.ndarray) -> np.ndarray:
    """Real amplitude encoding: zero-pad to a power of two and unit-normalize."""

    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    width = 1 << (d - 1).bit_length()
    if width != d:
        X = np.hstack([X, np.zeros((X.shape[0], width - d))])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm row after padding; amplitude state undefined")
    return X / norms


def angle_states(X: np.ndarray) -> np.ndarray:
    """Angle encoding: ``tensor_j (cos(x_j / 2) |0> + sin(x_j / 2) |1>)``.

    Matches :class:`~qnn_vs_classical.models_angle.AngleQNN`'s state
    preparation (``RY(x_j)`` on qubit ``j`` of ``|0...0>``). The returned array
    has ``2 ** d`` columns, so this is intended for the reduced-width feature
    matrices used by the Phase 2b arm (``d = 8`` gives 256 columns).
    """

    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if d > 14:
        raise ValueError(f"angle state has 2**{d} amplitudes; too wide to materialize")
    state = np.ones((n, 1))
    for j in range(d):
        qubit = np.stack([np.cos(X[:, j] / 2.0), np.sin(X[:, j] / 2.0)], axis=1)
        # Kronecker product along the batch: (n, D) x (n, 2) -> (n, 2D).
        state = (state[:, :, None] * qubit[:, None, :]).reshape(n, -1)
    return state


ENCODINGS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "amplitude": amplitude_states,
    "angle": angle_states,
}


# --------------------------------------------------------------------------
# Group actions the encodings quotient out (used to *verify* invariance).
# --------------------------------------------------------------------------


def amplitude_group_action(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random element of ``G_amplitude``: per-sample sign flip and rescaling."""

    signs = rng.choice([-1.0, 1.0], size=(X.shape[0], 1))
    scales = rng.uniform(0.25, 4.0, size=(X.shape[0], 1))
    return X * signs * scales


def angle_group_action(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random element of ``G_angle``: per-sample, per-feature ``2 pi`` shifts."""

    shifts = rng.integers(-3, 4, size=X.shape).astype(np.float64)
    return X + 2.0 * np.pi * shifts


def sign_flip_action(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per-sample sign flip -- in ``G_amplitude`` but *not* in ``G_angle``."""

    return X * rng.choice([-1.0, 1.0], size=(X.shape[0], 1))


GROUP_ACTIONS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "amplitude": amplitude_group_action,
    "angle": angle_group_action,
}


# --------------------------------------------------------------------------
# The diagnostic.
# --------------------------------------------------------------------------


def class_mean_state(states: np.ndarray, y: np.ndarray, label: int) -> np.ndarray:
    """Class-mean density ``E[psi psi^T]`` from encoded rows."""

    y = np.asarray(y)
    mask = y == label
    if not np.any(mask):
        raise ValueError(f"no samples for class {label!r}")
    block = states[mask]
    density = block.T @ block / block.shape[0]
    return 0.5 * (density + density.T)


def encoded_trace_distance(X: np.ndarray, y: np.ndarray, encoding: str) -> float:
    """``T_E``: trace distance between the two class-mean encoded states."""

    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}")
    states = ENCODINGS[encoding](X)
    return trace_distance(
        class_mean_state(states, y, 0), class_mean_state(states, y, 1)
    )


def invariant_probe_accuracy(X: np.ndarray, y: np.ndarray, encoding: str) -> float:
    """Ceiling probe: best classifier linear in ``rho_E(x)``.

    Fitted as a hard-margin-free SVM on the precomputed quadratic kernel
    ``k(x, x') = <psi(x), psi(x')> ** 2``, whose RKHS is exactly the span of
    ``psi^T A psi`` over symmetric ``A`` -- the function class a variational
    model reading ``Z`` expectations off ``rho_E`` can express. Reported as
    5-fold stratified CV accuracy, matching the companion study's probe.
    """

    y = np.asarray(y)
    states = ENCODINGS[encoding](X)
    gram = (states @ states.T) ** 2
    model = SVC(kernel="precomputed")
    splitter = StratifiedKFold(n_splits=_CV_FOLDS, shuffle=True, random_state=_CV_SEED)
    scores = cross_val_score(model, gram, y, cv=splitter, scoring="accuracy")
    return float(np.mean(scores))


def invariant_probe_split_balanced_accuracy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoding: str,
) -> float:
    """Ceiling probe under the *trained models'* protocol.

    :func:`invariant_probe_accuracy` reports 5-fold CV accuracy on the training
    split for continuity with the companion study, but the trained QNNs are
    scored as balanced accuracy on the held-out split. Comparing the two
    directly would mix metrics and splits. This fits the same quadratic-kernel
    class on the training split and scores balanced accuracy on the test split,
    making "does the trained model sit at its encoding's ceiling?" a fair
    question.

    A ceiling must be the *best* member of the function class, so the
    regularization strength is selected on the training split (default ``C``
    underfits badly here -- on three datasets it returns chance while the
    trained QNN beats it, which would be an artifact of the probe, not a real
    violation). The test split is used only for the final score.
    """

    from sklearn.metrics import balanced_accuracy_score

    embed = ENCODINGS[encoding]
    train_states, test_states = embed(X_train), embed(X_test)
    gram_train = (train_states @ train_states.T) ** 2
    gram_test = (test_states @ train_states.T) ** 2
    y_train = np.asarray(y_train)

    splitter = StratifiedKFold(n_splits=_CV_FOLDS, shuffle=True, random_state=_CV_SEED)
    best_c, best_score = 1.0, -np.inf
    for c in _PROBE_C_GRID:
        score = float(
            np.mean(
                cross_val_score(
                    SVC(kernel="precomputed", C=c),
                    gram_train,
                    y_train,
                    cv=splitter,
                    scoring="balanced_accuracy",
                )
            )
        )
        if score > best_score:
            best_c, best_score = c, score

    model = SVC(kernel="precomputed", C=best_c)
    model.fit(gram_train, y_train)
    return float(balanced_accuracy_score(y_test, model.predict(gram_test)))


# --------------------------------------------------------------------------
# Verification: the reduction, and the invariance that defines each group.
# --------------------------------------------------------------------------


def verify_amplitude_reduction(X: np.ndarray, y: np.ndarray) -> float:
    """Absolute difference between ``T_amplitude`` and A1's ``T``.

    A1 computes ``T`` on already-normalized rows; this recomputes it through
    the encoding-generic path. The two must agree to machine precision, which
    is what licenses reading A1's results as the ``G = Z_2`` case.
    """

    from .diagnostics import class_mean_trace_distance

    reference = class_mean_trace_distance(amplitude_states(X), y)
    return abs(encoded_trace_distance(X, y, "amplitude") - reference)


def invariance_report(
    X: np.ndarray, y: np.ndarray, encoding: str, seed: int = 0
) -> dict[str, float]:
    """How ``T_E`` responds to each group action -- recovers ``G_E`` from data.

    Returns the baseline ``T_E`` plus the shift induced by (a) the encoding's
    own group and (b) the sign flip. The signature that separates the two
    encodings is ``delta_sign_flip``: zero for amplitude (the flip is in its
    group) and non-zero for angle (it is not).
    """

    rng = np.random.default_rng(seed)
    baseline = encoded_trace_distance(X, y, encoding)
    own = encoded_trace_distance(GROUP_ACTIONS[encoding](X, rng), y, encoding)
    flipped = encoded_trace_distance(sign_flip_action(X, rng), y, encoding)
    return {
        "T": baseline,
        "T_own_group": own,
        "delta_own_group": abs(own - baseline),
        "T_sign_flip": flipped,
        "delta_sign_flip": abs(flipped - baseline),
    }


def invariance_collision(X: np.ndarray, y: np.ndarray) -> float:
    """Degree to which ``G_amplitude`` collides with the label structure.

    The design principle is that an encoding is lossless on a task when its
    invariance group acts trivially on the label-relevant structure, and lossy
    to the extent that a group element maps one class onto the other. For
    ``G = Z_2`` the relevant element is ``x -> -x``, so the collision is
    measured by how well ``-mu_1`` aligns with ``mu_0``: exactly the negative
    class-mean cosine A1 uses. Returned in ``[0, 1]``, with 1 meaning the
    classes are exchanged by the group element (maximal loss).
    """

    from .diagnostics import class_mean_cosine

    return float(max(0.0, -class_mean_cosine(amplitude_states(X), y)))
