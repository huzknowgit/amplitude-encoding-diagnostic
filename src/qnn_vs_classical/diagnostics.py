"""Pre-training encoding diagnostics for amplitude-encoding failure.

This module implements the pre-training diagnostic described in the paper. With
real amplitude encoding ``|psi(x)> = x / ||x||`` the density matrix
``rho(x) = |psi(x)><psi(x)|`` is invariant under sign flips, ``rho(x) = rho(-x)``,
because the global phase (here, a global sign) cancels in every measurement
probability. z-scored tabular datasets place the two class means roughly
antipodally (each standardized feature is centered, so a mean shift in raw space
becomes an approximately sign-flipped pair of class-mean vectors). Their encoded
class-mean states then collapse toward the *same* mixed state, the class-mean
trace distance ``T`` shrinks toward zero, and an even-quadratic readout of the
form ``<Z_q> = x^T A_q x`` (which satisfies ``f(x) = f(-x)`` exactly) cannot
separate the classes -- the QNN hits a loss barrier.

The diagnostic is the class-mean trace distance ``T``, computed *before* any
training, together with the cosine between the two raw class-mean vectors.

Honest note on the Helstrom ceiling: ``helstrom_ceiling(T) = 0.5 * (1 + T)`` is
the single-shot Helstrom bound on the probability of correctly discriminating
the two *class-mean mixture* states with an optimal projective measurement. It is
used here only as a cheap heuristic screen for whether the class-mean states are
distinguishable at all. It is NOT a rigorous accuracy bound for an
expectation-value classifier: the QNN reads out expectation values over many
shots of individual encoded samples, not a single-shot discrimination of the two
class-mean mixtures, so a real classifier can in principle exceed this number.
Treat it as a screen, not a guarantee.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

if TYPE_CHECKING:
    from .datasets.common import DatasetBundle

# Fixed CV configuration reproducing outputs/final_suite/mechanism_analysis.json.
_CV_FOLDS = 5
_CV_SEED = 0
_LOGREG_MAX_ITER = 5000


def class_mean_density(X: np.ndarray, y: np.ndarray, label: int) -> np.ndarray:
    """Mean class-conditional density matrix for one class.

    Returns the ``(D, D)`` real symmetric matrix that is the mean over the
    samples of class ``label`` of the outer product ``outer(x, x)``, where the
    rows ``x`` of ``X`` are assumed already unit-norm (amplitude-encoded). This
    equals the class-mean mixed state ``E[|psi(x)><psi(x)|]`` restricted to the
    real amplitudes.
    """

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    mask = y == label
    if not np.any(mask):
        raise ValueError(f"No samples found for class label {label!r}.")
    class_X = X[mask]
    # (1/n) * sum_i x_i x_i^T = (X^T X) / n.
    density = class_X.T @ class_X / class_X.shape[0]
    return 0.5 * (density + density.T)


def trace_distance(rho0: np.ndarray, rho1: np.ndarray) -> float:
    """Trace distance ``0.5 * sum |eigvals(rho0 - rho1)|`` between two states.

    Both arguments must be real symmetric (Hermitian) matrices of the same
    shape. For density matrices this is the standard quantum trace distance and
    lies in ``[0, 1]``.
    """

    delta = np.asarray(rho0, dtype=np.float64) - np.asarray(rho1, dtype=np.float64)
    delta = 0.5 * (delta + delta.T)
    eigenvalues = np.linalg.eigvalsh(delta)
    return float(0.5 * np.sum(np.abs(eigenvalues)))


def class_mean_trace_distance(X: np.ndarray, y: np.ndarray) -> float:
    """Trace distance between the two class-mean density matrices.

    ``y`` must be binary with labels in ``{0, 1}``. ``X`` rows are assumed
    unit-norm amplitude vectors.
    """

    rho0 = class_mean_density(X, y, 0)
    rho1 = class_mean_density(X, y, 1)
    return trace_distance(rho0, rho1)


def class_mean_cosine(X: np.ndarray, y: np.ndarray) -> float:
    """Cosine similarity between the two raw class-mean vectors of ``X``.

    ``y`` must be binary with labels in ``{0, 1}``. Antipodal class means give
    ``-1``; orthogonal class means give ``0``.
    """

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    mean0 = X[y == 0].mean(axis=0)
    mean1 = X[y == 1].mean(axis=0)
    norm0 = float(np.linalg.norm(mean0))
    norm1 = float(np.linalg.norm(mean1))
    if norm0 <= 1e-12 or norm1 <= 1e-12:
        raise ValueError("A class mean vector has (near) zero norm; cosine is undefined.")
    return float(np.dot(mean0, mean1) / (norm0 * norm1))


def helstrom_ceiling(T: float) -> float:
    """Single-shot Helstrom discrimination ceiling ``0.5 * (1 + T)``.

    Heuristic screen only (see module docstring): the maximum single-shot
    probability of correctly telling apart the two equally weighted class-mean
    mixture states. Not a rigorous bound for expectation-value classifiers.
    """

    return 0.5 * (1.0 + float(T))


def _even_quadratic_features(X: np.ndarray) -> np.ndarray:
    """Upper-triangle (incl. diagonal) outer-product features ``x x^T``.

    These span the even-quadratic function class ``f(x) = x^T A x`` that bounds
    the AmplitudeQNN readout ``<Z_q> = x^T A_q x``. Off-diagonal terms are
    scaled by ``sqrt(2)`` so the Euclidean geometry of the flattened features
    matches the Frobenius inner product of the symmetric matrices (this only
    rescales columns and does not change what the class is able to express, but
    keeps the representation isometric).
    """

    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    rows, cols = np.triu_indices(d)
    outer = X[:, rows] * X[:, cols]
    off_diagonal = rows != cols
    outer[:, off_diagonal] *= np.sqrt(2.0)
    return outer


def _logreg_cv_accuracy(features: np.ndarray, y: np.ndarray) -> float:
    """5-fold stratified CV accuracy of logistic regression on ``features``."""

    model = LogisticRegression(max_iter=_LOGREG_MAX_ITER)
    splitter = StratifiedKFold(n_splits=_CV_FOLDS, shuffle=True, random_state=_CV_SEED)
    scores = cross_val_score(model, features, y, cv=splitter, scoring="accuracy")
    return float(np.mean(scores))


def encoding_diagnostics(bundle: DatasetBundle) -> dict[str, float]:
    """Pre-training encoding diagnostics for a :class:`DatasetBundle`.

    Uses the amplitude-normalized training split (``bundle.X_train``,
    ``bundle.y_train``) and returns a JSON-serializable dict with keys:

    - ``cos_class_means``: cosine between the two raw class-mean vectors.
    - ``trace_distance``: class-mean trace distance ``T`` (the diagnostic).
    - ``helstrom_ceiling``: ``0.5 * (1 + T)`` heuristic screen (see docstring).
    - ``linear_logreg_cv_accuracy``: 5-fold CV logistic regression on the
      amplitude-encoded features (linear separability of the encoding).
    - ``even_quadratic_logreg_cv_accuracy``: 5-fold CV logistic regression on
      the upper-triangle outer-product features ``x x^T`` (the even-quadratic
      function class bounding the QNN readout).
    """

    X = np.asarray(bundle.X_train, dtype=np.float64)
    y = np.asarray(bundle.y_train)

    trace = class_mean_trace_distance(X, y)
    return {
        "cos_class_means": class_mean_cosine(X, y),
        "trace_distance": trace,
        "helstrom_ceiling": helstrom_ceiling(trace),
        "linear_logreg_cv_accuracy": _logreg_cv_accuracy(X, y),
        "even_quadratic_logreg_cv_accuracy": _logreg_cv_accuracy(
            _even_quadratic_features(X), y
        ),
    }
