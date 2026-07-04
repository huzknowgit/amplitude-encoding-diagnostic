"""Preprocessing remedies for the amplitude-encoding symmetry failure.

Amplitude encoding maps a real feature vector ``x`` to the quantum state
``x / ‖x‖``. Because real amplitude encoding is scale-invariant only up to a
positive factor, the vectors ``x`` and ``-x`` collapse onto the *same*
(antipodal) ray and therefore the same physical state up to global phase:
``(-x) / ‖-x‖ = -(x / ‖x‖)``, and a global sign is unobservable. When the raw
features are z-scored, the two class means become (approximately) antipodal,
i.e. ``mean(class 0) ≈ -mean(class 1)``. Under amplitude encoding the two
classes are then encoded onto opposite ends of the same ray and become
linearly inseparable in the natural encoded geometry.

This module provides two independent preprocessing remedies that break the
``x → -x`` symmetry before amplitude normalization:

1. :func:`append_bias_feature` appends a constant positive coordinate to every
   sample *before* padding and amplitude normalization. Two raw points that
   were antipodal (``y = -x``) are no longer antipodal after the bias column is
   appended, because both augmented vectors share the *same* positive last
   coordinate. Formally, ``[x, c]`` and ``[-x, c]`` cannot be antipodal for
   ``c != 0``: antipodality would require ``c = -c``. This raises the minimum
   pairwise cosine strictly above ``-1`` and pulls mirrored class means off the
   antipodal ray.

2. :class:`PositiveOrthantScaler` min-max scales every feature into a strictly
   positive interval ``[eps, 1]`` (fit on TRAIN data only). Once all train
   coordinates are strictly positive, every train sample lies in the positive
   orthant, so the cosine between any two train samples is strictly positive.
   In particular the cosine between the means of *any* binary split of the
   train set is strictly positive, so no z-scoring-induced antipodal pair of
   class means can arise.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def append_bias_feature(X: np.ndarray, value: float = 1.0) -> np.ndarray:
    """Append a constant bias column to ``X``, returning a new ``(n, d + 1)`` array.

    The bias column is added *before* padding and amplitude normalization. Its
    purpose is to break the ``x → -x`` symmetry of real amplitude encoding: for
    any two raw points ``x`` and ``y = -x`` (an antipodal pair), the augmented
    vectors ``[x, value]`` and ``[-x, value]`` share the same positive last
    coordinate and therefore cannot be antipodal for ``value != 0`` (that would
    require ``value = -value``). As a consequence, after row unit-normalization
    the minimum pairwise cosine is strictly greater than ``-1`` and mirrored
    class means are pulled off the antipodal ray.

    Parameters
    ----------
    X:
        Input array of shape ``(n_samples, n_features)``.
    value:
        Constant value for the appended column. Must be non-zero for the
        symmetry-breaking guarantee to hold. Defaults to ``1.0``.

    Returns
    -------
    numpy.ndarray
        A new array of shape ``(n_samples, n_features + 1)`` whose final column
        equals ``value``. The input ``X`` is never mutated.

    Raises
    ------
    ValueError
        If ``X`` is not two-dimensional, or if ``value`` is zero (which would
        not break the antipodal symmetry).
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"append_bias_feature expects a 2D array, got shape {X.shape}.")
    if value == 0.0:
        raise ValueError("Bias value must be non-zero to break the x -> -x symmetry.")

    n_samples = X.shape[0]
    bias = np.full((n_samples, 1), value, dtype=np.float32)
    return np.concatenate([X, bias], axis=1)


class PositiveOrthantScaler:
    """Min-max scaler that maps every feature into a strictly positive range.

    Unlike a z-scoring / standardization step (which centres features at zero
    and can drive the two class means to be antipodal), this scaler maps each
    feature independently into ``[feature_range[0], feature_range[1]]`` with a
    strictly positive lower bound. After fitting on TRAIN data, every train
    coordinate is strictly positive, hence every train sample lies in the
    positive orthant. The cosine between any two positive-orthant vectors is
    strictly positive, so the cosine between the means of *any* binary split of
    the train set is strictly positive too: no antipodal class-mean pair can
    arise.

    The min/max statistics are learned from TRAIN data only (in :meth:`fit`).
    Test-set values that fall outside the train ``[min, max]`` range are *not*
    clipped: clipping would introduce a data-dependent nonlinearity (a leak of
    train extrema into the test representation) that could confound the
    experiment. The guarantee we require holds regardless — it is a property of
    the TRAIN class means, which are what the antipodal failure concerns. Test
    points may therefore fall slightly outside ``feature_range``; this is
    intentional and harmless for the symmetry-breaking argument.
    """

    def __init__(self, feature_range: tuple[float, float] = (0.05, 1.0)) -> None:
        low, high = feature_range
        if not low > 0.0:
            raise ValueError(f"feature_range lower bound must be positive, got {low}.")
        if not high > low:
            raise ValueError(f"feature_range must be increasing, got {feature_range}.")
        self.feature_range: tuple[float, float] = (float(low), float(high))
        self.data_min_: NDArray[np.float64] | None = None
        self.data_max_: NDArray[np.float64] | None = None

    def fit(self, X: np.ndarray) -> PositiveOrthantScaler:
        """Learn per-feature min/max statistics from TRAIN data ``X``."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"PositiveOrthantScaler expects a 2D array, got shape {arr.shape}.")
        self.data_min_ = arr.min(axis=0)
        self.data_max_ = arr.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map ``X`` into the positive range using the fitted TRAIN statistics.

        Constant features (``max == min`` in the train data) are mapped to the
        midpoint of ``feature_range`` rather than producing NaN from a divide by
        zero. Test values outside the train range are not clipped (see the class
        docstring for the rationale).
        """
        if self.data_min_ is None or self.data_max_ is None:
            raise ValueError("PositiveOrthantScaler must be fit before calling transform.")

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"PositiveOrthantScaler expects a 2D array, got shape {arr.shape}.")
        if arr.shape[1] != self.data_min_.shape[0]:
            raise ValueError(
                f"Expected {self.data_min_.shape[0]} features, got {arr.shape[1]}."
            )

        low, high = self.feature_range
        span = self.data_max_ - self.data_min_
        constant = span == 0.0
        safe_span = np.where(constant, 1.0, span)

        unit = (arr - self.data_min_) / safe_span
        scaled = low + unit * (high - low)
        # Constant train features carry no information; place them at the
        # midpoint of the (positive) range instead of emitting NaN.
        midpoint = low + 0.5 * (high - low)
        scaled = np.where(constant, midpoint, scaled)
        return scaled.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Convenience wrapper: :meth:`fit` on ``X`` then :meth:`transform` it."""
        return self.fit(X).transform(X)
