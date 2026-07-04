"""Synthetic spherical-cap dataset with a controllable class-angle.

This dataset family is the headline experiment for the amplitude-encoding
failure diagnostic. Two classes are drawn from spherical caps on the unit
sphere in ``d = 16`` (4 qubits; the power-of-two padding step in
``make_dataset_bundle`` is a no-op at 16). The class-mean directions are

    n0 = e1,
    n1 = cos(theta) * e1 + sin(theta) * e2,

so their cosine is exactly ``cos_theta``. Sweeping ``cos_theta`` from -1
(antipodal) to +0.5 controls how separable the classes are for an
amplitude-encoding QNN: at ``cos_theta = -1`` the class means are antipodal,
so the encoded density matrices satisfy ``rho(x) = rho(-x)`` and the amplitude
QNN cannot distinguish the classes, while a classical model reads the raw sign
and stays accurate. As ``cos_theta`` rises the QNN recovers.

Samples are generated as ``x = n_c + noise * g`` with ``g ~ N(0, I_16)``, then
renormalized to unit length. Because the samples are already unit-norm, the
amplitude-normalization step in ``make_dataset_bundle`` is (up to float error)
a no-op, so the encoded class means recover ``n0`` / ``n1`` and their empirical
cosine tracks ``cos_theta``. No StandardScaler is applied
(``standardize=False``): standardizing would distort the geometry that the
sweep is designed to probe.
"""

from __future__ import annotations

import numpy as np

from .common import DatasetBundle, make_dataset_bundle


def _class_direction(cos_theta: float, n_features: int) -> np.ndarray:
    """Return the unit direction for class 1 given the target class-mean cosine."""

    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
    direction = np.zeros(n_features, dtype=np.float64)
    direction[0] = cos_theta
    direction[1] = sin_theta
    return direction


def _sample_cap(
    center: np.ndarray,
    n_samples: int,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw unit vectors from an isotropic-noise spherical cap around ``center``."""

    n_features = center.shape[0]
    points = center[None, :] + noise * rng.standard_normal((n_samples, n_features))
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    # Guard against a (vanishingly unlikely) zero-norm draw before normalizing.
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return (points / norms).astype(np.float64)


def load_dataset(
    cos_theta: float = -1.0,
    n_samples: int = 600,
    n_features: int = 16,
    noise: float = 0.18,
    test_size: float = 0.25,
    split_seed: int = 2027,
    data_seed: int = 7,
    **_: object,
) -> DatasetBundle:
    """Build the synthetic spherical-cap bundle for a given class-mean cosine.

    Args:
        cos_theta: Target cosine between the two class-mean directions in
            ``[-1, 1]``. Controls amplitude-encoding separability.
        n_samples: Total number of samples (balanced across the two classes).
        n_features: Ambient dimension; must be a power of two (default 16 = 4
            qubits) so amplitude encoding needs no padding.
        noise: Isotropic Gaussian noise scale added before renormalization
            (~10 degrees angular cap width at 0.18).
        test_size: Fraction held out for the test split.
        split_seed: Seed for the stratified train/test split.
        data_seed: Seed for the sample generator.
    """

    if n_features < 2:
        raise ValueError("n_features must be at least 2 to place two class directions.")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2 for a balanced binary task.")

    rng = np.random.default_rng(data_seed)

    n_class1 = n_samples // 2
    n_class0 = n_samples - n_class1

    center0 = np.zeros(n_features, dtype=np.float64)
    center0[0] = 1.0
    center1 = _class_direction(cos_theta, n_features)

    x0 = _sample_cap(center0, n_class0, noise, rng)
    x1 = _sample_cap(center1, n_class1, noise, rng)

    raw_X = np.concatenate([x0, x1], axis=0).astype(np.float32)
    labels = np.concatenate(
        [np.zeros(n_class0, dtype=np.int64), np.ones(n_class1, dtype=np.int64)]
    )

    dataset_name = f"synthetic_cos{cos_theta:+.2f}"
    display_name = f"Synthetic (cos theta = {cos_theta:+.2f})"

    return make_dataset_bundle(
        raw_X=raw_X,
        labels=labels,
        classes=(0, 1),
        dataset_name=dataset_name,
        display_name=display_name,
        source="qnn_vs_classical.datasets.synthetic",
        test_size=test_size,
        split_seed=split_seed,
        standardize=False,
        image_shape=None,
        preprocessing=(f"spherical_cap_cos{cos_theta:+.2f}_noise{noise:.3f}",),
    )
