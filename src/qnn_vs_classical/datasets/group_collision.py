"""Synthetic families for the A2 Phase 3C prospective test.

The design principle under test: an encoding ``E`` is lossy on a task exactly to
the extent that some element of its invariance group ``G_E`` maps one class onto
the other. The two encodings have *different* groups --

- ``G_amplitude = {+1, -1}``: reflection through the origin.
- ``G_angle = (2 pi Z)^d``: per-feature ``2 pi`` shifts.

-- so the principle is falsifiable in a way "quantum encodings differ" is not: it
must predict a **reversal**. Three families are generated, each parameterized so
the collision is built into one encoding's group and not the other's.

``antipodal``
    Class 1 is the reflection of class 0 through the origin. ``x -> -x`` lies in
    ``G_amplitude``, so amplitude encoding maps the two classes onto the same
    density and must fail; the reflection is not in ``G_angle``, which is
    unaffected. **Predicts angle wins.**

``shifted_2pi``
    Class 1 is class 0 translated by ``2 pi`` on every feature. That translation
    lies in ``G_angle``, so the angle encoding sees two *identical* state
    distributions and must fail; the two clouds are neither antipodal nor equal
    as vectors, so amplitude encoding is unaffected. **Predicts amplitude wins**
    -- the reversal, and the load-bearing prediction.

``generic``
    A mean shift along a random direction, with the class means placed at a
    controlled positive cosine so that neither group collides. **Predicts no
    material difference.**

All three share the same dimensionality, sample count, noise scale and class
balance, so the encoding contrast is the only variable across families.
"""

from __future__ import annotations

import numpy as np

# Frozen generator settings. These are fixed *before* any model is run (see
# docs/A2_PHASE3C_PREREGISTRATION.md); tuning them after seeing results would
# void the prospective claim.
N_FEATURES = 8
N_PER_CLASS = 300
NOISE_SCALE = 0.6
BASE_OFFSET = 1.0
FAMILIES = ("antipodal", "shifted_2pi", "generic")


def _base_cloud(rng: np.random.Generator, center: np.ndarray) -> np.ndarray:
    return center + rng.normal(scale=NOISE_SCALE, size=(N_PER_CLASS, N_FEATURES))


def make_family(family: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` for one synthetic family at one seed.

    ``X`` is returned in raw feature units and is **not** standardized: the
    families are defined by their geometry relative to the origin and to the
    ``2 pi`` lattice, and mean-centering would destroy exactly that (it forces
    the class means antipodal by construction -- the trap documented in
    ``scripts/run_angle_encoding_arm.py``).
    """

    rng = np.random.default_rng(seed)
    if family == "antipodal":
        direction = rng.normal(size=N_FEATURES)
        direction /= np.linalg.norm(direction)
        center = BASE_OFFSET * np.sqrt(N_FEATURES) * direction
        x0 = _base_cloud(rng, center)
        x1 = _base_cloud(rng, -center)
    elif family == "shifted_2pi":
        # Both clouds sit in the positive orthant, so they are far from
        # antipodal; they differ by exactly one element of G_angle.
        center = np.full(N_FEATURES, BASE_OFFSET)
        x0 = _base_cloud(rng, center)
        x1 = _base_cloud(rng, center + 2.0 * np.pi)
    elif family == "generic":
        direction = rng.normal(size=N_FEATURES)
        direction /= np.linalg.norm(direction)
        center = BASE_OFFSET * np.sqrt(N_FEATURES) * direction
        # Orthogonal displacement: class means stay at positive cosine, so
        # neither the reflection nor the 2 pi lattice relates the classes.
        other = rng.normal(size=N_FEATURES)
        other -= other @ direction * direction
        other /= np.linalg.norm(other)
        x0 = _base_cloud(rng, center)
        x1 = _base_cloud(rng, center + 2.0 * BASE_OFFSET * np.sqrt(N_FEATURES) * other)
    else:
        raise ValueError(f"unknown family {family!r}")

    X = np.vstack([x0, x1])
    y = np.repeat([0, 1], N_PER_CLASS)
    order = rng.permutation(X.shape[0])
    return X[order], y[order]


def train_test_split_family(
    family: str, seed: int, test_fraction: float = 0.3
) -> dict[str, np.ndarray]:
    """Stratified split of :func:`make_family`, no scaling applied."""

    X, y = make_family(family, seed)
    rng = np.random.default_rng(seed + 10_000)
    train_idx, test_idx = [], []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        cut = int(round(len(idx) * test_fraction))
        test_idx.append(idx[:cut])
        train_idx.append(idx[cut:])
    train = np.concatenate(train_idx)
    test = np.concatenate(test_idx)
    return {
        "x_train": X[train],
        "y_train": y[train],
        "x_test": X[test],
        "y_test": y[test],
    }
