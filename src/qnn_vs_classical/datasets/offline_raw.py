"""Version-independent offline cache of raw dataset arrays.

``fetch_openml`` caches downloads under a path derived from OpenML's data URL,
and that URL scheme has changed across scikit-learn versions. A cache written by
one version is therefore treated as a miss by another, which on an offline
runner (Kaggle with Internet off) turns into a "Temporary failure in name
resolution" crash. Shipping the sklearn HTTP cache is thus fragile.

This module sidesteps it. The loaders store the *already-materialized* raw
feature matrix and label vector -- the arrays that go into
:func:`make_dataset_bundle`, after any one-hot encoding and subsampling -- in a
plain ``.npz`` keyed by our own dataset name. That artifact depends on nothing
but NumPy, so it loads identically under any scikit-learn version.

The loaders call :func:`load_raw` before hitting the network and fall back to
:func:`fetch_openml` only on a miss; on a successful fetch they call
:func:`save_raw`, so the cache is populated simply by running the datasets once
where the network (or the legacy sklearn cache) is available. Build it with
``scripts/build_offline_cache.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Sits next to the OpenML/Fashion-MNIST caches under the data directory.
_DEFAULT_DIR = Path("data") / "offline_raw"


def _cache_dir(data_dir: str | Path | None) -> Path:
    if data_dir is not None:
        return Path(data_dir) / "offline_raw"
    return _DEFAULT_DIR


def raw_path(name: str, data_dir: str | Path | None = None) -> Path:
    return _cache_dir(data_dir) / f"{name}.npz"


def load_raw(
    name: str, data_dir: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(raw_X, labels)`` from the offline cache, or ``None`` on a miss."""

    path = raw_path(name, data_dir)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as handle:
        return handle["raw_X"], handle["labels"]


def save_raw(
    name: str,
    raw_X: np.ndarray,
    labels: np.ndarray,
    data_dir: str | Path | None = None,
) -> None:
    """Persist raw arrays for ``name``.

    Labels are stored as unicode strings so the archive never needs pickling
    (``binary_targets`` compares by value, so string labels are equivalent to
    what the OpenML loaders already pass through).
    """

    path = raw_path(name, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        raw_X=np.asarray(raw_X, dtype=np.float32),
        labels=np.asarray(labels).astype(str),
    )
