"""The offline raw cache round-trips and is preferred over fetch_openml."""

from __future__ import annotations

import numpy as np

from qnn_vs_classical.datasets import offline_raw


def test_round_trip_normalizes_labels_to_str(tmp_path):
    raw_X = np.arange(12, dtype=np.float64).reshape(4, 3)
    labels = np.array([0, 1, 0, 1])
    offline_raw.save_raw("toy", raw_X, labels, data_dir=tmp_path)

    loaded_X, loaded_y = offline_raw.load_raw("toy", data_dir=tmp_path)
    np.testing.assert_allclose(loaded_X, raw_X.astype(np.float32))
    assert loaded_y.dtype.kind in {"U", "S"}
    assert list(loaded_y) == ["0", "1", "0", "1"]


def test_miss_returns_none(tmp_path):
    assert offline_raw.load_raw("absent", data_dir=tmp_path) is None


def test_loader_prefers_cache_and_skips_fetch(tmp_path, monkeypatch):
    """A cache hit must satisfy the loader without calling fetch_openml."""

    from qnn_vs_classical.datasets import heart

    def _boom(*args, **kwargs):
        raise AssertionError("fetch_openml called despite a cache hit")

    monkeypatch.setattr(heart, "fetch_openml", _boom)

    # Seed a cache entry shaped like the real heart data (13 raw features).
    rng = np.random.default_rng(0)
    raw_X = rng.normal(size=(40, 13))
    labels = np.array(["1", "2"]).repeat(20)
    offline_raw.save_raw("heart", raw_X, labels, data_dir=tmp_path)

    bundle = heart.load_dataset(data_dir=str(tmp_path))
    assert bundle.X_train.shape[0] + bundle.X_test.shape[0] == 40
