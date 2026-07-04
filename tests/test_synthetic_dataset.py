"""Tests for the synthetic spherical-cap dataset and its sweep runner."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qnn_vs_classical.datasets.synthetic import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "scripts" / "run_synthetic_sweep.py"


def _class_mean_cosine(X: np.ndarray, y: np.ndarray) -> float:
    mean0 = X[y == 0].mean(axis=0)
    mean1 = X[y == 1].mean(axis=0)
    denom = np.linalg.norm(mean0) * np.linalg.norm(mean1)
    return float(np.dot(mean0, mean1) / denom)


def test_bundle_contract() -> None:
    bundle = load_dataset(cos_theta=-1.0, n_samples=600)

    # Unit-norm amplitude rows.
    train_norms = np.linalg.norm(bundle.X_train, axis=1)
    test_norms = np.linalg.norm(bundle.X_test, axis=1)
    assert np.allclose(train_norms, 1.0, atol=1e-5)
    assert np.allclose(test_norms, 1.0, atol=1e-5)

    # Shapes: d=16, 4 qubits, expected split sizes.
    assert bundle.input_dimension == 16
    assert bundle.n_qubits == 4
    assert bundle.X_train.shape == (450, 16)
    assert bundle.X_test.shape == (150, 16)
    assert bundle.y_train.shape == (450,)

    # Stratified balance (train_test_split stratifies on y).
    train_pos = float(np.mean(bundle.y_train))
    test_pos = float(np.mean(bundle.y_test))
    assert abs(train_pos - 0.5) < 0.02
    assert abs(test_pos - 0.5) < 0.02

    # No standardization mentioned in the preprocessing record.
    joined = " ".join(bundle.preprocessing).lower()
    assert "standard" not in joined


def test_bundle_is_deterministic_for_fixed_seeds() -> None:
    a = load_dataset(cos_theta=-0.3, data_seed=11, split_seed=123)
    b = load_dataset(cos_theta=-0.3, data_seed=11, split_seed=123)
    assert np.array_equal(a.X_train, b.X_train)
    assert np.array_equal(a.y_train, b.y_train)
    assert np.array_equal(a.X_test, b.X_test)

    c = load_dataset(cos_theta=-0.3, data_seed=12, split_seed=123)
    assert not np.array_equal(a.X_train, c.X_train)


@pytest.mark.parametrize("cos_theta", [-1.0, 0.0, 0.5])
def test_geometry_ground_truth_noiseless(cos_theta: float) -> None:
    # With zero noise the samples are exactly the class directions, so the
    # encoded class-mean cosine equals cos_theta exactly.
    bundle = load_dataset(cos_theta=cos_theta, noise=0.0, n_samples=600)
    X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
    y = np.concatenate([bundle.y_train, bundle.y_test], axis=0)
    assert _class_mean_cosine(X, y) == pytest.approx(cos_theta, abs=1e-6)


@pytest.mark.parametrize("cos_theta", [-1.0, -0.6, 0.0, 0.5])
def test_empirical_class_mean_cosine_tracks_target(cos_theta: float) -> None:
    bundle = load_dataset(cos_theta=cos_theta, noise=0.18, n_samples=2000)
    X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
    y = np.concatenate([bundle.y_train, bundle.y_test], axis=0)
    assert _class_mean_cosine(X, y) == pytest.approx(cos_theta, abs=0.05)


def test_antipodal_special_case() -> None:
    # At cos_theta = -1 the class caps are antipodal: {x} and {-x} overlap in
    # distribution, so the class-mean cosine is approximately -1.
    bundle = load_dataset(cos_theta=-1.0, noise=0.18, n_samples=2000)
    X = np.concatenate([bundle.X_train, bundle.X_test], axis=0)
    y = np.concatenate([bundle.y_train, bundle.y_test], axis=0)
    assert _class_mean_cosine(X, y) == pytest.approx(-1.0, abs=0.05)


def test_sweep_runner_smoke(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--quick", "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert result.returncode == 0, result.stderr

    csv_path = tmp_path / "sweep_results.csv"
    assert csv_path.exists()
    assert (tmp_path / "sweep_config.json").exists()

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "cos_theta_target",
            "cos_class_means",
            "trace_distance",
            "helstrom_ceiling",
            "model",
            "seed",
            "test_accuracy",
            "final_train_loss",
            "test_auc",
            "n_train",
            "n_test",
        ]
        models = {row["model"] for row in reader}
    assert "ClassicalTinyNN" in models
    assert "AmplitudeQNN" in models
