"""End-to-end experiment run, analysis statistics, and reporting tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qnn_vs_classical import ExperimentConfig, run_experiment
from qnn_vs_classical.analysis import (
    holm_correction,
    paired_statistics,
    per_seed_auc,
)
from qnn_vs_classical.reporting import summarize_results


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    output_dir = tmp_path_factory.mktemp("outputs") / "tiny_run"
    config = ExperimentConfig(
        fractions=(1.0, 0.1),
        seeds=(0, 1),
        epochs=2,
        batch_size=8,
        output_dir=output_dir,
    )
    return run_experiment(config)


def test_tiny_experiment_writes_all_artifacts(tiny_run: dict[str, Path]) -> None:
    for key in ("config", "results", "histories", "predictions", "summary", "plot", "report"):
        assert tiny_run[key].exists(), f"missing artifact: {key}"
    checkpoints = list((tiny_run["output_dir"] / "checkpoints").glob("*.pt"))
    assert len(checkpoints) == 2 * 2 * 2  # fractions x seeds x models


def test_results_are_valid(tiny_run: dict[str, Path]) -> None:
    results = pd.read_csv(tiny_run["results"])
    assert set(results["model"]) == {"ClassicalTinyNN", "AmplitudeQNN"}
    assert results["test_accuracy"].between(0.0, 1.0).all()
    assert (results["training_time_seconds"] > 0).all()
    assert len(results) == 8
    config = json.loads(tiny_run["config"].read_text(encoding="utf-8"))
    assert "environment" in config
    assert config["environment"]["torch"]


def test_histories_and_predictions_are_consistent(tiny_run: dict[str, Path]) -> None:
    results = pd.read_csv(tiny_run["results"])
    histories = pd.read_csv(tiny_run["histories"])
    predictions = pd.read_csv(tiny_run["predictions"])

    # 2 epochs per run.
    assert len(histories) == len(results) * 2
    # Final-epoch history accuracy equals the reported accuracy.
    final_epoch = histories[histories["epoch"] == histories["epoch"].max()]
    merged = final_epoch.merge(
        results, on=["dataset", "model", "fraction", "seed"], suffixes=("_hist", "")
    )
    assert np.allclose(merged["test_accuracy_hist"], merged["test_accuracy"])

    # Predictions cover the full test set for every run and reproduce accuracy.
    test_size = int(results["test_size"].iloc[0])
    group_size = predictions.groupby(["model", "fraction", "seed"]).size()
    assert (group_size == test_size).all()
    one = predictions[
        (predictions["model"] == "AmplitudeQNN")
        & (predictions["fraction"] == 1.0)
        & (predictions["seed"] == 0)
    ]
    accuracy_from_logits = float(np.mean((one["logit"] >= 0.0) == (one["label"] >= 0.5)))
    reported = float(
        results[
            (results["model"] == "AmplitudeQNN")
            & (results["fraction"] == 1.0)
            & (results["seed"] == 0)
        ]["test_accuracy"].iloc[0]
    )
    assert accuracy_from_logits == pytest.approx(reported, abs=1e-9)


def test_summary_contains_confidence_intervals(tiny_run: dict[str, Path]) -> None:
    summary = pd.read_csv(tiny_run["summary"])
    assert "ci95_accuracy" in summary.columns
    assert (summary["ci95_accuracy"] >= 0).all()


def test_holm_correction_known_example() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adjusted = holm_correction(p)
    # Step-down: sorted p = [.005, .01, .03, .04] -> [.02, .03, .06, .06]
    assert np.allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    assert (adjusted >= p).all()
    assert (adjusted <= 1.0).all()


def test_paired_statistics_detects_consistent_difference() -> None:
    rows = []
    rng = np.random.default_rng(0)
    for seed in range(10):
        base = 0.7 + rng.normal(0, 0.01)
        rows.append(
            {"dataset": "synthetic", "model": "ClassicalTinyNN", "fraction": 1.0,
             "seed": seed, "test_accuracy": base}
        )
        rows.append(
            {"dataset": "synthetic", "model": "AmplitudeQNN", "fraction": 1.0,
             "seed": seed, "test_accuracy": base + 0.10}
        )
    stats_table = paired_statistics(pd.DataFrame(rows), n_bootstrap=2000)
    row = stats_table.iloc[0]
    assert row["mean_difference"] == pytest.approx(0.10, abs=1e-9)
    assert row["p_paired_t"] < 0.001
    assert row["p_wilcoxon"] < 0.01
    assert row["bootstrap_ci95_low"] > 0.05
    assert bool(row["significant_t_holm"])


def test_paired_statistics_handles_identical_models() -> None:
    rows = []
    for seed in range(5):
        for model in ("ClassicalTinyNN", "AmplitudeQNN"):
            rows.append(
                {"dataset": "synthetic", "model": model, "fraction": 0.5,
                 "seed": seed, "test_accuracy": 0.8}
            )
    stats_table = paired_statistics(pd.DataFrame(rows), n_bootstrap=100)
    row = stats_table.iloc[0]
    assert row["mean_difference"] == 0.0
    assert row["p_paired_t"] == 1.0
    assert not bool(row["significant_t_holm"])


def test_per_seed_auc_perfect_separation() -> None:
    rows = []
    for index in range(10):
        rows.append(
            {"dataset": "d", "model": "AmplitudeQNN", "fraction": 1.0, "seed": 0,
             "sample_index": index, "label": float(index >= 5), "logit": float(index) - 4.5}
        )
    auc_table = per_seed_auc(pd.DataFrame(rows))
    assert auc_table["auc"].iloc[0] == pytest.approx(1.0)


def test_summarize_results_groups_all_conditions() -> None:
    rows = []
    for fraction in (1.0, 0.5):
        for seed in (0, 1, 2):
            for model in ("ClassicalTinyNN", "AmplitudeQNN"):
                rows.append(
                    {
                        "dataset": "d", "model": model, "fraction": fraction, "seed": seed,
                        "train_size": 100, "test_accuracy": 0.9, "final_train_loss": 0.2,
                        "training_time_seconds": 1.0, "initial_grad_abs_mean": 0.01,
                        "initial_grad_abs_max": 0.1, "parameter_count": 67,
                    }
                )
    summary = summarize_results(pd.DataFrame(rows))
    assert len(summary) == 4
    assert (summary["runs"] == 3).all()
    assert (summary["std_accuracy"] == 0.0).all()
    assert (summary["ci95_accuracy"] == 0.0).all()
