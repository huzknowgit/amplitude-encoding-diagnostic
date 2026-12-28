"""Tests for the diagnostic-outcome statistics and figures layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qnn_vs_classical.analysis_diagnostics import (
    bootstrap_fraction_mean_recovery,
    correlate_diagnostic_outcome,
    correlate_diagnostic_outcome_by_dataset,
    dataset_level_outcome,
    diagnostic_outcome_table,
    main,
    plot_accuracy_vs_ceiling,
    plot_diagnostic_scatter,
    plot_remedy_recovery,
    plot_sweep_headline,
    remedy_ab_statistics,
    selective_recovery_summary,
)

QNN = "AmplitudeQNN"
CLASSICAL = "ClassicalTinyNN"


def _arm_results(
    recovery_by_dataset: dict[str, float],
    *,
    baseline_qnn: float = 0.60,
    classical: float = 0.90,
    seeds: int = 10,
    fraction: float = 1.0,
    rng_seed: int = 0,
    quantum_model: str = QNN,
) -> pd.DataFrame:
    """Synthetic results.csv-shaped frame; remedy accuracy = baseline + recovery."""

    rng = np.random.default_rng(rng_seed)
    rows: list[dict[str, object]] = []
    for dataset, recovery in recovery_by_dataset.items():
        for seed in range(seeds):
            noise = rng.normal(0.0, 0.01)
            rows.append(
                {
                    "dataset": dataset,
                    "fraction": fraction,
                    "seed": seed,
                    "model": quantum_model,
                    "test_accuracy": baseline_qnn + recovery + noise,
                }
            )
            rows.append(
                {
                    "dataset": dataset,
                    "fraction": fraction,
                    "seed": seed,
                    "model": CLASSICAL,
                    "test_accuracy": classical + rng.normal(0.0, 0.01),
                }
            )
    return pd.DataFrame(rows)


def test_remedy_ab_flags_significance_where_expected() -> None:
    baseline = _arm_results({"flagged_ds": 0.0, "flat_ds": 0.0}, rng_seed=1)
    remedy = _arm_results({"flagged_ds": 0.10, "flat_ds": 0.0}, rng_seed=1)
    table = remedy_ab_statistics(baseline, remedy, "biaspad")

    flagged = table[table["dataset"] == "flagged_ds"].iloc[0]
    flat = table[table["dataset"] == "flat_ds"].iloc[0]

    assert flagged["mean_recovery"] == pytest.approx(0.10, abs=0.02)
    assert bool(flagged["significant_wilcoxon_holm"])
    assert bool(flagged["significant_t_holm"])

    assert abs(flat["mean_recovery"]) < 0.02
    assert not bool(flat["significant_wilcoxon_holm"])
    assert not bool(flat["significant_t_holm"])
    assert list(table["remedy"].unique()) == ["biaspad"]


def test_remedy_ab_pairing_is_order_invariant() -> None:
    baseline = _arm_results({"ds": 0.0}, rng_seed=2)
    remedy = _arm_results({"ds": 0.08}, rng_seed=2)
    expected = remedy_ab_statistics(baseline, remedy, "r")

    shuffled_baseline = baseline.sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuffled_remedy = remedy.sample(frac=1.0, random_state=11).reset_index(drop=True)
    shuffled = remedy_ab_statistics(shuffled_baseline, shuffled_remedy, "r")

    for col in ("mean_recovery", "std_recovery", "p_wilcoxon", "cohen_dz"):
        assert shuffled.iloc[0][col] == pytest.approx(expected.iloc[0][col])


def test_remedy_ab_drops_unpaired_seed_with_warning() -> None:
    baseline = _arm_results({"ds": 0.0}, seeds=10, rng_seed=3)
    remedy = _arm_results({"ds": 0.05}, seeds=10, rng_seed=3)
    # Drop one seed from the remedy arm only.
    remedy = remedy[remedy["seed"] != 4].reset_index(drop=True)

    with pytest.warns(UserWarning, match="only one arm"):
        table = remedy_ab_statistics(baseline, remedy, "r")

    row = table.iloc[0]
    assert row["n_seeds"] == 9
    assert not np.isnan(row["mean_recovery"])
    assert not np.isnan(row["p_wilcoxon"])


def test_remedy_ab_supports_reuploading_model() -> None:
    baseline = _arm_results({"ds": 0.0}, rng_seed=4)
    remedy = _arm_results({"ds": 0.07}, rng_seed=4, quantum_model="ReuploadingQNN")
    table = remedy_ab_statistics(baseline, remedy, "reupload")
    assert table.iloc[0]["mean_recovery"] == pytest.approx(0.07, abs=0.02)


def _outcome_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset": ["a", "b", "c", "d"],
            "fraction": [1.0, 1.0, 1.0, 1.0],
            "mean_qnn_accuracy": [0.60, 0.65, 0.70, 0.75],
            "mean_classical_accuracy": [0.95, 0.90, 0.85, 0.80],
            "trace_distance": [0.9, 0.7, 0.5, 0.3],
            "gap": [0.35, 0.25, 0.15, 0.05],
        }
    )


def test_correlate_monotone_gives_perfect_spearman() -> None:
    result = correlate_diagnostic_outcome(_outcome_frame())
    assert result["spearman_rho"] == pytest.approx(1.0)
    assert result["pearson_r"] == pytest.approx(1.0, abs=1e-9)
    assert result["n"] == 4


def test_correlate_drops_nan_diagnostic() -> None:
    frame = _outcome_frame()
    frame.loc[0, "trace_distance"] = np.nan
    result = correlate_diagnostic_outcome(frame)
    assert result["n"] == 3


def test_correlate_degenerate_returns_nan() -> None:
    frame = _outcome_frame().iloc[:1]
    result = correlate_diagnostic_outcome(frame)
    assert np.isnan(result["spearman_rho"])
    assert result["n"] == 1


def _multi_fraction_outcome_frame(
    diagnostic_by_dataset: dict[str, float],
    gap_by_dataset: dict[str, float],
    fractions: tuple[float, ...] = (1.0, 0.5, 0.25),
) -> pd.DataFrame:
    """Outcome frame with several fraction rows per dataset (constant diagnostic)."""

    rows: list[dict[str, object]] = []
    for dataset, diag in diagnostic_by_dataset.items():
        for frac in fractions:
            rows.append(
                {
                    "dataset": dataset,
                    "fraction": frac,
                    "mean_qnn_accuracy": 0.6,
                    "mean_classical_accuracy": 0.6 + gap_by_dataset[dataset],
                    "trace_distance": diag,
                    "cos_class_means": diag,
                    "gap": gap_by_dataset[dataset],
                }
            )
    return pd.DataFrame(rows)


def test_dataset_level_outcome_collapses_to_one_row_per_dataset() -> None:
    frame = _multi_fraction_outcome_frame(
        {"a": 0.9, "b": 0.5, "c": 0.1}, {"a": 0.05, "b": 0.15, "c": 0.35}
    )
    collapsed = dataset_level_outcome(frame, at_fraction=1.0)
    assert len(collapsed) == 3
    assert set(collapsed["dataset"]) == {"a", "b", "c"}
    # The retained row is the full-data (fraction 1.0) one for each dataset.
    assert (collapsed["fraction"] == 1.0).all()


def test_dataset_level_correlation_uses_dataset_count_not_fraction_rows() -> None:
    # 3 datasets x 3 fractions = 9 rows, but the honest n is 3 datasets.
    frame = _multi_fraction_outcome_frame(
        {"a": -0.95, "b": 0.0, "c": 0.95}, {"a": 0.35, "b": 0.15, "c": 0.05}
    )
    result = correlate_diagnostic_outcome_by_dataset(
        frame, diagnostic_col="cos_class_means"
    )
    assert result["n_datasets"] == 3
    # Perfectly monotone (more antipodal -> larger gap): rho = -1.
    assert result["spearman_rho"] == pytest.approx(-1.0)
    method = result["permutation_method"]
    assert isinstance(method, str)
    assert method.startswith("exact")
    # With only 3 datasets the smallest possible two-sided perm p is 2/6 = 0.333,
    # so even a perfect rank relation is not significant - the honest small-n floor.
    p_value = result["spearman_perm_p"]
    assert isinstance(p_value, float)
    assert p_value == pytest.approx(1.0 / 3.0, abs=1e-9)


def test_dataset_permutation_significant_at_larger_n() -> None:
    # A monotone relation over 8 datasets: exact perm p should be clearly < 0.05.
    diag = {f"d{i}": v for i, v in enumerate(np.linspace(-0.95, 0.95, 8))}
    gap = {f"d{i}": v for i, v in enumerate(np.linspace(0.35, 0.02, 8))}
    frame = _multi_fraction_outcome_frame(diag, gap)
    result = correlate_diagnostic_outcome_by_dataset(
        frame, diagnostic_col="cos_class_means"
    )
    assert result["n_datasets"] == 8
    assert result["spearman_rho"] == pytest.approx(-1.0)
    method = result["permutation_method"]
    assert isinstance(method, str)
    assert method.startswith("exact")
    p_value = result["spearman_perm_p"]
    assert isinstance(p_value, float)
    assert p_value < 0.05


def test_diagnostic_outcome_table_joins_and_computes_gap() -> None:
    suite = _arm_results(
        {"flagged_ds": 0.0, "flat_ds": 0.0}, baseline_qnn=0.60, classical=0.90, rng_seed=5
    )
    diagnostic = pd.DataFrame(
        {
            "dataset": ["flagged_ds", "flat_ds"],
            "cos_class_means": [-0.95, 0.90],
            "trace_distance": [0.8, 0.2],
            "helstrom_ceiling": [0.7, 0.85],
        }
    )
    table = diagnostic_outcome_table(suite, diagnostic)
    row = table[table["dataset"] == "flagged_ds"].iloc[0]
    assert row["gap"] == pytest.approx(0.30, abs=0.02)
    assert row["trace_distance"] == 0.8
    assert row["helstrom_ceiling"] == 0.7


def test_selective_recovery_threshold_edges() -> None:
    ab = pd.DataFrame(
        {
            "remedy": ["r"] * 4,
            "dataset": ["flag", "edge", "flat_a", "flat_b"],
            "fraction": [1.0] * 4,
            "mean_recovery": [0.10, 0.08, 0.00, 0.01],
            "bootstrap_ci95_low": [0.05, 0.03, -0.02, -0.01],
            "bootstrap_ci95_high": [0.15, 0.13, 0.02, 0.03],
        }
    )
    diagnostic = pd.DataFrame(
        {
            "dataset": ["flag", "edge", "flat_a", "flat_b"],
            # edge is exactly at the threshold (-0.9): strictly-less-than => unflagged.
            "cos_class_means": [-0.95, -0.90, 0.5, 0.8],
        }
    )
    summary = selective_recovery_summary([ab], diagnostic, flag_threshold=-0.9)
    row = summary.iloc[0]
    assert row["n_flagged_conditions"] == 1  # only "flag"
    assert row["n_unflagged_conditions"] == 3
    assert row["mean_recovery_flagged"] == pytest.approx(0.10)
    assert row["mean_recovery_unflagged"] == pytest.approx((0.08 + 0.00 + 0.01) / 3)
    assert row["selective_interaction"] == pytest.approx(
        0.10 - (0.08 + 0.00 + 0.01) / 3
    )


def test_selective_recovery_all_flagged() -> None:
    ab = pd.DataFrame(
        {
            "remedy": ["r", "r"],
            "dataset": ["a", "b"],
            "fraction": [1.0, 1.0],
            "mean_recovery": [0.1, 0.2],
            "bootstrap_ci95_low": [0.05, 0.15],
            "bootstrap_ci95_high": [0.15, 0.25],
        }
    )
    diagnostic = pd.DataFrame(
        {"dataset": ["a", "b"], "cos_class_means": [-0.95, -0.99]}
    )
    summary = selective_recovery_summary([ab], diagnostic)
    row = summary.iloc[0]
    assert row["n_unflagged_conditions"] == 0
    assert np.isnan(row["mean_recovery_unflagged"])
    assert np.isnan(row["selective_interaction"])


def _sweep_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in (-0.9, -0.3, 0.3, 0.9):
        for seed in range(3):
            rows.append(
                {
                    "cos_theta_target": target,
                    "trace_distance": 0.5 * (1 - target),
                    "helstrom_ceiling": 0.5 + 0.25 * (1 - target),
                    "model": QNN,
                    "seed": seed,
                    "test_accuracy": 0.5 + 0.2 * (target + 1),
                }
            )
            rows.append(
                {
                    "cos_theta_target": target,
                    "trace_distance": 0.5 * (1 - target),
                    "helstrom_ceiling": 0.5 + 0.25 * (1 - target),
                    "model": CLASSICAL,
                    "seed": seed,
                    "test_accuracy": 0.9,
                }
            )
    return pd.DataFrame(rows)


def test_bootstrap_fraction_mean_recovery_bootstraps_the_averaged_mean() -> None:
    baseline = _arm_results({"ds": 0.0}, seeds=10, rng_seed=9)
    remedy = _arm_results({"ds": 0.05}, seeds=10, rng_seed=11)
    # Add a second fraction with a different recovery level.
    baseline_2 = baseline.assign(fraction=0.5)
    remedy_2 = remedy.assign(fraction=0.5, test_accuracy=remedy["test_accuracy"] + 0.05)
    summary = bootstrap_fraction_mean_recovery(
        pd.concat([baseline, baseline_2], ignore_index=True),
        pd.concat([remedy, remedy_2], ignore_index=True),
        "r",
    )
    row = summary.iloc[0]
    assert row["mean_recovery"] == pytest.approx(0.075, abs=0.02)
    assert row["bootstrap_ci95_low"] < row["mean_recovery"] < row["bootstrap_ci95_high"]
    # A direct bootstrap of the averaged mean is narrower than averaging the
    # endpoints of independent per-fraction intervals would typically be.
    per_fraction = remedy_ab_statistics(
        pd.concat([baseline, baseline_2], ignore_index=True),
        pd.concat([remedy, remedy_2], ignore_index=True),
        "r",
    )
    averaged_endpoint_width = (
        per_fraction["bootstrap_ci95_high"] - per_fraction["bootstrap_ci95_low"]
    ).mean()
    assert (row["bootstrap_ci95_high"] - row["bootstrap_ci95_low"]) < averaged_endpoint_width


def test_figures_write_nonempty_png(tmp_path) -> None:
    outcome = _outcome_frame()
    outcome["cos_class_means"] = [-0.95, -0.5, 0.3, 0.9]
    outcome["helstrom_ceiling"] = [0.65, 0.72, 0.80, 0.88]

    scatter = tmp_path / "scatter.png"
    plot_diagnostic_scatter(outcome, scatter)
    assert scatter.stat().st_size > 0

    ceiling = tmp_path / "ceiling.png"
    plot_accuracy_vs_ceiling(outcome, ceiling)
    assert ceiling.stat().st_size > 0

    sweep_png = tmp_path / "sweep.png"
    plot_sweep_headline(_sweep_frame(), sweep_png)
    assert sweep_png.stat().st_size > 0

    ab = pd.DataFrame(
        {
            "remedy": ["r1", "r1", "r2", "r2"],
            "dataset": ["a", "b", "a", "b"],
            "mean_recovery": [0.1, 0.0, 0.08, 0.01],
            "bootstrap_ci95_low": [0.05, -0.02, 0.03, -0.01],
            "bootstrap_ci95_high": [0.15, 0.02, 0.13, 0.03],
            "flagged": [True, False, True, False],
        }
    )
    recovery_png = tmp_path / "recovery.png"
    plot_remedy_recovery(ab, recovery_png)
    assert recovery_png.stat().st_size > 0


def test_cli_smoke(tmp_path) -> None:
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline = _arm_results({"flagged_ds": 0.0, "flat_ds": 0.0}, rng_seed=6)
    baseline.to_csv(baseline_dir / "results.csv", index=False)

    remedy_dir = tmp_path / "remedy"
    remedy_dir.mkdir()
    remedy = _arm_results({"flagged_ds": 0.10, "flat_ds": 0.0}, rng_seed=6)
    remedy.to_csv(remedy_dir / "results.csv", index=False)

    diagnostic_path = tmp_path / "diagnostic.csv"
    pd.DataFrame(
        {
            "dataset": ["flagged_ds", "flat_ds"],
            "cos_class_means": [-0.95, 0.90],
            "trace_distance": [0.8, 0.2],
            "helstrom_ceiling": [0.70, 0.85],
        }
    ).to_csv(diagnostic_path, index=False)

    sweep_path = tmp_path / "sweep.csv"
    _sweep_frame().to_csv(sweep_path, index=False)

    output_dir = tmp_path / "out"
    main(
        [
            str(baseline_dir),
            "--remedy",
            f"biaspad={remedy_dir}",
            "--diagnostic-table",
            str(diagnostic_path),
            "--sweep",
            str(sweep_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    for name in (
        "diagnostic_outcome_table.csv",
        "diagnostic_scatter.png",
        "accuracy_vs_ceiling.png",
        "remedy_ab_biaspad.csv",
        "selective_recovery_summary.csv",
        "remedy_recovery.png",
        "sweep_headline.png",
        "a1_analysis_report.md",
    ):
        assert (output_dir / name).exists(), f"missing output: {name}"


def test_cli_handles_nan_trace_distance(tmp_path) -> None:
    """Diagnostic table with NaN trace_distance must still produce the scatter."""

    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    _arm_results({"a": 0.0, "b": 0.0}, rng_seed=8).to_csv(
        baseline_dir / "results.csv", index=False
    )
    diagnostic_path = tmp_path / "diag.csv"
    pd.DataFrame(
        {
            "dataset": ["a", "b"],
            "cos_class_means": [-0.95, 0.90],
            "trace_distance": [np.nan, np.nan],
        }
    ).to_csv(diagnostic_path, index=False)

    output_dir = tmp_path / "out"
    main([str(baseline_dir), "--diagnostic-table", str(diagnostic_path),
          "--output-dir", str(output_dir)])
    assert (output_dir / "diagnostic_scatter.png").exists()
    assert (output_dir / "diagnostic_outcome_table.csv").exists()
