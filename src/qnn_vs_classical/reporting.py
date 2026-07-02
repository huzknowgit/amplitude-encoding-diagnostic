"""Aggregation, plotting, and per-run markdown reporting.

Summary statistics here are descriptive (mean, s.d., t-based 95% CI of the
mean). Inferential comparisons between the two models (paired tests, effect
sizes, corrections) live in ``analysis.py`` and ``run_analysis.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


def _ci95_half_width(std: float, n: int) -> float:
    """Half-width of the t-based 95% CI of a mean; 0 for n < 2."""

    if n < 2 or not math.isfinite(std):
        return 0.0
    return float(stats.t.ppf(0.975, df=n - 1) * std / math.sqrt(n))


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Group per-run rows by condition into descriptive statistics."""

    group_columns = ["fraction", "train_size", "model"]
    if "dataset" in results.columns:
        group_columns = ["dataset", *group_columns]

    summary = (
        results.groupby(group_columns, as_index=False)
        .agg(
            mean_accuracy=("test_accuracy", "mean"),
            std_accuracy=("test_accuracy", "std"),
            min_accuracy=("test_accuracy", "min"),
            max_accuracy=("test_accuracy", "max"),
            runs=("test_accuracy", "count"),
            mean_final_loss=("final_train_loss", "mean"),
            std_final_loss=("final_train_loss", "std"),
            mean_training_time_seconds=("training_time_seconds", "mean"),
            mean_grad_abs_mean=("initial_grad_abs_mean", "mean"),
            mean_grad_abs_max=("initial_grad_abs_max", "mean"),
            parameter_count=("parameter_count", "first"),
        )
        .sort_values(["fraction", "model"])
    )
    summary["std_accuracy"] = summary["std_accuracy"].fillna(0.0)
    summary["std_final_loss"] = summary["std_final_loss"].fillna(0.0)
    summary["ci95_accuracy"] = [
        _ci95_half_width(std, int(n))
        for std, n in zip(summary["std_accuracy"], summary["runs"], strict=True)
    ]
    return summary


def plot_accuracy(
    summary: pd.DataFrame,
    output_path: Path,
    title: str | None = None,
    seed_count: int | None = None,
) -> None:
    """Accuracy-vs-fraction plot with 95% CI error bars."""

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for model_name, group in summary.groupby("model"):
        group = group.sort_values("fraction")
        ax.errorbar(
            group["fraction"] * 100.0,
            group["mean_accuracy"],
            yerr=group["ci95_accuracy"],
            marker="o",
            capsize=4,
            linewidth=2,
            label=model_name,
        )

    n_seeds = seed_count if seed_count is not None else int(summary["runs"].max())
    ax.set_xlabel("Training pool used (%)")
    ax.set_ylabel("Held-out test accuracy")
    ax.set_title(title or "Accuracy as training data shrinks")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(title=f"Mean ± 95% CI over {n_seeds} seeds")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _format_accuracy(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _markdown_table(dataframe: pd.DataFrame) -> str:
    columns = [str(column) for column in dataframe.columns]
    rows = [[str(value) for value in row] for row in dataframe.itertuples(index=False, name=None)]
    widths = [
        max(len(column), *(len(row[idx]) for row in rows)) if rows else len(column)
        for idx, column in enumerate(columns)
    ]

    def format_row(values: list[str]) -> str:
        cells = [value.ljust(widths[idx]) for idx, value in enumerate(values)]
        return "| " + " | ".join(cells) + " |"

    header = format_row(columns)
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [format_row(row) for row in rows]
    return "\n".join([header, separator, *body])


def _result_interpretation(summary: pd.DataFrame) -> str:
    """Descriptive per-fraction mean differences.

    Deliberately avoids win/loss language for small differences: a mean gap is
    only labelled after comparison against the run-to-run spread, and readers
    are pointed to the inferential analysis for significance claims.
    """

    pivot_mean = summary.pivot_table(index="fraction", columns="model", values="mean_accuracy")
    pivot_ci = summary.pivot_table(index="fraction", columns="model", values="ci95_accuracy")
    if {"ClassicalTinyNN", "AmplitudeQNN"} - set(pivot_mean.columns):
        return (
            "The run did not contain both model families, "
            "so no architecture comparison was computed."
        )

    rows = []
    for fraction in sorted(pivot_mean.index, reverse=True):
        delta = float(
            pivot_mean.loc[fraction, "AmplitudeQNN"] - pivot_mean.loc[fraction, "ClassicalTinyNN"]
        )
        spread = float(
            pivot_ci.loc[fraction, "AmplitudeQNN"] + pivot_ci.loc[fraction, "ClassicalTinyNN"]
        )
        if abs(delta) <= spread:
            verdict = "difference within the combined 95% CIs (treat as noise here)"
        elif delta > 0:
            verdict = "QNN mean higher (confirm with the paired analysis)"
        else:
            verdict = "classical mean higher (confirm with the paired analysis)"
        rows.append(
            f"- {fraction * 100:.0f}% training data: QNN - classical = "
            f"{delta * 100:+.1f} pp; {verdict}."
        )

    lead = (
        "Descriptive mean differences per fraction are listed below. These are "
        "not significance statements; run `python run_analysis.py <output_dir>` "
        "for paired tests, effect sizes, and multiple-comparison correction."
    )
    return lead + "\n" + "\n".join(rows)


def combined_summary_table(summaries: list[pd.DataFrame]) -> pd.DataFrame:
    """Build one cross-dataset comparison table from per-dataset summaries."""

    columns = [
        "Dataset",
        "Training Fraction",
        "Classical Mean Accuracy",
        "Classical Std",
        "Quantum Mean Accuracy",
        "Quantum Std",
        "Difference",
        "Parameter Count (classical/quantum)",
        "Classical Mean Training Time (s)",
        "Quantum Mean Training Time (s)",
    ]
    if not summaries:
        return pd.DataFrame(columns=columns)

    combined = pd.concat(summaries, ignore_index=True)
    rows: list[dict[str, object]] = []
    for (dataset, fraction), group in combined.groupby(["dataset", "fraction"]):
        by_model = group.set_index("model")
        if {"ClassicalTinyNN", "AmplitudeQNN"} - set(by_model.index):
            continue
        classical = by_model.loc["ClassicalTinyNN"]
        quantum = by_model.loc["AmplitudeQNN"]
        classical_acc = float(classical["mean_accuracy"])
        quantum_acc = float(quantum["mean_accuracy"])
        rows.append(
            {
                "Dataset": dataset,
                "Training Fraction": fraction,
                "Classical Mean Accuracy": classical_acc,
                "Classical Std": float(classical["std_accuracy"]),
                "Quantum Mean Accuracy": quantum_acc,
                "Quantum Std": float(quantum["std_accuracy"]),
                "Difference": quantum_acc - classical_acc,
                "Parameter Count (classical/quantum)": (
                    f"{int(classical['parameter_count'])}/{int(quantum['parameter_count'])}"
                ),
                "Classical Mean Training Time (s)": float(
                    classical["mean_training_time_seconds"]
                ),
                "Quantum Mean Training Time (s)": float(quantum["mean_training_time_seconds"]),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(["Dataset", "Training Fraction"])


def write_report(
    *,
    output_path: Path,
    config: dict[str, Any],
    diagnostics: dict[str, Any],
    model_parameter_counts: dict[str, int],
    summary: pd.DataFrame,
    plot_filename: str,
) -> None:
    seed_count = len(config["seeds"])
    caveat = ""
    if seed_count < 10:
        caveat = (
            "\nNote: this run used fewer than 10 seeds, so treat it as a smoke/test run "
            "rather than paper-grade statistical evidence.\n"
        )

    table = summary.copy()
    for column in ("mean_accuracy", "std_accuracy", "ci95_accuracy", "min_accuracy", "max_accuracy"):
        table[column] = table[column].map(_format_accuracy)

    report = f"""# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `{diagnostics["display_name"]}` from `{diagnostics["dataset"]}`, restricted to classes {diagnostics["classes"][0]} vs {diagnostics["classes"][1]}. The model input has {diagnostics["encoded_feature_count"]} amplitude features, requiring {diagnostics["qubits_for_amplitude_encoding"]} qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{json.dumps(diagnostics, indent=2)}
```

## Models and fairness controls

- `AmplitudeQNN`: {diagnostics["qubits_for_amplitude_encoding"]}-qubit amplitude-encoded statevector simulator, {config["qnn_layers"]} RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: {diagnostics["encoded_feature_count"]} -> {config["resolved_classical_hidden_units"]} -> 1 tanh neural network.
- Parameter counts: `{json.dumps(model_parameter_counts)}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.

{caveat}
## Results

![Accuracy vs training fraction]({plot_filename})

{_markdown_table(table)}

## Interpretation

{_result_interpretation(summary)}

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.
"""
    output_path.write_text(report, encoding="utf-8")
