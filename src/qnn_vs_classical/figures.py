"""Publication-quality figures generated from persisted run artifacts.

Every figure reads only what the experiment wrote to disk (results.csv,
histories.csv, predictions.csv, summary.csv) so figures can be regenerated
without retraining. Consistent styling: classical model in blue, quantum in
red, 300 dpi, labelled axes and error-bar semantics stated in the legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

QNN = "AmplitudeQNN"
CLASSICAL = "ClassicalTinyNN"
MODEL_COLORS = {CLASSICAL: "#1f77b4", QNN: "#d62728"}
MODEL_LABELS = {CLASSICAL: "Classical NN", QNN: "Quantum NN (QNN)"}
_MODEL_ORDER = [CLASSICAL, QNN]

_RC = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
}


def _fractions_sorted(frame: pd.DataFrame) -> list[float]:
    return sorted(frame["fraction"].unique(), reverse=True)


def plot_training_curves(
    histories: pd.DataFrame, output_path: Path, dataset_label: str
) -> None:
    """Mean per-epoch train loss and test accuracy with +-1 s.d. bands over seeds."""

    fractions = _fractions_sorted(histories)
    n_seeds = histories["seed"].nunique()
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(
            2, len(fractions), figsize=(3.2 * len(fractions), 6.0), sharex=True
        )
        axes = np.atleast_2d(axes)
        if axes.shape[0] == 1:  # single fraction edge case
            axes = axes.T
        for column, fraction in enumerate(fractions):
            subset = histories[histories["fraction"] == fraction]
            for row, metric, ylabel in (
                (0, "train_loss", "Training loss (BCE)"),
                (1, "test_accuracy", "Held-out accuracy"),
            ):
                ax = axes[row, column]
                for model in _MODEL_ORDER:
                    curves = subset[subset["model"] == model]
                    grouped = curves.groupby("epoch")[metric]
                    mean = grouped.mean()
                    std = grouped.std().fillna(0.0)
                    ax.plot(
                        mean.index,
                        mean,
                        color=MODEL_COLORS[model],
                        label=MODEL_LABELS[model],
                        linewidth=1.6,
                    )
                    ax.fill_between(
                        mean.index,
                        mean - std,
                        mean + std,
                        color=MODEL_COLORS[model],
                        alpha=0.18,
                        linewidth=0,
                    )
                if row == 0:
                    ax.set_title(f"{fraction * 100:.0f}% of training pool")
                if row == 1:
                    ax.set_xlabel("Epoch")
                    ax.set_ylim(0.35, 1.02)
                if column == 0:
                    ax.set_ylabel(ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.03),
        )
        fig.suptitle(
            f"{dataset_label}: training dynamics (mean ± 1 s.d. over {n_seeds} seeds)",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_accuracy_boxplots(results: pd.DataFrame, output_path: Path, dataset_label: str) -> None:
    """Per-seed final accuracy distributions as side-by-side box plots."""

    fractions = _fractions_sorted(results)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.32
        for offset, model in zip(
            (-width / 2 - 0.02, width / 2 + 0.02), _MODEL_ORDER, strict=True
        ):
            data = [
                results[(results["fraction"] == f) & (results["model"] == model)][
                    "test_accuracy"
                ].to_numpy()
                for f in fractions
            ]
            positions = np.arange(len(fractions)) + offset
            boxes = ax.boxplot(
                data,
                positions=positions,
                widths=width,
                patch_artist=True,
                medianprops={"color": "black"},
                flierprops={"markersize": 3},
            )
            for patch in boxes["boxes"]:
                patch.set_facecolor(MODEL_COLORS[model])
                patch.set_alpha(0.55)
        ax.set_xticks(np.arange(len(fractions)))
        ax.set_xticklabels([f"{f * 100:.0f}%" for f in fractions])
        ax.set_xlabel("Training pool used")
        ax.set_ylabel("Held-out test accuracy")
        ax.set_title(f"{dataset_label}: per-seed accuracy distributions")
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=MODEL_COLORS[m], alpha=0.55)
            for m in _MODEL_ORDER
        ]
        ax.legend(handles, [MODEL_LABELS[m] for m in _MODEL_ORDER], loc="lower right")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def _aggregate_confusion(predictions: pd.DataFrame) -> np.ndarray:
    """2x2 confusion counts summed over seeds (rows: true 0/1, cols: pred 0/1)."""

    matrix = np.zeros((2, 2), dtype=int)
    truth = predictions["label"].to_numpy() >= 0.5
    predicted = predictions["logit"].to_numpy() >= 0.0
    for t in (False, True):
        for p in (False, True):
            matrix[int(t), int(p)] = int(np.sum((truth == t) & (predicted == p)))
    return matrix


def plot_confusion_matrices(
    predictions: pd.DataFrame,
    output_path: Path,
    dataset_label: str,
    class_names: tuple[str, str] | None = None,
) -> None:
    """Confusion matrices (summed over seeds) at the largest and smallest fraction."""

    fractions = _fractions_sorted(predictions)
    selected = [fractions[0]] + ([fractions[-1]] if len(fractions) > 1 else [])
    names = class_names or ("class 0", "class 1")
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(
            len(selected), 2, figsize=(7.2, 3.4 * len(selected)), squeeze=False
        )
        for row, fraction in enumerate(selected):
            for column, model in enumerate(_MODEL_ORDER):
                ax = axes[row, column]
                subset = predictions[
                    (predictions["fraction"] == fraction) & (predictions["model"] == model)
                ]
                matrix = _aggregate_confusion(subset)
                shares = matrix / max(matrix.sum(), 1)
                ax.imshow(shares, cmap="Blues", vmin=0.0, vmax=0.6)
                for i in range(2):
                    for j in range(2):
                        ax.text(
                            j,
                            i,
                            f"{matrix[i, j]}\n({shares[i, j] * 100:.1f}%)",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color="black",
                        )
                ax.set_xticks([0, 1], [f"pred {n}" for n in names])
                ax.set_yticks([0, 1], [f"true {n}" for n in names])
                ax.set_title(
                    f"{MODEL_LABELS[model]}, {fraction * 100:.0f}% data", fontsize=10
                )
                ax.grid(False)
        fig.suptitle(
            f"{dataset_label}: confusion matrices (test set, summed over seeds)", y=1.0
        )
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def _pooled_curves(
    predictions: pd.DataFrame,
    fraction: float,
    kind: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """ROC or PR curves from logits pooled across seeds at one fraction."""

    curves = {}
    for model in _MODEL_ORDER:
        subset = predictions[
            (predictions["fraction"] == fraction) & (predictions["model"] == model)
        ]
        labels = subset["label"].to_numpy()
        scores = subset["logit"].to_numpy()
        if kind == "roc":
            x, y, _ = roc_curve(labels, scores)
            area = auc(x, y)
        else:
            precision, recall, _ = precision_recall_curve(labels, scores)
            x, y = recall, precision
            area = auc(recall, precision)
        curves[model] = (x, y, float(area))
    return curves


def plot_roc_pr_curves(
    predictions: pd.DataFrame, output_path: Path, dataset_label: str
) -> None:
    """ROC and PR curves at the largest and smallest fraction (pooled over seeds)."""

    fractions = _fractions_sorted(predictions)
    selected = [fractions[0]] + ([fractions[-1]] if len(fractions) > 1 else [])
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(
            len(selected), 2, figsize=(8.4, 3.6 * len(selected)), squeeze=False
        )
        for row, fraction in enumerate(selected):
            for column, kind, xlabel, ylabel in (
                (0, "roc", "False positive rate", "True positive rate"),
                (1, "pr", "Recall", "Precision"),
            ):
                ax = axes[row, column]
                for model, (x, y, area) in _pooled_curves(
                    predictions, fraction, kind
                ).items():
                    label = f"{MODEL_LABELS[model]} (AUC = {area:.3f})"
                    ax.plot(x, y, color=MODEL_COLORS[model], label=label, linewidth=1.6)
                if kind == "roc":
                    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(
                    f"{'ROC' if kind == 'roc' else 'Precision-recall'}, "
                    f"{fraction * 100:.0f}% data"
                )
                ax.legend(loc="lower right" if kind == "roc" else "lower left")
        fig.suptitle(
            f"{dataset_label}: ROC and PR curves (logits pooled across seeds)", y=1.0
        )
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_runtime_comparison(results: pd.DataFrame, output_path: Path, title: str) -> None:
    """Mean training time per model per dataset (log scale, +-1 s.d.)."""

    grouped = (
        results.groupby(["dataset", "model"])["training_time_seconds"]
        .agg(["mean", "std"])
        .reset_index()
    )
    datasets = sorted(grouped["dataset"].unique())
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        width = 0.38
        x = np.arange(len(datasets))
        for offset, model in zip((-width / 2, width / 2), _MODEL_ORDER, strict=True):
            rows = grouped[grouped["model"] == model].set_index("dataset").reindex(datasets)
            ax.bar(
                x + offset,
                rows["mean"],
                width=width,
                yerr=rows["std"].fillna(0.0),
                capsize=3,
                color=MODEL_COLORS[model],
                alpha=0.8,
                label=MODEL_LABELS[model],
            )
        ax.set_yscale("log")
        ax.set_xticks(x, datasets, rotation=15)
        ax.set_ylabel("Training time per run (s, log scale)")
        ax.set_title(title)
        ax.legend(title="Mean ± 1 s.d. over all runs")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_gradient_diagnostics(
    results: pd.DataFrame, output_path: Path, dataset_label: str
) -> None:
    """Initial gradient magnitudes per model and fraction (trainability check)."""

    fractions = _fractions_sorted(results)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for model in _MODEL_ORDER:
            means, stds = [], []
            for fraction in fractions:
                subset = results[
                    (results["fraction"] == fraction) & (results["model"] == model)
                ]["initial_grad_abs_mean"]
                means.append(subset.mean())
                stds.append(subset.std() if len(subset) > 1 else 0.0)
            ax.errorbar(
                [f * 100 for f in fractions],
                means,
                yerr=stds,
                marker="o",
                capsize=3,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        ax.set_yscale("log")
        ax.set_xlabel("Training pool used (%)")
        ax.set_ylabel("Initial mean |gradient| (log scale)")
        ax.set_title(f"{dataset_label}: initial gradient magnitudes (mean ± 1 s.d. over seeds)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_difference_heatmap(statistics: pd.DataFrame, output_path: Path) -> None:
    """Cross-dataset heatmap of mean accuracy difference with significance markers."""

    pivot = statistics.pivot_table(
        index="dataset", columns="fraction", values="mean_difference"
    )
    significant = statistics.pivot_table(
        index="dataset", columns="fraction", values="significant_wilcoxon_holm"
    ).astype(bool)
    fractions = sorted(pivot.columns, reverse=True)
    pivot = pivot[fractions]
    significant = significant[fractions]
    limit = max(0.05, float(np.abs(pivot.to_numpy()).max()))
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(1.6 * len(fractions) + 2.5, 0.6 * len(pivot) + 1.8))
        image = ax.imshow(pivot.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(fractions)), [f"{f * 100:.0f}%" for f in fractions])
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_xlabel("Training pool used")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.iloc[i, j] * 100
                marker = "*" if bool(significant.iloc[i, j]) else ""
                ax.text(
                    j,
                    i,
                    f"{value:+.1f}{marker}",
                    ha="center",
                    va="center",
                    fontsize=9,
                )
        ax.set_title(
            "QNN accuracy minus classical accuracy (pp); "
            "* = Holm-corrected Wilcoxon p < 0.05"
        )
        ax.grid(False)
        fig.colorbar(image, ax=ax, shrink=0.85, label="Accuracy difference")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def generate_run_figures(run_dir: Path, dataset_label: str | None = None) -> list[Path]:
    """All per-dataset figures for one finished single-dataset run directory."""

    run_dir = Path(run_dir)
    results = pd.read_csv(run_dir / "results.csv")
    histories = pd.read_csv(run_dir / "histories.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    label = dataset_label or str(results["display_name"].iloc[0])

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    outputs = []
    tasks = (
        ("training_curves.png", lambda p: plot_training_curves(histories, p, label)),
        ("accuracy_boxplots.png", lambda p: plot_accuracy_boxplots(results, p, label)),
        ("confusion_matrices.png", lambda p: plot_confusion_matrices(predictions, p, label)),
        ("roc_pr_curves.png", lambda p: plot_roc_pr_curves(predictions, p, label)),
        ("gradient_diagnostics.png", lambda p: plot_gradient_diagnostics(results, p, label)),
        (
            "runtime_comparison.png",
            lambda p: plot_runtime_comparison(results, p, f"{label}: training time per run"),
        ),
    )
    for filename, task in tasks:
        path = figures_dir / filename
        task(path)
        outputs.append(path)
    return outputs
