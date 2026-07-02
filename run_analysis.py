"""Statistical analysis + publication figures for a finished experiment run.

Usage:
    python run_analysis.py outputs/<run_dir>            # single-dataset run
    python run_analysis.py outputs/<suite_dir>          # full-suite run

Reads only persisted artifacts (results.csv, histories.csv, predictions.csv),
so it never retrains anything. Writes, per dataset:

    statistical_analysis.csv   paired t / Wilcoxon / bootstrap CI / Cohen's d_z
    auc_per_seed.csv           ROC AUC per (model, fraction, seed)
    statistical_report.md      conservative written summary
    figures/*.png              publication figures

and, for suites, cross-dataset aggregates in the root directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qnn_vs_classical.analysis import (
    paired_statistics,
    per_seed_auc,
    write_statistical_report,
)
from qnn_vs_classical.figures import (
    generate_run_figures,
    plot_difference_heatmap,
    plot_runtime_comparison,
)


def analyze_single_run(run_dir: Path) -> pd.DataFrame:
    """Analyze one dataset directory; returns its statistics table."""

    results = pd.read_csv(run_dir / "results.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")

    statistics = paired_statistics(results)
    statistics.to_csv(run_dir / "statistical_analysis.csv", index=False)

    auc_table = per_seed_auc(predictions)
    auc_table.to_csv(run_dir / "auc_per_seed.csv", index=False)

    write_statistical_report(statistics, auc_table, run_dir / "statistical_report.md")
    figures = generate_run_figures(run_dir)

    print(f"[{run_dir.name}] statistics + {len(figures)} figures written to {run_dir}")
    return statistics


def analyze_suite(root_dir: Path) -> None:
    """Analyze every dataset subdirectory plus cross-dataset aggregates."""

    dataset_dirs = sorted(
        child
        for child in root_dir.iterdir()
        if child.is_dir() and (child / "results.csv").exists()
    )
    if not dataset_dirs:
        raise FileNotFoundError(f"No dataset run directories found under {root_dir}")

    statistics_frames = []
    results_frames = []
    for dataset_dir in dataset_dirs:
        statistics_frames.append(analyze_single_run(dataset_dir))
        results_frames.append(pd.read_csv(dataset_dir / "results.csv"))

    combined_statistics = pd.concat(statistics_frames, ignore_index=True)
    combined_statistics.to_csv(root_dir / "statistical_analysis.csv", index=False)

    combined_results = pd.concat(results_frames, ignore_index=True)
    combined_auc = pd.concat(
        [pd.read_csv(d / "auc_per_seed.csv") for d in dataset_dirs], ignore_index=True
    )
    write_statistical_report(
        combined_statistics, combined_auc, root_dir / "statistical_report.md"
    )

    figures_dir = root_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    plot_difference_heatmap(combined_statistics, figures_dir / "difference_heatmap.png")
    plot_runtime_comparison(
        combined_results,
        figures_dir / "runtime_comparison.png",
        "Training time per run across datasets",
    )
    print(f"[suite] cross-dataset statistics + figures written to {root_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Finished run directory under outputs/")
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory {run_dir} does not exist.")

    if (run_dir / "results.csv").exists():
        analyze_single_run(run_dir)
    elif (run_dir / "suite_config.json").exists() or any(
        (child / "results.csv").exists() for child in run_dir.iterdir() if child.is_dir()
    ):
        analyze_suite(run_dir)
    else:
        raise FileNotFoundError(
            f"{run_dir} contains neither results.csv nor dataset subdirectories."
        )


if __name__ == "__main__":
    main()
