"""Run the extended (n=15) diagnostic-validation suite.

This is the compute core of the "ambitious path": it grows the diagnostic
validation from the original five datasets to fifteen so the class-mean
diagnostic can be correlated with the QNN/classical accuracy gap at a
dataset-level sample size large enough to test significance honestly, and so the
*frozen* decision thresholds (tuned on the original five) can be validated
prospectively on ten datasets they never saw.

Steps:
  1. Compute pre-training diagnostics for the ten extended OpenML datasets.
  2. Run the baseline amplitude-QNN vs classical experiment on each.
  3. Combine with the committed original-five baseline suite and report the
     dataset-level diagnostic<->outcome correlation with a dataset-permutation
     p-value (the honest headline significance test, replacing the previously
     pseudo-replicated n=25 statistic).

Designed to run on Kaggle (free CPU/GPU sessions; enable Internet for OpenML).
Example::

    python scripts/run_expanded_suite.py \
        --output-dir outputs/a1_expanded --seeds 10 --epochs 80 --device cpu

Use ``--fractions 1.0`` (default) for the cheapest run that still yields the
headline correlation; pass more fractions for full data-efficiency curves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical import ExperimentConfig, run_experiment  # noqa: E402
from qnn_vs_classical.analysis_diagnostics import (  # noqa: E402
    _load_suite_results,
    correlate_diagnostic_outcome_by_dataset,
    dataset_level_outcome,
    diagnostic_outcome_table,
)
from qnn_vs_classical.datasets import EXTENDED_DATASETS, load_dataset  # noqa: E402
from qnn_vs_classical.diagnostics import encoding_diagnostics  # noqa: E402

DIAG_COLUMNS = (
    "dataset",
    "cos_class_means",
    "trace_distance",
    "helstrom_ceiling",
    "linear_logreg_cv_accuracy",
    "even_quadratic_logreg_cv_accuracy",
)


def compute_extended_diagnostics(out_csv: Path) -> pd.DataFrame:
    """Compute and save the pre-training diagnostic table for the extended 10."""

    rows = []
    for name in EXTENDED_DATASETS:
        bundle = load_dataset(name)
        rows.append({"dataset": name, **encoding_diagnostics(bundle)})
        print(f"  diagnostics: {name}")
    frame = pd.DataFrame(rows, columns=list(DIAG_COLUMNS))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    return frame


def run_baselines(
    out_root: Path,
    *,
    fractions: tuple[float, ...],
    seeds: int,
    epochs: int,
    device: str,
) -> None:
    """Run baseline amplitude-QNN vs classical for each extended dataset."""

    for name in EXTENDED_DATASETS:
        target = out_root / name
        if (target / "results.csv").exists():
            print(f"  baseline: {name} (already present, skipping)")
            continue
        print(f"  baseline: {name} (running)")
        config = ExperimentConfig(
            dataset=name,
            fractions=tuple(fractions),
            seeds=tuple(range(seeds)),
            epochs=epochs,
            device=device,
            save_checkpoints=False,
            output_dir=target,
        )
        run_experiment(config)


def combine_and_correlate(
    original_suite: Path,
    original_diag: Path,
    extended_suite: Path,
    extended_diag: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    """Merge original-5 + extended-10 and compute the dataset-level correlation."""

    original_results = _load_suite_results(original_suite)
    extended_results = _load_suite_results(extended_suite)
    combined_results = pd.concat([original_results, extended_results], ignore_index=True)

    original_diag_df = pd.read_csv(original_diag)
    combined_diag = pd.concat([original_diag_df, extended_diag], ignore_index=True)
    combined_diag = combined_diag.drop_duplicates(subset="dataset", keep="first")
    combined_diag.to_csv(output_dir / "diagnostic_table_all15.csv", index=False)

    outcome = diagnostic_outcome_table(combined_results, combined_diag)
    outcome.to_csv(output_dir / "diagnostic_outcome_table_all15.csv", index=False)
    dataset_level_outcome(outcome).to_csv(
        output_dir / "diagnostic_outcome_by_dataset_all15.csv", index=False
    )

    correlations = {
        col: correlate_diagnostic_outcome_by_dataset(outcome, diagnostic_col=col)
        for col in ("cos_class_means", "trace_distance")
    }
    (output_dir / "diagnostic_correlation_all15.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )
    return correlations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/a1_expanded"))
    parser.add_argument(
        "--original-suite", type=Path, default=Path("outputs/final_suite")
    )
    parser.add_argument("--fractions", nargs="+", type=float, default=[1.0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Only (re)compute diagnostics and the correlation from existing runs.",
    )
    args = parser.parse_args(argv)

    output_dir: Path = args.output_dir
    baseline_root = output_dir / "baseline"
    baseline_root.mkdir(parents=True, exist_ok=True)

    print("[1/3] Computing extended diagnostics...")
    extended_diag = compute_extended_diagnostics(output_dir / "diagnostic_table_extended.csv")

    if not args.skip_experiments:
        print("[2/3] Running baseline experiments (this is the compute)...")
        run_baselines(
            baseline_root,
            fractions=tuple(args.fractions),
            seeds=args.seeds,
            epochs=args.epochs,
            device=args.device,
        )
    else:
        print("[2/3] Skipping experiments (--skip-experiments).")

    print("[3/3] Combining with original 5 and correlating (n=15)...")
    correlations = combine_and_correlate(
        args.original_suite,
        args.original_suite / "diagnostic_table.csv",
        baseline_root,
        extended_diag,
        output_dir,
    )

    print("\n=== Dataset-level correlation over all 15 datasets ===")
    print(json.dumps(correlations, indent=2))
    cos = correlations["cos_class_means"]
    print(
        f"\nHeadline: cosine vs gap  rho={cos['spearman_rho']:.3f}  "
        f"perm p={cos['spearman_perm_p']:.4g}  (n={cos['n_datasets']} datasets)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
