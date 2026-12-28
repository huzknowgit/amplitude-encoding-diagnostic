"""Balanced-accuracy extended validation (n=15) for the amplitude-encoding diagnostic.

Raw test accuracy is a poor outcome metric on the imbalanced held-out datasets
(e.g. climate-model-crashes is 9%/91%). This script recomputes the diagnostic
validation using **balanced accuracy** (mean of per-class recalls) from the
stored per-sample logits, forms the classical-minus-QNN balanced-accuracy gap per
dataset, and correlates it against the class-mean cosine with the dataset-level
permutation test. It reproduces the headline extended-validation numbers and
writes machine-readable artifacts.

Run after ``run_expanded_suite.py`` has produced the ten baseline arms:

    python scripts/balanced_accuracy_validation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.analysis_diagnostics import (  # noqa: E402
    correlate_diagnostic_outcome_by_dataset,
)

ORIGINAL = {"heart", "breast_cancer", "digits", "fashion_mnist", "ionosphere"}


def _predictions_path(name: str, expanded_root: Path, original_root: Path) -> Path:
    candidate = expanded_root / "baseline" / name / "predictions.csv"
    if candidate.exists():
        return candidate
    return original_root / name / "predictions.csv"


def balanced_accuracy_gap(name: str, expanded_root: Path, original_root: Path) -> float:
    """Classical minus QNN balanced accuracy at fraction 1.0, averaged over seeds."""

    frame = pd.read_csv(_predictions_path(name, expanded_root, original_root))
    frame = frame[frame["fraction"] == 1.0]
    per_model: dict[str, float] = {}
    for model, group in frame.groupby("model"):
        seed_scores = [
            balanced_accuracy_score(
                seed_group["label"].astype(int), (seed_group["logit"] > 0).astype(int)
            )
            for _, seed_group in group.groupby("seed")
        ]
        per_model[str(model)] = float(np.mean(seed_scores))
    qnn = next(m for m in per_model if "QNN" in m or "Amplitude" in m)
    classical = next(m for m in per_model if "Classical" in m)
    return per_model[classical] - per_model[qnn]


def main() -> int:
    expanded_root = _REPO_ROOT / "outputs" / "a1_expanded"
    original_root = _REPO_ROOT / "outputs" / "final_suite"
    diag = pd.read_csv(expanded_root / "diagnostic_table_all15.csv")[
        [
            "dataset",
            "cos_class_means",
            "trace_distance",
            "linear_logreg_cv_accuracy",
            "even_quadratic_logreg_cv_accuracy",
        ]
    ]

    records = []
    for name in diag["dataset"]:
        records.append(
            {
                "dataset": name,
                "fraction": 1.0,
                "gap": balanced_accuracy_gap(name, expanded_root, original_root),
                "set": "original" if name in ORIGINAL else "held_out",
            }
        )
    outcome = pd.DataFrame(records).merge(diag, on="dataset")
    outcome["linear_minus_even_quadratic_probe"] = (
        outcome["linear_logreg_cv_accuracy"]
        - outcome["even_quadratic_logreg_cv_accuracy"]
    )
    outcome = outcome.sort_values("gap", ascending=False)
    outcome.to_csv(expanded_root / "balanced_accuracy_by_dataset.csv", index=False)

    diagnostic_cols = (
        "cos_class_means",
        "trace_distance",
        "even_quadratic_logreg_cv_accuracy",
        "linear_minus_even_quadratic_probe",
    )
    correlations: dict[str, Any] = {
        col: correlate_diagnostic_outcome_by_dataset(outcome, diagnostic_col=col)
        for col in diagnostic_cols
    }
    held_out = outcome[outcome["set"] == "held_out"]
    held_out_correlations = {
        col: correlate_diagnostic_outcome_by_dataset(held_out, diagnostic_col=col)
        for col in diagnostic_cols
    }
    correlations["held_out_10"] = held_out_correlations
    # The two image datasets are the only ones not standardized; check that the
    # pooled association is not driven by them.
    excluding_images = outcome[~outcome["dataset"].isin(["digits", "fashion_mnist"])]
    excluding_images_correlations = {
        col: correlate_diagnostic_outcome_by_dataset(
            excluding_images, diagnostic_col=col
        )
        for col in diagnostic_cols
    }
    correlations["excluding_images_13"] = excluding_images_correlations
    (expanded_root / "balanced_accuracy_correlation.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )

    print(outcome[["dataset", "set", "cos_class_means", "trace_distance", "gap"]].to_string(index=False))
    for label, block in (
        ("all 15", correlations),
        ("held-out 10", held_out_correlations),
        ("excluding images 13", excluding_images_correlations),
    ):
        cos = block["cos_class_means"]
        print(
            f"\nBalanced-accuracy cosine vs gap ({label}): Spearman rho={cos['spearman_rho']:.3f} "
            f"perm p={cos['spearman_perm_p']:.4f} (n={cos['n_datasets']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
