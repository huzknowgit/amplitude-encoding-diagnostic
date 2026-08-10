"""Null-calibrated class-mean trace distance (A2 Phase 1B).

The absolute trace-distance cutoff (``T < 0.3``) used by the A1 go/no-go rule does
not transfer out-of-sample, because the scale of ``T`` depends on the encoding
dimension: climate-model-crashes has a class-mean cosine of -1.00 (maximally
antipodal) yet ``T = 0.34``, above the cutoff, and is missed. The A1 held-out
evaluation is therefore high-precision but low-recall (three false negatives:
diabetes, spambase, climate_crashes).

This script replaces the absolute cutoff with a *dataset-relative* one. For each
dataset we build a null distribution of ``T`` by permuting the class labels while
holding the encoded design matrix and the class sizes fixed, then report where the
observed ``T`` sits in that null as a z-score and a left-tail percentile. A dataset
whose ``T`` is low *relative to its own null* has an encoding problem regardless of
the absolute scale of ``T`` at its dimension.

The label-permutation null holds fixed everything that sets the scale of ``T`` --
encoding dimension, sample count, class balance, and the overall spread of the
encoded data -- and destroys only the association between the labels and the
geometry. It is therefore the natural reference for "is this ``T`` small *for this
dataset*".

Writes to ``outputs/a1_expanded/``:

- ``null_calibrated_trace_distance.csv`` -- per-dataset observed/null/z/percentile
- ``null_calibrated_correlation.json`` -- dataset-level Spearman correlations
  against the balanced-accuracy gap, for z-score vs raw ``T`` vs cosine
- ``null_calibrated_rule.json`` -- frozen-threshold binary rule, calibrated on the
  original five datasets and evaluated on the ten held-out ones

Run (no new training compute required; reads the committed suite outputs):

    python scripts/null_calibrated_trace_distance.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.analysis_diagnostics import (  # noqa: E402
    _permutation_p_value,
    _spearman_stat,
)
from qnn_vs_classical.datasets import ALL_DATASETS, load_dataset  # noqa: E402
from qnn_vs_classical.diagnostics import class_mean_trace_distance  # noqa: E402

ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")

# Number of label permutations forming the per-dataset null.
N_NULL = 1000
NULL_SEED = 20260724

# A1's frozen absolute rule, for side-by-side comparison.
A1_T_CUTOFF = 0.30
A1_PROBE_CUTOFF = 0.85


def _trace_distance_from_masks(
    gram_all: np.ndarray,
    X: np.ndarray,
    minority_index: np.ndarray,
    n_minority: int,
    n_majority: int,
    minority_is_zero: bool,
) -> float:
    """``T`` for one label assignment, given a precomputed full Gram matrix.

    ``rho_0 - rho_1`` is a weighted second-moment matrix, so it can be assembled
    from the (fixed) full ``X^T X`` and the (varying) minority-class block alone:

        rho_0 - rho_1 = (1/n_0 + 1/n_1) * S_0 - (1/n_1) * X^T X

    where ``S_0`` sums the outer products of the class-0 rows. Building only the
    smaller class block keeps the per-permutation cost proportional to the
    minority count rather than the full sample count.
    """

    block = X[minority_index]
    scatter_minority = block.T @ block
    if minority_is_zero:
        n_zero, n_one = n_minority, n_majority
        scatter_zero = scatter_minority
    else:
        n_zero, n_one = n_majority, n_minority
        scatter_zero = gram_all - scatter_minority
    difference = (1.0 / n_zero + 1.0 / n_one) * scatter_zero - gram_all / n_one
    eigenvalues = np.linalg.eigvalsh(difference)
    return 0.5 * float(np.abs(eigenvalues).sum())


def null_calibrate(name: str) -> dict[str, float | str | int]:
    """Observed ``T`` plus its label-permutation null for one dataset."""

    bundle = load_dataset(name)
    X = np.asarray(bundle.X_train, dtype=np.float64)
    y = np.asarray(bundle.y_train).astype(int)

    observed = class_mean_trace_distance(X, y)

    n_zero = int((y == 0).sum())
    n_one = int((y == 1).sum())
    minority_is_zero = n_zero <= n_one
    n_minority = n_zero if minority_is_zero else n_one
    n_majority = n_one if minority_is_zero else n_zero

    gram_all = X.T @ X
    n_samples = X.shape[0]

    # Sanity check: the fast path must reproduce the reference implementation.
    true_minority = np.flatnonzero(y == (0 if minority_is_zero else 1))
    fast_observed = _trace_distance_from_masks(
        gram_all, X, true_minority, n_minority, n_majority, minority_is_zero
    )
    if not np.isclose(fast_observed, observed, atol=1e-9):
        raise AssertionError(
            f"{name}: fast trace-distance path {fast_observed!r} disagrees with "
            f"reference {observed!r}"
        )

    rng = np.random.default_rng(NULL_SEED)
    null = np.empty(N_NULL, dtype=np.float64)
    for index in range(N_NULL):
        permuted_minority = rng.choice(n_samples, size=n_minority, replace=False)
        null[index] = _trace_distance_from_masks(
            gram_all, X, permuted_minority, n_minority, n_majority, minority_is_zero
        )

    null_mean = float(null.mean())
    null_std = float(null.std(ddof=1))
    z_score = (observed - null_mean) / null_std if null_std > 0 else float("nan")
    # Left-tail: how extreme-low is the observed T within its own null?
    percentile = float((null <= observed).mean())

    return {
        "dataset": name,
        "set": "original" if name in ORIGINAL else "held_out",
        "n_train": n_samples,
        "encoded_dim": int(X.shape[1]),
        "n_qubits": int(bundle.n_qubits),
        "trace_distance": float(observed),
        "null_mean": null_mean,
        "null_std": null_std,
        "trace_distance_z": float(z_score),
        "null_left_tail": percentile,
    }


def _correlation(frame: pd.DataFrame, column: str) -> dict[str, float | str | int]:
    x = frame[column].to_numpy(dtype=float)
    y = frame["gap"].to_numpy(dtype=float)
    rho = _spearman_stat(x, y)
    p_value, method = _permutation_p_value(
        x, y, rho, _spearman_stat, n_permutations=100_000, seed=0, max_exact_n=8
    )
    return {
        "predictor": column,
        "n_datasets": int(len(frame)),
        "spearman_rho": float(rho),
        "permutation_p": float(p_value),
        "method": method,
    }


def _evaluate_rule(frame: pd.DataFrame, flag_column: str) -> dict[str, object]:
    """Precision/recall of a binary NO-GO flag against the observed outcome.

    "Failure" is defined exactly as in A1's held-out evaluation: the classical
    model beats the QNN by more than 5 balanced-accuracy points at fraction 1.0.
    """

    failed = frame["gap"] > 0.05
    flagged = frame[flag_column]
    true_positive = int((flagged & failed).sum())
    false_positive = int((flagged & ~failed).sum())
    false_negative = int((~flagged & failed).sum())
    true_negative = int((~flagged & ~failed).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else float("nan")
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else float("nan")
    return {
        "rule": flag_column,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "correct": int(true_positive + true_negative),
        "total": int(len(frame)),
        "missed": sorted(frame.loc[~flagged & failed, "dataset"].tolist()),
        "false_alarms": sorted(frame.loc[flagged & ~failed, "dataset"].tolist()),
    }


def main() -> None:
    output_dir = _REPO_ROOT / "outputs" / "a1_expanded"
    outcome = pd.read_csv(output_dir / "balanced_accuracy_by_dataset.csv")
    diagnostics = pd.read_csv(output_dir / "diagnostic_table_all15.csv")

    print(f"Null-calibrating trace distance over {len(ALL_DATASETS)} datasets "
          f"({N_NULL} label permutations each)...")
    rows = []
    for name in ALL_DATASETS:
        row = null_calibrate(name)
        rows.append(row)
        print(
            f"  {row['dataset']:<18} d={row['encoded_dim']:>3}  "
            f"T={row['trace_distance']:.3f}  null={row['null_mean']:.3f}"
            f"+-{row['null_std']:.3f}  z={row['trace_distance_z']:+.2f}  "
            f"left-tail={row['null_left_tail']:.3f}"
        )

    table = pd.DataFrame(rows)

    # Cross-check the observed T against the committed diagnostic table.
    merged_check = table.merge(
        diagnostics[["dataset", "trace_distance"]], on="dataset", suffixes=("", "_ref")
    )
    drift = (merged_check["trace_distance"] - merged_check["trace_distance_ref"]).abs().max()
    print(f"\nMax |T - committed T| across datasets: {drift:.2e}")
    if drift > 1e-6:
        raise AssertionError(
            "Recomputed trace distances disagree with diagnostic_table_all15.csv; "
            "the dataset loaders or split settings have drifted."
        )

    frame = table.merge(
        outcome[["dataset", "gap"]], on="dataset", how="inner"
    ).merge(
        diagnostics[["dataset", "cos_class_means", "linear_logreg_cv_accuracy"]],
        on="dataset",
        how="inner",
    )
    table.to_csv(output_dir / "null_calibrated_trace_distance.csv", index=False)

    correlations = {
        "outcome": "classical-minus-QNN balanced-accuracy gap at fraction 1.0",
        "n_null_permutations": N_NULL,
        "predictors": [
            _correlation(frame, "trace_distance_z"),
            _correlation(frame, "null_left_tail"),
            _correlation(frame, "trace_distance"),
            _correlation(frame, "cos_class_means"),
        ],
    }
    (output_dir / "null_calibrated_correlation.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )

    print("\nDataset-level Spearman vs balanced-accuracy gap (n=15):")
    for entry in correlations["predictors"]:
        print(
            f"  {entry['predictor']:<22} rho={entry['spearman_rho']:+.3f}  "
            f"perm p={entry['permutation_p']:.4f}  [{entry['method']}]"
        )

    # --- Binary rule: calibrate on the original five, evaluate on the held-out ten.
    original = frame[frame["set"] == "original"]
    held_out = frame[frame["set"] == "held_out"]

    # A1's frozen absolute rule, for reference.
    frame["flag_absolute"] = (frame["trace_distance"] < A1_T_CUTOFF) & (
        frame["linear_logreg_cv_accuracy"] > A1_PROBE_CUTOFF
    )

    # Null-calibrated rule: the z-cutoff is chosen on the ORIGINAL FIVE ONLY --
    # the most permissive threshold that still flags no cleared calibration
    # dataset -- then frozen and applied to the held-out ten.
    cleared_original = original.loc[original["gap"] <= 0.05, "trace_distance_z"]
    z_cutoff = float(cleared_original.min()) if len(cleared_original) else 0.0
    frame["flag_null_calibrated"] = (frame["trace_distance_z"] < z_cutoff) & (
        frame["linear_logreg_cv_accuracy"] > A1_PROBE_CUTOFF
    )

    rule = {
        "failure_definition": "balanced-accuracy gap > 0.05 at fraction 1.0",
        "absolute_rule": {
            "T_cutoff": A1_T_CUTOFF,
            "probe_cutoff": A1_PROBE_CUTOFF,
            "held_out": _evaluate_rule(frame[frame["set"] == "held_out"], "flag_absolute"),
            "all15": _evaluate_rule(frame, "flag_absolute"),
        },
        "null_calibrated_rule": {
            "z_cutoff": z_cutoff,
            "z_cutoff_source": "min z among cleared original-five datasets; frozen before held-out evaluation",
            "probe_cutoff": A1_PROBE_CUTOFF,
            "held_out": _evaluate_rule(frame[frame["set"] == "held_out"], "flag_null_calibrated"),
            "all15": _evaluate_rule(frame, "flag_null_calibrated"),
        },
    }
    (output_dir / "null_calibrated_rule.json").write_text(
        json.dumps(rule, indent=2), encoding="utf-8"
    )

    print(f"\nFrozen z-cutoff from original five: {z_cutoff:+.3f}")
    for label, key in (("A1 absolute rule", "absolute_rule"), ("Null-calibrated rule", "null_calibrated_rule")):
        held = rule[key]["held_out"]
        print(
            f"  {label:<22} held-out: {held['correct']}/{held['total']} correct, "
            f"precision={held['precision']:.2f}, recall={held['recall']:.2f}, "
            f"missed={held['missed']}, false alarms={held['false_alarms']}"
        )

    frame.to_csv(output_dir / "null_calibrated_outcome_table.csv", index=False)
    print(f"\nWrote artifacts to {output_dir}")


if __name__ == "__main__":
    main()
