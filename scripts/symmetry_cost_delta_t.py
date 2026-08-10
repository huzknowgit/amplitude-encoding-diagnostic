"""Symmetry-breaking cost ΔT as an encoding-failure predictor (A2 Phase 1B').

Phase 1B showed that calibrating the class-mean trace distance ``T`` against a
label-permutation null fails, because that null destroys all class signal and so
measures "is there class structure" rather than "is the encoding collapsing
structure that exists". This script tests the better-motivated normalizer.

``bias_pad`` appends a constant feature after standardization, which places every
encoded point in a common half-space and therefore *breaks* the ρ(x) = ρ(−x)
invariance while leaving the information content otherwise intact. The quantity

    ΔT = T(bias_pad-remedied data) − T(raw data)

is therefore a direct estimate of *how much the antipodal symmetry is costing on
this particular dataset*: it is large when removing the symmetry unlocks
distinguishability that the raw encoding was folding away, and near zero when the
symmetry was not the binding constraint. Unlike raw ``T`` it is a within-dataset
difference, so it is far less sensitive to the absolute scale of ``T``.

Evaluated honestly: the decision threshold is calibrated on the five original
datasets only, then frozen and applied to the ten held-out datasets. A1 already
flags Δcos as a post-hoc (HARKing) quantity, so the same discipline is applied
here and the held-out numbers are the ones that count.

Writes to ``outputs/a1_expanded/``:

- ``symmetry_cost_delta_t.csv`` -- per-dataset T, post-remedy T, ΔT, Δcos
- ``symmetry_cost_correlation.json`` -- dataset-level Spearman vs the gap
- ``symmetry_cost_rule.json`` -- frozen-threshold rule, held-out evaluation

Diagnostics only; no training compute:

    python scripts/symmetry_cost_delta_t.py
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
from qnn_vs_classical.diagnostics import (  # noqa: E402
    class_mean_cosine,
    class_mean_trace_distance,
)

ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")

# A1's failure definition, unchanged.
FAILURE_GAP = 0.05
A1_PROBE_CUTOFF = 0.85


def symmetry_cost(name: str) -> dict[str, float | str | int]:
    """Baseline and bias_pad diagnostics for one dataset."""

    baseline = load_dataset(name)
    remedied = load_dataset(name, preprocessing_variant="bias_pad")

    x_base = np.asarray(baseline.X_train, dtype=np.float64)
    y_base = np.asarray(baseline.y_train).astype(int)
    x_remedy = np.asarray(remedied.X_train, dtype=np.float64)
    y_remedy = np.asarray(remedied.y_train).astype(int)

    if not np.array_equal(y_base, y_remedy):
        raise AssertionError(
            f"{name}: bias_pad changed the training label order; dT would not be paired."
        )

    t_base = class_mean_trace_distance(x_base, y_base)
    t_remedy = class_mean_trace_distance(x_remedy, y_remedy)
    cos_base = class_mean_cosine(x_base, y_base)
    cos_remedy = class_mean_cosine(x_remedy, y_remedy)

    return {
        "dataset": name,
        "set": "original" if name in ORIGINAL else "held_out",
        "encoded_dim": int(x_base.shape[1]),
        "encoded_dim_bias_pad": int(x_remedy.shape[1]),
        "trace_distance": float(t_base),
        "trace_distance_bias_pad": float(t_remedy),
        "delta_t": float(t_remedy - t_base),
        "ratio_t": float(t_remedy / t_base) if t_base > 0 else float("nan"),
        "cos_class_means": float(cos_base),
        "cos_class_means_bias_pad": float(cos_remedy),
        "delta_cos": float(cos_remedy - cos_base),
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
    failed = frame["gap"] > FAILURE_GAP
    flagged = frame[flag_column]
    tp = int((flagged & failed).sum())
    fp = int((flagged & ~failed).sum())
    fn = int((~flagged & failed).sum())
    tn = int((~flagged & ~failed).sum())
    return {
        "rule": flag_column,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "correct": tp + tn,
        "total": int(len(frame)),
        "missed": sorted(frame.loc[~flagged & failed, "dataset"].tolist()),
        "false_alarms": sorted(frame.loc[flagged & ~failed, "dataset"].tolist()),
    }


def main() -> None:
    output_dir = _REPO_ROOT / "outputs" / "a1_expanded"
    outcome = pd.read_csv(output_dir / "balanced_accuracy_by_dataset.csv")

    print("Computing symmetry-breaking cost dT = T(bias_pad) - T(raw)...")
    rows = [symmetry_cost(name) for name in ALL_DATASETS]
    table = pd.DataFrame(rows)
    for row in rows:
        print(
            f"  {row['dataset']:<18} d={row['encoded_dim']:>3}->{row['encoded_dim_bias_pad']:<3} "
            f"T={row['trace_distance']:.3f}->{row['trace_distance_bias_pad']:.3f}  "
            f"dT={row['delta_t']:+.3f}  ratio={row['ratio_t']:.2f}  "
            f"dcos={row['delta_cos']:+.3f}"
        )

    frame = table.merge(outcome[["dataset", "gap"]], on="dataset", how="inner")
    if len(frame) != len(ALL_DATASETS):
        raise AssertionError("Outcome join dropped datasets; check name alignment.")
    table.to_csv(output_dir / "symmetry_cost_delta_t.csv", index=False)

    correlations = {
        "outcome": "classical-minus-QNN balanced-accuracy gap at fraction 1.0",
        "predictors": [
            _correlation(frame, "delta_t"),
            _correlation(frame, "ratio_t"),
            _correlation(frame, "delta_cos"),
            _correlation(frame, "trace_distance"),
            _correlation(frame, "cos_class_means"),
        ],
    }
    (output_dir / "symmetry_cost_correlation.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )

    print("\nDataset-level Spearman vs balanced-accuracy gap (n=15):")
    for entry in correlations["predictors"]:
        print(
            f"  {entry['predictor']:<22} rho={entry['spearman_rho']:+.3f}  "
            f"perm p={entry['permutation_p']:.4f}"
        )

    # Held-out split correlations: does ΔT survive out-of-sample on its own?
    held_out_frame = frame[frame["set"] == "held_out"]
    held_out_correlations = [
        _correlation(held_out_frame, column)
        for column in ("delta_t", "ratio_t", "cos_class_means")
    ]
    correlations["held_out_only"] = held_out_correlations
    (output_dir / "symmetry_cost_correlation.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )
    print("\nHeld-out ten only:")
    for entry in held_out_correlations:
        print(
            f"  {entry['predictor']:<22} rho={entry['spearman_rho']:+.3f}  "
            f"perm p={entry['permutation_p']:.4f}"
        )

    # --- Frozen binary rule, calibrated on the original five only.
    original = frame[frame["set"] == "original"]
    cleared_original = original.loc[original["gap"] <= FAILURE_GAP, "delta_t"]
    # Most permissive cutoff that still clears every correctly-cleared calibration
    # dataset: flag when ΔT exceeds the largest ΔT seen among cleared datasets.
    delta_cutoff = float(cleared_original.max()) if len(cleared_original) else 0.0

    frame["flag_delta_t"] = frame["delta_t"] > delta_cutoff
    frame["flag_delta_t_and_probe"] = frame["flag_delta_t"]

    rule = {
        "failure_definition": f"balanced-accuracy gap > {FAILURE_GAP} at fraction 1.0",
        "delta_t_cutoff": delta_cutoff,
        "cutoff_source": "max ΔT among cleared original-five datasets; frozen before held-out evaluation",
        "calibration_five": _evaluate_rule(original.assign(flag_delta_t=original["delta_t"] > delta_cutoff), "flag_delta_t"),
        "held_out_ten": _evaluate_rule(frame[frame["set"] == "held_out"], "flag_delta_t"),
        "all_fifteen": _evaluate_rule(frame, "flag_delta_t"),
    }
    (output_dir / "symmetry_cost_rule.json").write_text(
        json.dumps(rule, indent=2), encoding="utf-8"
    )

    print(f"\nFrozen dT cutoff from original five: {delta_cutoff:+.4f}")
    for label, key in (
        ("calibration five", "calibration_five"),
        ("held-out ten", "held_out_ten"),
        ("all fifteen", "all_fifteen"),
    ):
        entry = rule[key]
        print(
            f"  {label:<18} {entry['correct']}/{entry['total']} correct, "
            f"precision={entry['precision']:.2f}, recall={entry['recall']:.2f}, "
            f"missed={entry['missed']}, false alarms={entry['false_alarms']}"
        )

    frame.to_csv(output_dir / "symmetry_cost_outcome_table.csv", index=False)
    print(f"\nWrote artifacts to {output_dir}")


if __name__ == "__main__":
    main()
