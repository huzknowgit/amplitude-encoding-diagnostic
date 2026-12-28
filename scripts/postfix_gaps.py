"""Compute full-data QNN-minus-classical balanced-accuracy gaps for the remedy arms.

Recovery (fixed QNN minus baseline QNN) does not show whether the fixed QNN has
caught up with its classical control. This script reads the committed per-sample
logits for the baseline and the three remedy arms, computes balanced accuracy at
fraction 1.0 for each model and seed, and writes the mean quantum-minus-classical
gap in percentage points together with a percentile bootstrap 95% CI across
seeds. The interval is for the mean gap over the ten seeds; it does not treat the
fixed test split as resampled.

    python scripts/postfix_gaps.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]

DATASETS = ("breast_cancer", "heart", "ionosphere", "digits", "fashion_mnist")
ARMS = {
    "baseline": _REPO_ROOT / "outputs" / "final_suite",
    "bias_pad": _REPO_ROOT / "outputs" / "a1_suite" / "bias_pad",
    "positive_orthant": _REPO_ROOT / "outputs" / "a1_suite" / "positive_orthant",
    "reuploading": _REPO_ROOT / "outputs" / "a1_suite" / "reuploading",
}

N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0


def _balanced_accuracy_gap_by_seed(
    frame: pd.DataFrame, qnn: str, classical: str
) -> np.ndarray:
    gaps: list[float] = []
    for _, seed_frame in frame.groupby("seed"):
        qnn_frame = seed_frame[seed_frame["model"] == qnn]
        classical_frame = seed_frame[seed_frame["model"] == classical]
        qnn_score = balanced_accuracy_score(
            qnn_frame["label"].astype(int), (qnn_frame["logit"] > 0).astype(int)
        )
        classical_score = balanced_accuracy_score(
            classical_frame["label"].astype(int),
            (classical_frame["logit"] > 0).astype(int),
        )
        gaps.append(100.0 * (qnn_score - classical_score))
    return np.asarray(gaps, dtype=float)


def balanced_accuracy_gaps(run_dir: Path) -> tuple[float, float, float]:
    """Mean QNN-minus-classical balanced-accuracy gap at full data, with bootstrap CI."""

    predictions = pd.read_csv(run_dir / "predictions.csv")
    predictions = predictions[predictions["fraction"] == 1.0]
    models = predictions["model"].unique().tolist()
    qnn = next(str(model) for model in models if "QNN" in str(model))
    classical = next(str(model) for model in models if "Classical" in str(model))
    gaps = _balanced_accuracy_gap_by_seed(predictions, qnn, classical)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = gaps[rng.integers(0, len(gaps), size=(N_BOOTSTRAP, len(gaps)))].mean(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return float(gaps.mean()), float(ci_low), float(ci_high)


def main() -> int:
    rows = []
    for dataset in DATASETS:
        for arm, root in ARMS.items():
            gap, ci_low, ci_high = balanced_accuracy_gaps(root / dataset)
            rows.append(
                {
                    "dataset": dataset,
                    "arm": arm,
                    "gap_pp": gap,
                    "ci95_low_pp": ci_low,
                    "ci95_high_pp": ci_high,
                }
            )

    gaps = pd.DataFrame(rows)
    out = _REPO_ROOT / "outputs" / "a1_suite" / "analysis" / "postfix_gaps.csv"
    gaps.to_csv(out, index=False, float_format="%.6f")
    for _, row in gaps.iterrows():
        print(
            f"{row['dataset']:16s} {row['arm']:17s} {row['gap_pp']:+6.1f} pp "
            f"[{row['ci95_low_pp']:+.1f}, {row['ci95_high_pp']:+.1f}]"
        )
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
