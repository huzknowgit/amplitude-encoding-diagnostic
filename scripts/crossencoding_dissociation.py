"""Cross-encoding dissociation test (A2 Phase 2).

The standing objection to the A1 diagnostic is a confound: does the class-mean
cosine predict QNN failure *because of the amplitude encoding's rho(x) = rho(-x)
symmetry*, or does it merely track "this dataset is hard for a small QNN"? A1
records this as Limitation 7 and cannot settle it, because every arm in A1 uses the
same static amplitude encoding.

This script settles it by re-running the same datasets, the same paired protocol and
the same parameter-matched classical control under **data re-uploading**, whose
features enter through rotation angles and which is therefore *not* an even function
of the input and not bound by the amplitude symmetry.

Three quantities are reported, each dataset-level over n=15 with a permutation test:

1. cosine vs the amplitude-encoding gap -- the A1 headline (expected: strong).
2. cosine vs the re-uploading gap -- the falsification test. If the cosine is
   really measuring generic dataset difficulty it should predict here too; if it is
   measuring an *encoding* pathology it should not.
3. cosine vs the recovery, (amplitude gap - re-uploading gap) -- the constructive
   version of the same claim. If the cosine predicts how much switching encoding
   *buys*, the pathology is encoding-specific by construction.

A clean dissociation is (1) significant, (2) not significant, (3) significant.

Requires the re-uploading arms: outputs/a1_suite/reuploading (original five, already
committed) and outputs/a1_expanded/reuploading (held-out ten, produced by
scripts/run_crossencoding_arm.sh).

    python scripts/crossencoding_dissociation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.analysis_diagnostics import (  # noqa: E402
    _permutation_p_value,
    _spearman_stat,
)

ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")


def _balanced_gap(predictions_path: Path) -> float:
    """Classical minus QNN balanced accuracy at fraction 1.0, averaged over seeds."""

    frame = pd.read_csv(predictions_path)
    frame = frame[frame["fraction"] == 1.0]
    if frame.empty:
        raise ValueError(f"No fraction-1.0 rows in {predictions_path}")
    per_model: dict[str, float] = {}
    for model, group in frame.groupby("model"):
        seed_scores = [
            balanced_accuracy_score(
                seed_group["label"].astype(int), (seed_group["logit"] > 0).astype(int)
            )
            for _, seed_group in group.groupby("seed")
        ]
        per_model[str(model)] = float(np.mean(seed_scores))
    qnn = next(m for m in per_model if "QNN" in m or "Amplitude" in m or "Reupload" in m)
    classical = next(m for m in per_model if "Classical" in m)
    return per_model[classical] - per_model[qnn]


def _reuploading_predictions(name: str) -> Path:
    """Locate the re-uploading predictions for one dataset."""

    candidates = [
        _REPO_ROOT / "outputs" / "a1_expanded" / "reuploading" / name / "predictions.csv",
        _REPO_ROOT / "outputs" / "a1_suite" / "reuploading" / name / "predictions.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No re-uploading predictions for {name!r}; looked in "
        + ", ".join(str(c.parent) for c in candidates)
    )


def _correlation(frame: pd.DataFrame, predictor: str, outcome: str) -> dict[str, object]:
    x = frame[predictor].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    rho = _spearman_stat(x, y)
    p_value, method = _permutation_p_value(
        x, y, rho, _spearman_stat, n_permutations=100_000, seed=0, max_exact_n=8
    )
    return {
        "predictor": predictor,
        "outcome": outcome,
        "n_datasets": int(len(frame)),
        "spearman_rho": float(rho),
        "permutation_p": float(p_value),
        "method": method,
    }


def main() -> int:
    expanded = _REPO_ROOT / "outputs" / "a1_expanded"
    amplitude = pd.read_csv(expanded / "balanced_accuracy_by_dataset.csv")

    rows = []
    missing = []
    for _, record in amplitude.iterrows():
        name = str(record["dataset"])
        try:
            path = _reuploading_predictions(name)
        except FileNotFoundError:
            missing.append(name)
            continue
        rows.append(
            {
                "dataset": name,
                "set": record["set"],
                "cos_class_means": float(record["cos_class_means"]),
                "trace_distance": float(record["trace_distance"]),
                "gap_amplitude": float(record["gap"]),
                "gap_reuploading": _balanced_gap(path),
            }
        )

    if missing:
        print(f"WARNING: no re-uploading arm yet for {len(missing)}: {sorted(missing)}")
    if not rows:
        print("No re-uploading arms found; run scripts/run_crossencoding_arm.sh first.")
        return 1

    frame = pd.DataFrame(rows)
    frame["recovery"] = frame["gap_amplitude"] - frame["gap_reuploading"]
    frame = frame.sort_values("gap_amplitude", ascending=False)
    frame.to_csv(expanded / "crossencoding_dissociation.csv", index=False)

    print(
        frame[
            [
                "dataset",
                "set",
                "cos_class_means",
                "gap_amplitude",
                "gap_reuploading",
                "recovery",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v: .4f}")
    )

    results = {
        "n_datasets": int(len(frame)),
        "missing_reuploading_arms": sorted(missing),
        "tests": [
            _correlation(frame, "cos_class_means", "gap_amplitude"),
            _correlation(frame, "cos_class_means", "gap_reuploading"),
            _correlation(frame, "cos_class_means", "recovery"),
            _correlation(frame, "trace_distance", "gap_amplitude"),
            _correlation(frame, "trace_distance", "gap_reuploading"),
        ],
    }
    (expanded / "crossencoding_dissociation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print(f"\nDataset-level Spearman, n={len(frame)}:")
    for test in results["tests"]:
        print(
            f"  {test['predictor']:<16} vs {test['outcome']:<16} "
            f"rho={test['spearman_rho']:+.3f}  perm p={test['permutation_p']:.4f}"
        )

    amplitude_test, reuploading_test, recovery_test = results["tests"][:3]
    clean = (
        amplitude_test["permutation_p"] < 0.05
        and reuploading_test["permutation_p"] >= 0.05
        and recovery_test["permutation_p"] < 0.05
    )
    print(
        "\nDISSOCIATION: "
        + (
            "CLEAN -- cosine predicts the amplitude gap and the recovery, but not the "
            "re-uploading gap. The pathology is encoding-specific."
            if clean
            else "NOT clean on all three criteria; read the numbers above before "
            "claiming anything."
        )
    )
    print(f"\nWrote artifacts to {expanded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
