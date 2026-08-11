"""Analyse the angle-vs-amplitude encoding contrast (A2 Phase 2b).

Unlike the re-uploading comparison, this contrast changes *only* the data-loading
step: ``AngleQNN`` and ``AmplitudeQNN`` share the same variational ansatz and see
the same feature matrix. If the class-mean cosine measures an amplitude-encoding
pathology rather than generic dataset difficulty, it should predict the
classical-minus-QNN gap in the amplitude arm and not in the angle arm.

Reports the same three dataset-level tests as the re-uploading analysis, plus a
paired Wilcoxon test on the per-dataset gap difference (the arms are paired by
construction, which the correlation ignores).

    python scripts/angle_dissociation_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.analysis_diagnostics import (  # noqa: E402
    _permutation_p_value,
    _spearman_stat,
)


def _correlation(frame: pd.DataFrame, predictor: str, outcome: str) -> dict:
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
    root = _REPO_ROOT / "outputs" / "a2_angle"
    frame = pd.read_csv(root / "angle_vs_amplitude_svd8.csv")
    frame["recovery"] = frame["gap_amplitude"] - frame["gap_angle"]
    frame = frame.sort_values("gap_amplitude", ascending=False)

    print(
        frame[
            ["dataset", "set", "cos_class_means", "gap_amplitude", "gap_angle", "recovery"]
        ].to_string(index=False, float_format=lambda v: f"{v: .4f}")
    )

    tests = [
        _correlation(frame, "cos_class_means", "gap_amplitude"),
        _correlation(frame, "cos_class_means", "gap_angle"),
        _correlation(frame, "cos_class_means", "recovery"),
        _correlation(frame, "trace_distance", "gap_amplitude"),
        _correlation(frame, "trace_distance", "gap_angle"),
    ]

    print(f"\nDataset-level Spearman, n={len(frame)}:")
    for t in tests:
        print(
            f"  {t['predictor']:<16} vs {t['outcome']:<14} "
            f"rho={t['spearman_rho']:+.3f}  perm p={t['permutation_p']:.4f}"
        )

    # The two arms are paired by dataset; the correlation test ignores that.
    amp = frame["gap_amplitude"].to_numpy(float)
    ang = frame["gap_angle"].to_numpy(float)
    wilcoxon = stats.wilcoxon(amp, ang)
    paired = {
        "mean_gap_amplitude": float(amp.mean()),
        "mean_gap_angle": float(ang.mean()),
        "mean_recovery_pp": float((amp - ang).mean() * 100),
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "n_datasets_recovered": int((amp > ang).sum()),
    }
    print(
        f"\nPaired across arms: mean gap {amp.mean()*100:.1f}pp (amplitude) vs "
        f"{ang.mean()*100:.1f}pp (angle); mean recovery {paired['mean_recovery_pp']:.1f}pp; "
        f"recovered in {paired['n_datasets_recovered']}/{len(frame)}; "
        f"Wilcoxon p={wilcoxon.pvalue:.4f}"
    )

    amplitude_test, angle_test, recovery_test = tests[:3]
    clean = (
        amplitude_test["permutation_p"] < 0.05
        and angle_test["permutation_p"] >= 0.05
        and recovery_test["permutation_p"] < 0.05
    )
    print(
        "\nDISSOCIATION: "
        + (
            "CLEAN on all three criteria."
            if clean
            else "NOT clean on all three; read the numbers above before claiming anything."
        )
    )

    results = {
        "n_datasets": int(len(frame)),
        "reduction": "uncentered TruncatedSVD, k=8",
        "note": "AngleQNN and AmplitudeQNN share the ansatz exactly; only data loading differs.",
        "tests": tests,
        "paired": paired,
    }
    (root / "angle_dissociation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    frame.to_csv(root / "angle_dissociation_table.csv", index=False)
    print(f"\nWrote artifacts to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
