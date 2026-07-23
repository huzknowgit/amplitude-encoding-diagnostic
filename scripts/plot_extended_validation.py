"""Plot the headline extended-validation figure: cosine risk score vs QNN deficit.

Reads the balanced-accuracy validation artifact and draws the fifteen-dataset
scatter of class-mean cosine against the classical-minus-QNN balanced-accuracy
gap, distinguishing the five calibration datasets from the ten held-out ones,
with the Spearman rho / permutation p annotated. This is the visual anchor for
Section 6.2.1.

    python scripts/plot_extended_validation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    root = _REPO_ROOT / "outputs" / "a1_expanded"
    df = pd.read_csv(root / "balanced_accuracy_by_dataset.csv")
    corr = json.loads((root / "balanced_accuracy_correlation.json").read_text())
    cos = corr["cos_class_means"]

    is_holdout = df["set"] == "held_out"
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for mask, marker, color, label in [
        (~is_holdout, "o", "#1f77b4", "Calibration (5)"),
        (is_holdout, "s", "#d62728", "Held-out (10)"),
    ]:
        sub = df[mask]
        ax.scatter(
            sub["cos_class_means"],
            sub["gap"] * 100.0,
            marker=marker,
            c=color,
            s=70,
            edgecolors="black",
            linewidths=0.6,
            label=label,
            zorder=3,
        )
    for _, r in df.iterrows():
        ax.annotate(
            r["dataset"],
            (r["cos_class_means"], r["gap"] * 100.0),
            fontsize=6.5,
            xytext=(4, 3),
            textcoords="offset points",
            alpha=0.75,
        )
    ax.axhline(0.0, color="grey", lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("class-mean cosine (antipodality risk score)")
    ax.set_ylabel("classical − QNN balanced-accuracy gap (pp)")
    ax.set_title(
        f"Cosine predicts QNN disadvantage across 15 datasets\n"
        f"Spearman ρ = {cos['spearman_rho']:.2f}, "
        f"permutation p = {cos['spearman_perm_p']:.3f} (n = {cos['n_datasets']})",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    out = root / "extended_validation_scatter.png"
    fig.savefig(out, dpi=300)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
