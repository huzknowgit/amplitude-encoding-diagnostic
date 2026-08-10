"""Plot the A2 Phase 2 headline: the cross-encoding dissociation.

Two panels sharing axes. Left: class-mean cosine vs the classical-minus-QNN
balanced-accuracy gap under **static amplitude encoding** (steep, significant).
Right: the same cosine vs the same gap under **data re-uploading** (flat, null).
The contrast between the two panels *is* the result: the antipodality risk score
predicts the QNN's disadvantage only for the encoding whose rho(x)=rho(-x)
symmetry it was built to detect.

Reads outputs/a1_expanded/crossencoding_dissociation.{csv,json} (produced by
scripts/crossencoding_dissociation.py) and writes a 300-dpi PNG.

    python scripts/plot_crossencoding_dissociation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Match the palette of plot_extended_validation.py.
_CALIB = "#1f77b4"
_HELD = "#d62728"


def _test(tests: list[dict], outcome: str) -> dict:
    return next(t for t in tests if t["predictor"] == "cos_class_means" and t["outcome"] == outcome)


def _panel(ax, df: pd.DataFrame, gap_col: str, test: dict, title: str) -> None:
    is_holdout = df["set"] == "held_out"
    for mask, marker, color, label in [
        (~is_holdout, "o", _CALIB, "Calibration (5)"),
        (is_holdout, "s", _HELD, "Held-out (9)"),
    ]:
        sub = df[mask]
        ax.scatter(
            sub["cos_class_means"],
            sub[gap_col] * 100.0,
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
            (r["cos_class_means"], r[gap_col] * 100.0),
            fontsize=6.0,
            xytext=(4, 3),
            textcoords="offset points",
            alpha=0.7,
        )
    ax.axhline(0.0, color="grey", lw=0.8, ls="--", zorder=1)
    ax.set_xlabel("class-mean cosine (antipodality risk score)")
    ax.set_title(
        f"{title}\nSpearman ρ = {test['spearman_rho']:.2f}, "
        f"permutation p = {test['permutation_p']:.3f} (n = {test['n_datasets']})",
        fontsize=10,
    )
    ax.grid(True, alpha=0.2)


def main() -> int:
    root = _REPO_ROOT / "outputs" / "a1_expanded"
    df = pd.read_csv(root / "crossencoding_dissociation.csv")
    results = json.loads((root / "crossencoding_dissociation.json").read_text())
    tests = results["tests"]

    amp = _test(tests, "gap_amplitude")
    reup = _test(tests, "gap_reuploading")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.0, 4.8), sharex=True, sharey=True)
    _panel(ax_l, df, "gap_amplitude", amp, "Static amplitude encoding")
    _panel(ax_r, df, "gap_reuploading", reup, "Data re-uploading")
    ax_l.set_ylabel("classical − QNN balanced-accuracy gap (pp)")
    ax_l.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle(
        "The antipodality risk score predicts QNN failure under amplitude encoding, "
        "but not under re-uploading",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    out = root / "crossencoding_dissociation_scatter.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Wrote {out}")

    # Report the numbers the caption will cite, so the two never drift.
    recovery = _test(tests, "recovery")
    print(
        f"amplitude: rho={amp['spearman_rho']:.3f} p={amp['permutation_p']:.4f} | "
        f"reuploading: rho={reup['spearman_rho']:.3f} p={reup['permutation_p']:.4f} | "
        f"recovery: rho={recovery['spearman_rho']:.3f} p={recovery['permutation_p']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
