"""A2 Phase 4 -- the group-indexed dissociation at full scale.

This is the analysis that consumes the Phase 4 runs. It merges the angle-vs-
amplitude arm (``outputs/a2_angle/angle_vs_amplitude_svd8.csv``) with the
group-indexed ceiling diagnostic (``outputs/a2_phase3/
group_indexed_diagnostic_svd8.csv``) and recomputes the three-part dissociation
at whatever n the two share -- 12 today, up to 30 once the Phase 4 arm lands.

The instrument is ``probe_advantage = probe_cv_angle - probe_cv_amplitude``, the
**train-split-only** ceiling difference (5-fold CV balanced accuracy). This is
the reported form, not the split-scored ``probe_angle - probe_amplitude``: the
split-scored variant is stronger but shares the held-out split with the QNN gap
it predicts, so the train-only version is the honest one (see
docs/A2_PHASE3_FRAMEWORK.md). The split-scored numbers are printed too, clearly
labelled as a sensitivity check. The framework predicts, at the dataset level:

- vs the AMPLITUDE gap: positive and significant (amplitude fails where its
  group collides, and probe_advantage sees that);
- vs the ANGLE gap: NOT significant (angle is not bound by the amplitude
  encoding's invariance);
- vs RECOVERY (amp gap - angle gap): positive and significant.

**Pre-committed decision (docs/A2_STATUS.md).** The n=12 result was
+0.816 / -0.203 / +0.641. If it does NOT replicate at n=33, that is the finding
and is reported as such -- the conclusion is not quietly restricted back to 12.
This script therefore prints a PASS/FAIL verdict against that pattern rather than
leaving it to interpretation.

    # first refresh the diagnostic over all registered datasets (uses the cache):
    python scripts/group_indexed_diagnostic.py --components 8 --probe
    # then:
    python scripts/analyze_phase4_dissociation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
ARM_CSV = _REPO_ROOT / "outputs" / "a2_angle" / "angle_vs_amplitude_svd8.csv"
DIAG_CSV = _REPO_ROOT / "outputs" / "a2_phase3" / "group_indexed_diagnostic_svd8.csv"
OUT_DIR = _REPO_ROOT / "outputs" / "a2_phase4"

# The n=12 result this is asked to replicate (docs/A2_STATUS.md, commit 3d6b429).
REFERENCE_N12 = {"amplitude": 0.816, "angle": -0.203, "recovery": 0.641}
ALPHA = 0.05


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def main() -> int:
    if not ARM_CSV.exists() or not DIAG_CSV.exists():
        print(f"missing input(s):\n  arm:  {ARM_CSV} ({ARM_CSV.exists()})\n"
              f"  diag: {DIAG_CSV} ({DIAG_CSV.exists()})")
        return 1

    arm = pd.read_csv(ARM_CSV)
    diag = pd.read_csv(DIAG_CSV)
    merged = arm.merge(diag, on="dataset", how="inner", suffixes=("", "_diag"))
    n = len(merged)
    if n < 3:
        print(f"only {n} datasets in common; need >=3 for a correlation.")
        return 1

    # Primary instrument: train-split-only ceiling difference (the reported form).
    merged["probe_advantage"] = merged["probe_cv_angle"] - merged["probe_cv_amplitude"]
    # Sensitivity only: split-scored, shares the test split with the gap.
    merged["probe_advantage_split"] = merged["probe_angle"] - merged["probe_amplitude"]
    merged["recovery"] = merged["gap_amplitude"] - merged["gap_angle"]

    rho_amp, p_amp = _spearman(merged["probe_advantage"], merged["gap_amplitude"])
    rho_ang, p_ang = _spearman(merged["probe_advantage"], merged["gap_angle"])
    rho_rec, p_rec = _spearman(merged["probe_advantage"], merged["recovery"])
    w = wilcoxon(merged["probe_cv_angle"], merged["probe_cv_amplitude"])

    # Split-scored sensitivity check (reported as secondary).
    srho_amp, sp_amp = _spearman(merged["probe_advantage_split"], merged["gap_amplitude"])
    srho_rec, sp_rec = _spearman(merged["probe_advantage_split"], merged["recovery"])

    # Dissociation holds iff: amp sig+positive, angle NOT sig, recovery sig+positive.
    passes = {
        "amplitude_sig_positive": bool(rho_amp > 0 and p_amp < ALPHA),
        "angle_not_sig": bool(p_ang >= ALPHA),
        "recovery_sig_positive": bool(rho_rec > 0 and p_rec < ALPHA),
    }
    verdict = "REPLICATES" if all(passes.values()) else "DOES NOT REPLICATE"

    summary = {
        "n_datasets": n,
        "datasets": sorted(merged["dataset"]),
        "spearman": {
            "probe_advantage_vs_amplitude_gap": {"rho": rho_amp, "p": p_amp},
            "probe_advantage_vs_angle_gap": {"rho": rho_ang, "p": p_ang},
            "probe_advantage_vs_recovery": {"rho": rho_rec, "p": p_rec},
        },
        "wilcoxon_probe_cv_angle_gt_amplitude": {
            "statistic": float(w.statistic), "p": float(w.pvalue)
        },
        "split_scored_sensitivity": {
            "probe_advantage_vs_amplitude_gap": {"rho": srho_amp, "p": sp_amp},
            "probe_advantage_vs_recovery": {"rho": srho_rec, "p": sp_rec},
        },
        "dissociation_checks": passes,
        "verdict": verdict,
        "reference_n12": REFERENCE_N12,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_DIR / "dissociation_merged.csv", index=False)
    with (OUT_DIR / "dissociation_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"n = {n} datasets")
    print(f"  probe_advantage vs amplitude gap : rho={rho_amp:+.3f} p={p_amp:.4f}"
          f"  (want sig+positive)  {'OK' if passes['amplitude_sig_positive'] else 'FAIL'}")
    print(f"  probe_advantage vs angle gap     : rho={rho_ang:+.3f} p={p_ang:.4f}"
          f"  (want NOT sig)       {'OK' if passes['angle_not_sig'] else 'FAIL'}")
    print(f"  probe_advantage vs recovery      : rho={rho_rec:+.3f} p={p_rec:.4f}"
          f"  (want sig+positive)  {'OK' if passes['recovery_sig_positive'] else 'FAIL'}")
    print(f"  Wilcoxon probe_cv angle > amp    : p={w.pvalue:.4f}")
    print(f"  [sensitivity, split-scored] vs amp gap rho={srho_amp:+.3f} p={sp_amp:.4f}"
          f" | vs recovery rho={srho_rec:+.3f} p={sp_rec:.4f}")
    print(f"\nn=12 reference (train-only) was +0.816 / -0.203 / +0.641")
    print(f"VERDICT at n={n}: dissociation {verdict}")
    if verdict != "REPLICATES":
        print("  -> Per docs/A2_STATUS.md this IS the finding; report it, do not "
              "restrict back to n=12.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
