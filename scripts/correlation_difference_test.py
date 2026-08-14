"""Does the instrument predict the amplitude gap MORE than the angle gap?

Referee point (npj report, major concern 2): reading a dissociation off two
separate p-values -- "significant / not significant" -- is not a test. A null at
small n is consistent with a substantial true correlation, and at n = 30 the
angle leg in fact crossed into nominal significance (rho = -0.363, p = 0.049).
The scientifically meaningful question was never "is the angle correlation
exactly zero"; it is whether `probe_advantage` is related to the amplitude gap
*more strongly* than to the angle gap.

That is a comparison of two **dependent, overlapping** correlations: both share
`probe_advantage` (call it x), and differ in the second variable
(`gap_amplitude` = y vs `gap_angle` = z), which are themselves correlated. Two
complementary tests are reported.

1. **Bootstrap over datasets (primary).** Resample the 30 datasets with
   replacement, recompute both Spearman correlations and their difference, and
   report a percentile CI plus a two-sided p-value. This is non-parametric,
   makes no normality assumption, and resamples the unit of analysis the whole
   study treats as independent -- the dataset -- matching the bootstrap CIs used
   throughout the companion work.

2. **Williams' test (parametric cross-check).** The Hotelling-Williams t for
   comparing r_xy and r_xz given r_yz, applied to rank-transformed data. For
   Spearman correlations this is an approximation, so it is reported as a
   cross-check on the bootstrap rather than as the headline.

    python scripts/correlation_difference_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parents[1]
MERGED = _REPO_ROOT / "outputs" / "a2_phase4" / "dissociation_merged.csv"
OUT_DIR = _REPO_ROOT / "outputs" / "a2_phase4"

N_BOOT = 10_000
BOOT_SEED = 0


def _williams_t(r_xy: float, r_xz: float, r_yz: float, n: int) -> tuple[float, float]:
    """Hotelling-Williams t for two dependent correlations sharing x."""

    determinant = (
        1 - r_xy**2 - r_xz**2 - r_yz**2 + 2 * r_xy * r_xz * r_yz
    )
    numerator = (r_xy - r_xz) * np.sqrt((n - 1) * (1 + r_yz))
    denominator = np.sqrt(
        2 * ((n - 1) / (n - 3)) * determinant
        + (((r_xy + r_xz) ** 2) / 4) * (1 - r_yz) ** 3
    )
    t = numerator / denominator
    p = 2 * stats.t.sf(abs(t), df=n - 3)
    return float(t), float(p)


def main() -> int:
    if not MERGED.exists():
        print(f"missing {MERGED}; run scripts/analyze_phase4_dissociation.py first")
        return 1

    df = pd.read_csv(MERGED)
    n = len(df)
    x = df["probe_advantage"].to_numpy()
    y = df["gap_amplitude"].to_numpy()
    z = df["gap_angle"].to_numpy()

    r_xy = float(stats.spearmanr(x, y).statistic)
    r_xz = float(stats.spearmanr(x, z).statistic)
    r_yz = float(stats.spearmanr(y, z).statistic)
    observed_diff = r_xy - r_xz

    # --- bootstrap over datasets (primary) ---
    rng = np.random.default_rng(BOOT_SEED)
    diffs = np.empty(N_BOOT)
    diffs[:] = np.nan
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        bx, by, bz = x[idx], y[idx], z[idx]
        # Degenerate resamples (no variance) yield nan; carried through and dropped.
        with np.errstate(invalid="ignore"):
            b_xy = stats.spearmanr(bx, by).statistic
            b_xz = stats.spearmanr(bx, bz).statistic
        diffs[i] = b_xy - b_xz
    valid = diffs[~np.isnan(diffs)]
    ci_low, ci_high = np.percentile(valid, [2.5, 97.5])
    # Two-sided p: how often the bootstrap difference reaches the opposite side of 0.
    tail = float(np.mean(valid <= 0)) if observed_diff > 0 else float(np.mean(valid >= 0))
    p_boot = min(1.0, 2 * tail)

    # --- Williams' test (cross-check, on ranks) ---
    t_stat, p_williams = _williams_t(r_xy, r_xz, r_yz, n)

    summary = {
        "n_datasets": n,
        "spearman": {
            "probe_advantage_vs_amplitude_gap": r_xy,
            "probe_advantage_vs_angle_gap": r_xz,
            "amplitude_gap_vs_angle_gap": r_yz,
        },
        "observed_difference": observed_diff,
        "bootstrap": {
            "n_resamples": int(len(valid)),
            "ci95": [float(ci_low), float(ci_high)],
            "p_two_sided": p_boot,
            "excludes_zero": bool(ci_low > 0 or ci_high < 0),
        },
        "williams": {"t": t_stat, "df": n - 3, "p_two_sided": p_williams},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "correlation_difference_test.json").open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"n = {n} datasets")
    print(f"  rho(probe_advantage, amplitude gap) = {r_xy:+.3f}")
    print(f"  rho(probe_advantage, angle gap)     = {r_xz:+.3f}")
    print(f"  rho(amplitude gap, angle gap)       = {r_yz:+.3f}  (the dependency)")
    print(f"\n  observed difference                 = {observed_diff:+.3f}")
    print(f"  bootstrap 95% CI                    = [{ci_low:+.3f}, {ci_high:+.3f}]"
          f"  {'excludes 0' if (ci_low > 0 or ci_high < 0) else 'INCLUDES 0'}")
    print(f"  bootstrap two-sided p               = {p_boot:.4f}")
    print(f"  Williams t({n - 3}) = {t_stat:+.3f}, p = {p_williams:.6f}  (cross-check)")

    verdict = (
        "The instrument predicts the amplitude gap significantly MORE strongly "
        "than the angle gap."
        if (ci_low > 0 or ci_high < 0)
        else "The difference between the two correlations is NOT significant."
    )
    print(f"\nVERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
