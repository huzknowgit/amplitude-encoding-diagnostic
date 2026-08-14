"""A2 Phase 3A -- validate the group-indexed diagnostic on the suite.

Three things are checked, in order of how load-bearing they are.

1. **Reduction.** ``T_amplitude`` computed through the encoding-generic path
   must equal the companion study's ``T`` to machine precision on every
   dataset. This is what licenses citing A1's 15-dataset evidence as the
   ``G = Z_2`` case of the present instrument.

2. **Group recovery.** ``T_E`` is measured before and after applying (a) the
   encoding's own group and (b) the sign flip ``x -> -x``. The expected
   signature is that both encodings are invariant under their own group, while
   only amplitude is invariant under the sign flip. This is the structural
   difference the Phase 2 dissociation detects behaviourally, demonstrated here
   with no training at all.

3. **Ceiling probe per encoding.** The quadratic-kernel probe (the function
   class a Z-readout model can express on ``rho_E``) is fitted for both
   encodings on the identical SVD-8 features used by the Phase 2b arm, and
   compared against the trained QNN balanced accuracies already recorded in
   ``outputs/a2_angle``. If the framework is right, each trained model should
   sit at or below its own encoding's probe.

    python scripts/group_indexed_diagnostic.py --components 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.datasets import ALL_DATASETS, load_dataset  # noqa: E402
from qnn_vs_classical.group_diagnostics import (  # noqa: E402
    encoded_trace_distance,
    invariance_collision,
    invariance_report,
    invariant_probe_accuracy,
    invariant_probe_split_balanced_accuracy,
    verify_amplitude_reduction,
)

# Parity with the Phase 2b arm: musk was excluded there for tractability.
EXCLUDED = ("musk",)
ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")


def _prepare(name: str, components: int) -> dict | None:
    """Uncentered rank-``k`` train features, exactly as the Phase 2b arm builds them.

    Uncentered is mandatory: PCA's centering forces the class means antipodal by
    construction and destroys the predictor variance (see
    ``scripts/run_angle_encoding_arm.py``).
    """

    bundle = load_dataset(name)
    x_train = np.asarray(bundle.X_train, dtype=np.float64)
    x_test = np.asarray(bundle.X_test, dtype=np.float64)
    if x_train.shape[1] < components:
        return None
    reducer = TruncatedSVD(n_components=components, random_state=0)
    return {
        "x_train": reducer.fit_transform(x_train),
        "x_test": reducer.transform(x_test),
        "y_train": np.asarray(bundle.y_train).astype(int),
        "y_test": np.asarray(bundle.y_test).astype(int),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--probe", action="store_true", help="fit the ceiling probes")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="ignore existing rows and recompute every dataset from scratch",
    )
    args = parser.parse_args()

    out_dir = _REPO_ROOT / "outputs" / "a2_phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"group_indexed_diagnostic_svd{args.components}.csv"

    # Resume support. The ceiling probe fits a quadratic-kernel SVM with a CV
    # sweep over C, which on the larger Phase 4 datasets (2250 training rows)
    # costs minutes per dataset -- long enough that recomputing finished work,
    # or losing everything to one interruption, is a real cost. Rows are keyed
    # by dataset and written after each one.
    rows: list[dict] = []
    done: set[str] = set()
    if csv_path.exists() and not args.rebuild:
        existing = pd.read_csv(csv_path)
        rows = existing.to_dict("records")
        done = set(existing["dataset"])
        print(f"resuming: {len(done)} dataset(s) already done", flush=True)

    for name in ALL_DATASETS:
        if name in EXCLUDED:
            continue
        if name in done:
            print(f"  [skip] {name}", flush=True)
            continue
        prep = _prepare(name, args.components)
        if prep is None:
            print(f"  [skip] {name}: fewer than {args.components} features", flush=True)
            continue
        X, y = prep["x_train"], prep["y_train"]

        row: dict[str, object] = {
            "dataset": name,
            "set": "original" if name in ORIGINAL else "held_out",
            "n_train": int(X.shape[0]),
            "reduction_abs_error": verify_amplitude_reduction(X, y),
            "collision_z2": invariance_collision(X, y),
        }
        for encoding in ("amplitude", "angle"):
            report = invariance_report(X, y, encoding)
            row[f"T_{encoding}"] = report["T"]
            row[f"delta_own_group_{encoding}"] = report["delta_own_group"]
            row[f"delta_sign_flip_{encoding}"] = report["delta_sign_flip"]
            if args.probe:
                row[f"probe_cv_{encoding}"] = invariant_probe_accuracy(X, y, encoding)
                # Matched to the trained models: train-fit, test balanced accuracy.
                row[f"probe_{encoding}"] = invariant_probe_split_balanced_accuracy(
                    X, y, prep["x_test"], prep["y_test"], encoding
                )
        rows.append(row)
        print(
            f"  {name}: T_amp={row['T_amplitude']:.4f} T_ang={row['T_angle']:.4f} "
            f"reduction_err={row['reduction_abs_error']:.2e}",
            flush=True,
        )
        # Write after every dataset so an interruption costs one dataset.
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"group_indexed_diagnostic_svd{args.components}.csv", index=False)

    summary = {
        "n_datasets": int(len(table)),
        "components": args.components,
        "reduction_max_abs_error": float(table["reduction_abs_error"].max()),
        "invariance": {
            enc: {
                "max_delta_own_group": float(table[f"delta_own_group_{enc}"].max()),
                "max_delta_sign_flip": float(table[f"delta_sign_flip_{enc}"].max()),
                "median_delta_sign_flip": float(table[f"delta_sign_flip_{enc}"].median()),
            }
            for enc in ("amplitude", "angle")
        },
    }
    with (out_dir / f"group_indexed_diagnostic_svd{args.components}.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
