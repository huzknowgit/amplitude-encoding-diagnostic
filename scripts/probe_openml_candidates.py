"""A2 Phase 4 -- validate candidate OpenML datasets before adding them.

Extending the suite from 15 to 30+ datasets is mechanical, but the registry
must not be extended by *asserting* that a ``data_id`` is what we think it is.
This script fetches each candidate and checks it mechanically: the task must be
binary, free of missing values after one-hot encoding, wide enough for the SVD-8
arm, and not so large that the QNN arm becomes intractable. Candidates that fail
any check are reported and dropped rather than quietly patched.

    python scripts/probe_openml_candidates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

_REPO_ROOT = Path(__file__).resolve().parents[1]

# (proposed key, data_id). Names are the *claim*; the fetch is what verifies it.
CANDIDATES = [
    ("bank_marketing", 1461),
    ("kr_vs_kp", 3),
    ("breast_w", 15),
    ("credit_approval", 29),
    ("ilpd", 1480),
    ("wdbc", 1510),
    ("phishing_websites", 4534),
    ("phoneme", 1489),
    ("eeg_eye_state", 1471),
    ("mozilla4", 1046),
    ("churn", 40701),
    ("steel_plates_fault", 1504),
    ("ozone_level", 1487),
    ("hill_valley", 1479),
    ("kc1", 1067),
    ("kc2", 1063),
    ("pc1", 1068),
    ("pc3", 1050),
    ("pc4", 1049),
    ("madelon", 1485),
    ("scene", 312),
    ("wilt", 40983),
    ("electricity", 151),
    ("jm1", 1053),
]

MIN_FEATURES = 8       # needed by the SVD-8 arm
MIN_SAMPLES = 200
MAX_FEATURES = 512     # amplitude register stays at or below 9 qubits


def _encode(frame: pd.DataFrame) -> np.ndarray:
    categorical = [
        c for c in frame.columns if str(frame[c].dtype) in ("object", "category")
    ]
    if categorical:
        frame = pd.get_dummies(frame, columns=categorical, dummy_na=False)
    return frame.to_numpy(dtype=np.float64)


def main() -> int:
    accepted, rejected = [], []
    for key, data_id in CANDIDATES:
        try:
            data = fetch_openml(
                data_id=data_id, as_frame=True, parser="auto",
                data_home=str(_REPO_ROOT / "data" / "openml"),
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            rejected.append({"key": key, "data_id": data_id, "reason": f"fetch failed: {exc}"})
            print(f"  [fetch-fail] {key}: {exc}", flush=True)
            continue

        name = data.details.get("name", "?")
        target = pd.Series(np.asarray(data.target))
        n_classes = int(target.nunique(dropna=True))
        try:
            matrix = _encode(data.data)
        except Exception as exc:  # noqa: BLE001
            rejected.append({"key": key, "data_id": data_id, "openml_name": name,
                             "reason": f"encode failed: {exc}"})
            print(f"  [encode-fail] {key}", flush=True)
            continue

        n_samples, n_features = matrix.shape
        reasons = []
        if n_classes != 2:
            reasons.append(f"{n_classes} classes")
        if not np.all(np.isfinite(matrix)):
            reasons.append("missing/non-finite values")
        if n_features < MIN_FEATURES:
            reasons.append(f"{n_features} features < {MIN_FEATURES}")
        if n_features > MAX_FEATURES:
            reasons.append(f"{n_features} features > {MAX_FEATURES}")
        if n_samples < MIN_SAMPLES:
            reasons.append(f"{n_samples} samples < {MIN_SAMPLES}")
        counts = target.value_counts()
        minority = float(counts.min() / counts.sum()) if len(counts) else 0.0
        if minority < 0.05:
            reasons.append(f"minority class {minority:.3f} < 0.05")

        record = {
            "key": key, "data_id": data_id, "openml_name": name,
            "n_samples": int(n_samples), "n_features": int(n_features),
            "n_classes": n_classes, "minority_fraction": round(minority, 4),
        }
        if reasons:
            record["reason"] = "; ".join(reasons)
            rejected.append(record)
            print(f"  [reject] {key} ({name}): {record['reason']}", flush=True)
        else:
            accepted.append(record)
            print(
                f"  [accept] {key} ({name}): {n_samples}x{n_features}, "
                f"minority {minority:.3f}",
                flush=True,
            )

    out_dir = _REPO_ROOT / "outputs" / "a2_phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "openml_candidate_probe.json").open("w") as fh:
        json.dump({"accepted": accepted, "rejected": rejected}, fh, indent=2)
    print(f"\naccepted {len(accepted)} / {len(CANDIDATES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
