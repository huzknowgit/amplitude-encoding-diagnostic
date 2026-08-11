"""A2 Phase 3C -- prospective test of the encoding design principle.

Runs the three synthetic families of
``qnn_vs_classical.datasets.group_collision`` under both encodings, with the
protocol frozen to match the Phase 2b arm exactly (10 seeds, 80 epochs, Adam at
0.03, batch 16, 5 layers, parameter-matched ``ClassicalTinyNN`` control per arm).

The predictions this script tests are registered in
``docs/A2_PHASE3C_PREREGISTRATION.md`` and committed **before** this script is
first executed; the commit hash is the timestamp. Nothing here reads the
outcome, and the generator parameters live in the dataset module rather than on
the command line so that they cannot be quietly tuned between runs.

    python scripts/run_phase3c_prospective.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.datasets.group_collision import (  # noqa: E402
    FAMILIES,
    train_test_split_family,
)
from qnn_vs_classical.group_diagnostics import (  # noqa: E402
    encoded_trace_distance,
    invariance_collision,
    invariant_probe_accuracy,
    invariant_probe_split_balanced_accuracy,
)
from qnn_vs_classical.models import (  # noqa: E402
    AmplitudeQNN,
    ClassicalTinyNN,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.models_angle import AngleQNN, angle_parameter_count  # noqa: E402
from qnn_vs_classical.train import train_binary_classifier  # noqa: E402

SEEDS = tuple(range(10))
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.03
N_LAYERS = 5


def _amplitude_pad(X: np.ndarray) -> tuple[np.ndarray, int]:
    d = X.shape[1]
    width = 1 << (d - 1).bit_length()
    if width != d:
        X = np.hstack([X, np.zeros((X.shape[0], width - d))])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm row after padding")
    return X / norms, int(np.log2(width))


def _fit_pair(x_train, y_train, x_test, y_test, encoding, seed) -> tuple[float, float]:
    """One seed of (QNN, parameter-matched classical) under one encoding."""

    if encoding == "angle":
        f_train, f_test = x_train, x_test
        n_qubits = x_train.shape[1]
        params = angle_parameter_count(n_qubits, N_LAYERS)
        make = lambda: AngleQNN(n_features=n_qubits, n_layers=N_LAYERS)  # noqa: E731
    else:
        f_train, n_qubits = _amplitude_pad(x_train)
        f_test, _ = _amplitude_pad(x_test)
        params = qnn_parameter_count(n_qubits, N_LAYERS)
        make = lambda: AmplitudeQNN(n_qubits=n_qubits, n_layers=N_LAYERS)  # noqa: E731

    torch.manual_seed(seed)
    qnn = make()
    train_binary_classifier(
        qnn, f_train, y_train, f_test, y_test, seed=seed, epochs=EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )
    with torch.no_grad():
        logits = qnn(torch.as_tensor(f_test, dtype=torch.float32)).numpy()
    qnn_score = balanced_accuracy_score(y_test, (logits > 0).astype(int))

    hidden = matched_classical_hidden_units(f_train.shape[1], params)
    torch.manual_seed(seed)
    classical = ClassicalTinyNN(input_dim=f_train.shape[1], hidden_units=hidden)
    train_binary_classifier(
        classical, f_train, y_train, f_test, y_test, seed=seed, epochs=EPOCHS,
        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )
    with torch.no_grad():
        logits = classical(torch.as_tensor(f_test, dtype=torch.float32)).numpy()
    return float(qnn_score), float(balanced_accuracy_score(y_test, (logits > 0).astype(int)))


def main() -> int:
    out_dir = _REPO_ROOT / "outputs" / "a2_phase3c"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for family in FAMILIES:
        for seed in SEEDS:
            split = train_test_split_family(family, seed)
            row: dict[str, object] = {"family": family, "seed": seed}

            # Pre-training diagnostics on the training split only.
            row["collision_z2"] = invariance_collision(split["x_train"], split["y_train"])
            for encoding in ("amplitude", "angle"):
                row[f"T_{encoding}"] = encoded_trace_distance(
                    split["x_train"], split["y_train"], encoding
                )
                row[f"probe_cv_{encoding}"] = invariant_probe_accuracy(
                    split["x_train"], split["y_train"], encoding
                )
                row[f"probe_{encoding}"] = invariant_probe_split_balanced_accuracy(
                    split["x_train"], split["y_train"],
                    split["x_test"], split["y_test"], encoding,
                )
                qnn, classical = _fit_pair(
                    split["x_train"], split["y_train"],
                    split["x_test"], split["y_test"], encoding, seed,
                )
                row[f"balacc_qnn_{encoding}"] = qnn
                row[f"balacc_classical_{encoding}"] = classical
                row[f"gap_{encoding}"] = classical - qnn
            rows.append(row)
            print(
                f"  {family} seed={seed}: amp={row['balacc_qnn_amplitude']:.3f} "
                f"ang={row['balacc_qnn_angle']:.3f}",
                flush=True,
            )

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "phase3c_runs.csv", index=False)

    summary = {}
    for family, block in table.groupby("family"):
        summary[family] = {
            col: float(block[col].mean())
            for col in block.columns
            if col not in ("family", "seed")
        }
        summary[family]["n_seeds"] = int(len(block))
    with (out_dir / "phase3c_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
