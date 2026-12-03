"""A2 Phase 4 -- do the ceiling and the diagnostic survive a realistic readout?

Every result so far uses exact expectation values. This re-runs the Phase 2b
arm (both encodings, identical SVD-8 features) under a finite-shot, depolarizing
measurement model and asks whether the two claims that matter still hold:

1. the encoding gap pattern (amplitude loses where its group collides with the
   task, angle does not) is not an artifact of noiseless simulation; and
2. ``probe_advantage``, calibrated on exact numbers, still predicts the gap when
   the models it predicts are noisy.

Conditions, chosen to bracket what a near-term device delivers:

===============  ======  =============
condition        shots   depolarizing
===============  ======  =============
``exact``        none    0.00
``shots8192``    8192    0.00
``shots1024``    1024    0.02
===============  ======  =============

The classical control is unaffected by the quantum measurement model, so it is
trained once per (dataset, encoding) and reused across conditions; this halves
the compute and is disclosed rather than hidden. Five seeds rather than ten,
for runtime -- also disclosed, and the paired statistics are computed across
datasets, not seeds.

Resume support is included because these runs are long and have been lost to
session teardown before.

    python scripts/run_shot_noise_arm.py --components 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.datasets import ALL_DATASETS, load_dataset  # noqa: E402
from qnn_vs_classical.models import (  # noqa: E402
    ClassicalTinyNN,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.models_angle import angle_parameter_count  # noqa: E402
from qnn_vs_classical.models_noisy import NoisyAmplitudeQNN, NoisyAngleQNN  # noqa: E402
from qnn_vs_classical.train import train_binary_classifier  # noqa: E402

EXCLUDED = ("musk",)
ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")
SEEDS = tuple(range(5))
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.03
N_LAYERS = 5

CONDITIONS = {
    "exact": {"shots": None, "depolarizing": 0.0},
    "shots8192": {"shots": 8192, "depolarizing": 0.0},
    "shots1024": {"shots": 1024, "depolarizing": 0.02},
}


def _amplitude_pad(X: np.ndarray) -> tuple[np.ndarray, int]:
    d = X.shape[1]
    width = 1 << (d - 1).bit_length()
    if width != d:
        X = np.hstack([X, np.zeros((X.shape[0], width - d))])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm row after padding")
    return X / norms, int(np.log2(width))


def _prepare(name: str, components: int) -> dict | None:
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


def _features(prep: dict, encoding: str) -> tuple[np.ndarray, np.ndarray, int, int]:
    if encoding == "angle":
        f_train, f_test = prep["x_train"], prep["x_test"]
        n_qubits = f_train.shape[1]
        return f_train, f_test, n_qubits, angle_parameter_count(n_qubits, N_LAYERS)
    f_train, n_qubits = _amplitude_pad(prep["x_train"])
    f_test, _ = _amplitude_pad(prep["x_test"])
    return f_train, f_test, n_qubits, qnn_parameter_count(n_qubits, N_LAYERS)


def _score(model, f_test, y_test) -> float:
    with torch.no_grad():
        logits = model(torch.as_tensor(f_test, dtype=torch.float32)).numpy()
    return float(balanced_accuracy_score(y_test, (logits > 0).astype(int)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help=(
            "Stop cleanly between (dataset, encoding) cells once this much "
            "wall clock has elapsed; re-running resumes from the CSV."
        ),
    )
    args = parser.parse_args()

    out_dir = _REPO_ROOT / "outputs" / "a2_phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"shot_noise_svd{args.components}.csv"

    rows: list[dict] = []
    done: set[tuple[str, str]] = set()
    if path.exists():
        existing = pd.read_csv(path)
        rows = existing.to_dict("records")
        done = set(zip(existing["dataset"], existing["encoding"], strict=True))
        print(f"resuming: {len(done)} (dataset, encoding) cell(s) done", flush=True)

    names = [n for n in ALL_DATASETS if n not in EXCLUDED]
    started = time.monotonic()
    out_of_budget = False
    for name in names:
        if out_of_budget:
            break
        prep = _prepare(name, args.components)
        if prep is None:
            print(f"  [skip] {name}: fewer than {args.components} features", flush=True)
            continue
        y_train, y_test = prep["y_train"], prep["y_test"]

        for encoding in ("amplitude", "angle"):
            if (name, encoding) in done:
                print(f"  [skip] {name}/{encoding}", flush=True)
                continue
            if args.max_seconds is not None and time.monotonic() - started > args.max_seconds:
                print(
                    f"\n[budget] {args.max_seconds:.0f}s elapsed; stopping cleanly "
                    f"before {name}/{encoding}",
                    flush=True,
                )
                out_of_budget = True
                break
            f_train, f_test, n_qubits, params = _features(prep, encoding)
            make = (
                (lambda **kw: NoisyAngleQNN(n_features=n_qubits, n_layers=N_LAYERS, **kw))
                if encoding == "angle"
                else (lambda **kw: NoisyAmplitudeQNN(n_qubits=n_qubits, n_layers=N_LAYERS, **kw))
            )

            # Classical control: independent of the quantum measurement model,
            # so trained once and reused across all noise conditions.
            hidden = matched_classical_hidden_units(f_train.shape[1], params)
            classical_scores = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                classical = ClassicalTinyNN(input_dim=f_train.shape[1], hidden_units=hidden)
                train_binary_classifier(
                    classical, f_train, y_train, f_test, y_test, seed=seed,
                    epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                )
                classical_scores.append(_score(classical, f_test, y_test))
            classical_mean = float(np.mean(classical_scores))

            row: dict[str, object] = {
                "dataset": name,
                "set": "original" if name in ORIGINAL else "held_out",
                "encoding": encoding,
                "n_qubits": n_qubits,
                "balacc_classical": classical_mean,
            }
            for condition, settings in CONDITIONS.items():
                scores = []
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    qnn = make(**settings)
                    train_binary_classifier(
                        qnn, f_train, y_train, f_test, y_test, seed=seed,
                        epochs=EPOCHS, batch_size=BATCH_SIZE,
                        learning_rate=LEARNING_RATE,
                    )
                    scores.append(_score(qnn, f_test, y_test))
                mean = float(np.mean(scores))
                row[f"balacc_qnn_{condition}"] = mean
                row[f"gap_{condition}"] = classical_mean - mean
                print(f"  {name}/{encoding}/{condition}: qnn={mean:.3f}", flush=True)

            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)

    table = pd.DataFrame(rows)
    summary = {
        condition: {
            encoding: float(
                table.loc[table["encoding"] == encoding, f"gap_{condition}"].mean()
            )
            for encoding in ("amplitude", "angle")
        }
        for condition in CONDITIONS
    }
    with (out_dir / f"shot_noise_svd{args.components}.json").open("w") as fh:
        json.dump({"mean_gap": summary, "seeds": len(SEEDS)}, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
