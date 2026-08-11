"""Static angle encoding vs amplitude encoding on identical data (A2 Phase 2b).

The Phase 2 dissociation contrasts amplitude encoding against data re-uploading,
which changes the *ansatz* as well as the encoding. This script removes that
confound: :class:`AngleQNN` shares ``AmplitudeQNN``'s variational ansatz exactly,
so running both on the *same* feature matrix isolates the data-loading step as
the single experimental variable.

Angle encoding needs one qubit per feature, so the native-dimensionality datasets
mostly do not fit (d = 64 would need 64 qubits). Two arms are therefore run:

**headline (``--mode svd``)** -- every dataset is reduced to ``k`` components by
*uncentered* truncated SVD (train-fit, so no test leakage), giving an angle
register of ``k`` qubits and an amplitude register of ``log2(k)`` qubits on
*identical* inputs.

The reduction must be **uncentered**, and this is not a detail. Ordinary PCA
subtracts the global mean, after which ``n_0 * mu_0 + n_1 * mu_1 = 0`` and the
two class means are antipodal *by construction* -- cos -> -1 for every dataset
regardless of its original geometry. Measured across the suite, PCA at k = 8
collapses the class-mean cosine into the band [-0.999, -0.753] (sd 0.067) from a
native spread of [-0.996, +0.982] (sd 0.625), destroying the very predictor
variance this experiment needs. This is the companion study's own mechanism --
mean-centering manufactures the antipodal geometry -- reappearing as an
experimental artifact. Truncated SVD applies the same rank-k projection without
centering and preserves the cosine almost exactly (sd 0.672; e.g. digits
+0.899 -> +0.900, Fashion-MNIST +0.982 -> +0.982, diabetes -0.940 -> -0.940).

Datasets narrower than ``k`` features are skipped in this mode (banknote and
blood_transfusion have d = 4); they are covered by the native arm instead.

**control (``--mode native``)** -- the three datasets whose native padded width
is already small enough (banknote and blood_transfusion at d = 4, diabetes at
d = 8) are run with no PCA at all. This checks that the dimensionality reduction
is not what creates (or destroys) the effect. n = 3 is far too small for a
correlation; it is a sanity check, not a result.

Protocol matches the companion study: fixed train/test split, ten seeds, 80
epochs, Adam at 0.03, batch 16, and a parameter-matched ``ClassicalTinyNN``
control trained on the same inputs. The classical control is fitted separately
per arm because the two QNNs have different parameter counts (an angle register
is wider), which is disclosed rather than hidden.

    python scripts/run_angle_encoding_arm.py --mode svd --components 8
    python scripts/run_angle_encoding_arm.py --mode native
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
from qnn_vs_classical.diagnostics import (  # noqa: E402
    class_mean_cosine,
    class_mean_trace_distance,
)
from qnn_vs_classical.models import (  # noqa: E402
    AmplitudeQNN,
    ClassicalTinyNN,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.models_angle import AngleQNN, angle_parameter_count  # noqa: E402
from qnn_vs_classical.train import train_binary_classifier  # noqa: E402

ORIGINAL = ("heart", "digits", "fashion_mnist", "breast_cancer", "ionosphere")

# musk is excluded for parity with the Phase 2 dissociation table (its
# re-uploading arm was intractable), keeping the two experiments comparable.
EXCLUDED = ("musk",)

# Datasets whose native padded width already fits an angle register.
NATIVE_TRACTABLE = ("banknote", "blood_transfusion", "diabetes")

SEEDS = tuple(range(10))
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.03
N_LAYERS = 5


def _amplitude_pad(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Pad to the next power of two and unit-normalize each row."""

    d = X.shape[1]
    width = 1 << (d - 1).bit_length()
    if width != d:
        X = np.hstack([X, np.zeros((X.shape[0], width - d), dtype=X.dtype)])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm row after padding")
    return X / norms, int(np.log2(width))


def _prepare(name: str, components: int | None) -> dict:
    """Load a dataset and produce the shared feature matrix for both encodings.

    ``components`` is the PCA width, or ``None`` to use the dataset's own
    standardized features untouched. PCA is fit on the training split only.
    """

    bundle = load_dataset(name)
    x_train = np.asarray(bundle.X_train, dtype=np.float64)
    x_test = np.asarray(bundle.X_test, dtype=np.float64)
    y_train = np.asarray(bundle.y_train).astype(int)
    y_test = np.asarray(bundle.y_test).astype(int)

    if components is not None:
        # Uncentered projection: PCA's centering step would force the class
        # means antipodal by construction (see module docstring).
        reducer = TruncatedSVD(n_components=components, random_state=0)
        x_train = reducer.fit_transform(x_train)
        x_test = reducer.transform(x_test)

    return {
        "dataset": name,
        "set": "original" if name in ORIGINAL else "held_out",
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def _run_arm(prep: dict, encoding: str) -> dict:
    """Train one encoding arm plus its parameter-matched classical control."""

    x_train, x_test = prep["x_train"], prep["x_test"]
    y_train, y_test = prep["y_train"], prep["y_test"]
    n_features = x_train.shape[1]

    if encoding == "angle":
        qnn_features_train, qnn_features_test = x_train, x_test
        n_qubits = n_features
        qnn_params = angle_parameter_count(n_features, N_LAYERS)
        make_qnn = lambda: AngleQNN(n_features=n_features, n_layers=N_LAYERS)  # noqa: E731
    elif encoding == "amplitude":
        qnn_features_train, n_qubits = _amplitude_pad(x_train)
        qnn_features_test, _ = _amplitude_pad(x_test)
        qnn_params = qnn_parameter_count(n_qubits, N_LAYERS)
        make_qnn = lambda: AmplitudeQNN(n_qubits=n_qubits, n_layers=N_LAYERS)  # noqa: E731
    else:
        raise ValueError(f"unknown encoding {encoding!r}")

    # Classical control sees the same inputs the QNN sees, parameter-matched.
    hidden = matched_classical_hidden_units(qnn_features_train.shape[1], qnn_params)

    qnn_scores, classical_scores = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        qnn = make_qnn()
        train_binary_classifier(
            qnn, qnn_features_train, y_train, qnn_features_test, y_test,
            seed=seed, epochs=EPOCHS, batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
        )
        with torch.no_grad():
            logits = qnn(torch.as_tensor(qnn_features_test, dtype=torch.float32)).numpy()
        qnn_scores.append(balanced_accuracy_score(y_test, (logits > 0).astype(int)))

        torch.manual_seed(seed)
        classical = ClassicalTinyNN(
            input_dim=qnn_features_train.shape[1], hidden_units=hidden
        )
        train_binary_classifier(
            classical, qnn_features_train, y_train, qnn_features_test, y_test,
            seed=seed, epochs=EPOCHS, batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
        )
        with torch.no_grad():
            logits = classical(
                torch.as_tensor(qnn_features_test, dtype=torch.float32)
            ).numpy()
        classical_scores.append(balanced_accuracy_score(y_test, (logits > 0).astype(int)))

    qnn_mean = float(np.mean(qnn_scores))
    classical_mean = float(np.mean(classical_scores))
    return {
        f"n_qubits_{encoding}": n_qubits,
        f"qnn_params_{encoding}": qnn_params,
        f"classical_hidden_{encoding}": hidden,
        f"balacc_qnn_{encoding}": qnn_mean,
        f"balacc_classical_{encoding}": classical_mean,
        f"gap_{encoding}": classical_mean - qnn_mean,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["svd", "native"], default="svd")
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help=(
            "Stop cleanly between datasets once this much wall clock has "
            "elapsed. For hosted runners with a session cap (Kaggle commits "
            "are 12h): the partial CSV is complete through the last finished "
            "dataset, and re-running resumes from there."
        ),
    )
    args = parser.parse_args()

    if args.mode == "svd":
        names = [
            n for n in ALL_DATASETS
            if n not in EXCLUDED and load_dataset(n).X_train.shape[1] >= args.components
        ]
        components = args.components
        tag = f"svd{components}"
    else:
        names = list(NATIVE_TRACTABLE)
        components = None
        tag = "native"

    out_dir = _REPO_ROOT / "outputs" / "a2_angle"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"angle_vs_amplitude_{tag}.csv"

    # Resume support: these runs are long and have been lost to session
    # teardown before, so completed datasets are reloaded and skipped.
    rows: list[dict] = []
    done: set[str] = set()
    if path.exists():
        existing = pd.read_csv(path)
        rows = existing.to_dict("records")
        done = set(existing["dataset"])
        print(f"resuming: {len(done)} dataset(s) already done", flush=True)

    print(f"mode={args.mode} tag={tag} datasets={len(names)}", flush=True)
    started = time.monotonic()
    for name in names:
        if args.max_seconds is not None and time.monotonic() - started > args.max_seconds:
            remaining = [n for n in names if n not in done]
            print(
                f"\n[budget] {args.max_seconds:.0f}s elapsed; stopping cleanly with "
                f"{len(remaining)} dataset(s) left: {', '.join(remaining)}",
                flush=True,
            )
            break
        if name in done:
            print(f"  [skip] {name}", flush=True)
            continue
        prep = _prepare(name, components)
        row = {
            "dataset": name,
            "set": prep["set"],
            "n_features": int(prep["x_train"].shape[1]),
        }
        # The diagnostic must be recomputed on the features actually encoded.
        amp_train, _ = _amplitude_pad(prep["x_train"])
        row["cos_class_means"] = class_mean_cosine(amp_train, prep["y_train"])
        row["trace_distance"] = class_mean_trace_distance(amp_train, prep["y_train"])

        for encoding in ("amplitude", "angle"):
            row.update(_run_arm(prep, encoding))
        rows.append(row)
        print(
            f"  {name:<18} d={row['n_features']:>2}  "
            f"cos={row['cos_class_means']:+.3f}  "
            f"gap_amp={row['gap_amplitude']:+.4f}  gap_ang={row['gap_angle']:+.4f}",
            flush=True,
        )
        # Write after every dataset so a teardown costs one dataset, not the run.
        pd.DataFrame(rows).to_csv(path, index=False)

    print(f"\nWrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
