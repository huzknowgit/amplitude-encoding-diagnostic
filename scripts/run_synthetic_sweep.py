"""Sweep the synthetic class-angle dataset and record paired model accuracies.

For each ``(cos_theta, seed)`` the runner builds the synthetic bundle, trains
the paired ``ClassicalTinyNN`` (parameter-matched to the QNN) and
``AmplitudeQNN`` with the paper suite's shared protocol, and records test
accuracy and AUC. Per-bundle geometric diagnostics (class-mean cosine, trace
distance, Helstrom ceiling) are computed from ``qnn_vs_classical.diagnostics``
when available; that module is written in a parallel worktree, so it is
imported defensively and the corresponding columns are filled with NaN (with a
warning) when it is absent.

Outputs
-------
``<output-dir>/sweep_results.csv`` : tidy results, one row per (cos, seed, model).
``<output-dir>/sweep_config.json`` : all resolved CLI parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

# Allow running as a standalone script (``python scripts/run_synthetic_sweep.py``)
# without an installed package by putting the repo's ``src`` on the path.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
from sklearn.metrics import roc_auc_score
from torch import nn

from qnn_vs_classical.datasets.synthetic import load_dataset
from qnn_vs_classical.models import (
    AmplitudeQNN,
    ClassicalTinyNN,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.train import set_global_seed, train_binary_classifier

try:  # The diagnostics module is authored in a parallel worktree.
    from qnn_vs_classical.diagnostics import (
        class_mean_cosine,
        class_mean_trace_distance,
        helstrom_ceiling,
    )

    _DIAGNOSTICS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when module is absent
    _DIAGNOSTICS_AVAILABLE = False

    def class_mean_cosine(*_: object, **__: object) -> float:
        return float("nan")

    def class_mean_trace_distance(*_: object, **__: object) -> float:
        return float("nan")

    def helstrom_ceiling(*_: object, **__: object) -> float:
        return float("nan")


DEFAULT_COS_VALUES: tuple[float, ...] = (
    -1.0,
    -0.98,
    -0.95,
    -0.9,
    -0.8,
    -0.6,
    -0.3,
    0.0,
    0.5,
)

# Paper suite hyperparameters (see experiment.ExperimentConfig / train.py).
BATCH_SIZE = 16
LEARNING_RATE = 0.03
QNN_LAYERS = 5

CSV_COLUMNS = [
    "cos_theta_target",
    "cos_class_means",
    "trace_distance",
    "helstrom_ceiling",
    "model",
    "seed",
    "test_accuracy",
    "final_train_loss",
    "test_auc",
    "n_train",
    "n_test",
]


def _make_paired_models(input_dim: int, n_qubits: int, seed: int) -> dict[str, nn.Module]:
    """Build the same paired models the experiment pipeline uses, under one seed.

    Mirrors ``experiment._make_models``: the classical hidden width is matched
    to the QNN parameter count, and both models are initialized after reseeding
    so their initializations are paired.
    """

    hidden_units = matched_classical_hidden_units(
        input_dim, qnn_parameter_count(n_qubits, QNN_LAYERS)
    )
    set_global_seed(seed)
    classical = ClassicalTinyNN(input_dim=input_dim, hidden_units=hidden_units)
    set_global_seed(seed)
    qnn = AmplitudeQNN(n_qubits=n_qubits, n_layers=QNN_LAYERS)
    return {"ClassicalTinyNN": classical, "AmplitudeQNN": qnn}


def _diagnostics_for_bundle(bundle: object) -> dict[str, float]:
    """Compute per-bundle geometric diagnostics (NaN when module unavailable)."""

    if not _DIAGNOSTICS_AVAILABLE:
        return {
            "cos_class_means": float("nan"),
            "trace_distance": float("nan"),
            "helstrom_ceiling": float("nan"),
        }
    X_train = bundle.X_train  # type: ignore[attr-defined]
    y_train = bundle.y_train  # type: ignore[attr-defined]
    t_value = float(class_mean_trace_distance(X_train, y_train))
    return {
        "cos_class_means": float(class_mean_cosine(X_train, y_train)),
        "trace_distance": t_value,
        "helstrom_ceiling": float(helstrom_ceiling(t_value)),
    }


def run_sweep(
    cos_values: Sequence[float],
    seeds: Sequence[int],
    epochs: int,
    output_dir: Path,
    *,
    load_dataset_fn: Callable[..., object] = load_dataset,
) -> Path:
    """Run the full sweep and write ``sweep_results.csv`` and ``sweep_config.json``.

    Returns the path to the results CSV.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sweep_results.csv"

    if not _DIAGNOSTICS_AVAILABLE:
        warnings.warn(
            "qnn_vs_classical.diagnostics unavailable; "
            "cos_class_means/trace_distance/helstrom_ceiling filled with NaN.",
            RuntimeWarning,
            stacklevel=2,
        )

    rows: list[dict[str, object]] = []
    for cos_theta in cos_values:
        for seed in seeds:
            bundle = load_dataset_fn(cos_theta=cos_theta, split_seed=2027, data_seed=7 + seed)
            diagnostics = _diagnostics_for_bundle(bundle)
            n_train = int(bundle.X_train.shape[0])  # type: ignore[attr-defined]
            n_test = int(bundle.X_test.shape[0])  # type: ignore[attr-defined]

            models = _make_paired_models(
                bundle.input_dimension,  # type: ignore[attr-defined]
                bundle.n_qubits,  # type: ignore[attr-defined]
                seed=seed,
            )
            for model_name, model in models.items():
                history = train_binary_classifier(
                    model,
                    bundle.X_train,  # type: ignore[attr-defined]
                    bundle.y_train,  # type: ignore[attr-defined]
                    bundle.X_test,  # type: ignore[attr-defined]
                    bundle.y_test,  # type: ignore[attr-defined]
                    seed=seed,
                    epochs=epochs,
                    batch_size=BATCH_SIZE,
                    learning_rate=LEARNING_RATE,
                )
                y_test = np.asarray(bundle.y_test)  # type: ignore[attr-defined]
                logits = np.asarray(history.final_test_logits)
                if len(np.unique(y_test)) < 2:
                    test_auc = float("nan")
                else:
                    test_auc = float(roc_auc_score(y_test, logits))

                rows.append(
                    {
                        "cos_theta_target": float(cos_theta),
                        "cos_class_means": diagnostics["cos_class_means"],
                        "trace_distance": diagnostics["trace_distance"],
                        "helstrom_ceiling": diagnostics["helstrom_ceiling"],
                        "model": model_name,
                        "seed": int(seed),
                        "test_accuracy": float(history.final_test_accuracy),
                        "final_train_loss": float(history.final_train_loss),
                        "test_auc": test_auc,
                        "n_train": n_train,
                        "n_test": n_test,
                    }
                )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cos-values",
        type=float,
        nargs="+",
        default=list(DEFAULT_COS_VALUES),
        help="Target class-mean cosines to sweep.",
    )
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds (0..N-1).")
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs per run.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/synthetic_sweep"),
        help="Directory for sweep_results.csv and sweep_config.json.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke run: 2 cos values, 1 seed, 5 epochs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.quick:
        cos_values: list[float] = [-1.0, 0.5]
        n_seeds = 1
        epochs = 5
    else:
        cos_values = list(args.cos_values)
        n_seeds = int(args.seeds)
        epochs = int(args.epochs)

    seeds = list(range(n_seeds))
    output_dir = Path(args.output_dir)

    config = {
        "cos_values": cos_values,
        "seeds": n_seeds,
        "epochs": epochs,
        "output_dir": str(output_dir),
        "quick": bool(args.quick),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "qnn_layers": QNN_LAYERS,
        "diagnostics_available": _DIAGNOSTICS_AVAILABLE,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sweep_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    csv_path = run_sweep(cos_values, seeds, epochs, output_dir)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
