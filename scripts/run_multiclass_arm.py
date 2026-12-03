"""A2 Phase 4 -- multiclass arm: does the encoding ceiling survive K > 2?

The suite is otherwise all-binary. The framework's claim is that the encoding
fixes the hypothesis class and every downstream choice lives inside the ceiling
it sets; a ``K``-way readout is downstream, so the prediction is that the
multiclass models stay bounded by the same per-encoding ceiling, now measured as
``K``-way balanced accuracy.

Two 10-class tasks are used (digits and a 10-class Fashion-MNIST subset), plus
their 3-class restrictions to check the pattern is not specific to ``K = 10``.
Features are built here rather than through ``load_dataset``, whose bundle
pipeline binarizes by construction; the preprocessing otherwise matches the
Phase 2b arm exactly -- train-fit StandardScaler, then *uncentered* TruncatedSVD
to 8 components (centering would force class means antipodal by construction).

    python scripts/run_multiclass_arm.py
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
from sklearn.datasets import load_digits
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.group_diagnostics import (  # noqa: E402
    invariant_probe_split_balanced_accuracy,
)
from qnn_vs_classical.models_multiclass import (  # noqa: E402
    MulticlassAmplitudeQNN,
    MulticlassAngleQNN,
    MulticlassClassicalNN,
    matched_hidden_units,
    multiclass_parameter_count,
)
from qnn_vs_classical.train import set_global_seed  # noqa: E402

SEEDS = tuple(range(5))
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.03
N_LAYERS = 5
COMPONENTS = 8


def _digits_task(n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    data = load_digits()
    mask = data.target < n_classes
    return data.data[mask].astype(np.float64), data.target[mask].astype(int)


def _fashion_task(n_classes: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Fashion-MNIST via the project's cached loader, capped for runtime."""

    from qnn_vs_classical.datasets import fashion_mnist

    # The public loader binarizes by construction, so the raw arrays are taken
    # from the module's own fetch helper; the download/caching path is shared.
    try:
        X, y = fashion_mnist._load_torchvision_fashion_mnist(Path("data"))
    except Exception as exc:  # noqa: BLE001 - torchvision/data may be absent
        print(f"  [fashion unavailable] {exc}", flush=True)
        return None
    y = np.asarray(y).astype(int)
    X = np.asarray(X).reshape(len(y), -1)
    mask = y < n_classes
    X, y = X[mask], y[mask]
    keep = []
    rng = np.random.default_rng(0)
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        keep.append(rng.choice(idx, size=min(300, len(idx)), replace=False))
    sel = np.sort(np.concatenate(keep))
    return X[sel].astype(np.float64), y[sel].astype(int)


def _prepare(X: np.ndarray, y: np.ndarray, seed: int) -> dict:
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    reducer = TruncatedSVD(n_components=COMPONENTS, random_state=0).fit(x_train)
    return {
        "x_train": reducer.transform(x_train), "x_test": reducer.transform(x_test),
        "y_train": y_train, "y_test": y_test,
    }


def _amplitude_pad(X: np.ndarray) -> tuple[np.ndarray, int]:
    d = X.shape[1]
    width = 1 << (d - 1).bit_length()
    if width != d:
        X = np.hstack([X, np.zeros((X.shape[0], width - d))])
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / norms, int(np.log2(width))


def _train(model, f_train, y_train, f_test, y_test, seed) -> float:
    set_global_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    xb_all = torch.as_tensor(f_train, dtype=torch.float32)
    yb_all = torch.as_tensor(y_train, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)

    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(xb_all), generator=generator)
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            loss_fn(model(xb_all[idx]), yb_all[idx]).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predicted = model(torch.as_tensor(f_test, dtype=torch.float32)).argmax(-1).numpy()
    return float(balanced_accuracy_score(y_test, predicted))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help=(
            "Stop cleanly between (task, encoding) cells once this much wall "
            "clock has elapsed; re-running resumes from the CSV."
        ),
    )
    args = parser.parse_args()

    out_dir = _REPO_ROOT / "outputs" / "a2_phase4"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "multiclass_arm.csv"

    tasks: list[tuple[str, int, tuple[np.ndarray, np.ndarray]]] = []
    for n_classes in (3, 10):
        tasks.append((f"digits{n_classes}", n_classes, _digits_task(n_classes)))
        fashion = _fashion_task(n_classes)
        if fashion is not None:
            tasks.append((f"fashion{n_classes}", n_classes, fashion))
        else:
            print(f"  [skip] fashion{n_classes}: no raw multiclass loader available", flush=True)

    # Resume: these runs outlive a hosted session, so completed cells are
    # reloaded and skipped rather than recomputed.
    rows: list[dict] = []
    done: set[tuple[str, str]] = set()
    if path.exists():
        existing = pd.read_csv(path)
        rows = existing.to_dict("records")
        done = set(zip(existing["task"], existing["encoding"], strict=True))
        print(f"resuming: {len(done)} cell(s) already done", flush=True)

    started = time.monotonic()
    out_of_budget = False
    for name, n_classes, (X, y) in tasks:
        if out_of_budget:
            break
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
            qnn_scores, classical_scores, probe_scores = [], [], []
            for seed in SEEDS:
                prep = _prepare(X, y, seed)
                y_train, y_test = prep["y_train"], prep["y_test"]
                if encoding == "angle":
                    f_train, f_test = prep["x_train"], prep["x_test"]
                    n_qubits = f_train.shape[1]
                    make = lambda: MulticlassAngleQNN(  # noqa: E731
                        n_features=n_qubits, n_layers=N_LAYERS, n_classes=n_classes
                    )
                else:
                    f_train, n_qubits = _amplitude_pad(prep["x_train"])
                    f_test, _ = _amplitude_pad(prep["x_test"])
                    make = lambda: MulticlassAmplitudeQNN(  # noqa: E731
                        n_qubits=n_qubits, n_layers=N_LAYERS, n_classes=n_classes
                    )
                params = multiclass_parameter_count(n_qubits, N_LAYERS, n_classes)

                torch.manual_seed(seed)
                qnn_scores.append(_train(make(), f_train, y_train, f_test, y_test, seed))

                hidden = matched_hidden_units(f_train.shape[1], params, n_classes)
                torch.manual_seed(seed)
                classical = MulticlassClassicalNN(f_train.shape[1], hidden, n_classes)
                classical_scores.append(
                    _train(classical, f_train, y_train, f_test, y_test, seed)
                )
                # The ceiling probe is multiclass-native and needs no change.
                probe_scores.append(
                    invariant_probe_split_balanced_accuracy(
                        prep["x_train"], y_train, prep["x_test"], y_test, encoding
                    )
                )

            row = {
                "task": name, "n_classes": n_classes, "encoding": encoding,
                "balacc_qnn": float(np.mean(qnn_scores)),
                "balacc_classical": float(np.mean(classical_scores)),
                "probe": float(np.mean(probe_scores)),
            }
            row["gap"] = row["balacc_classical"] - row["balacc_qnn"]
            row["ceiling_violation"] = row["balacc_qnn"] - row["probe"]
            rows.append(row)
            print(
                f"  {name}/{encoding}: qnn={row['balacc_qnn']:.3f} "
                f"probe={row['probe']:.3f} classical={row['balacc_classical']:.3f}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(path, index=False)

    table = pd.DataFrame(rows)
    with (out_dir / "multiclass_arm.json").open("w") as fh:
        json.dump(
            {
                "seeds": len(SEEDS),
                "max_ceiling_violation": float(table["ceiling_violation"].max()),
                "rows": table.to_dict("records"),
            },
            fh,
            indent=2,
        )
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
