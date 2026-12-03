"""A2 Phase 4 -- execute trained models on IBM Quantum hardware.

The budget is **ten minutes of QPU time and it does not come back**, so this
script is built around that constraint rather than around convenience.

What the run can and cannot claim
---------------------------------
Training stays in simulation; only *inference* runs on the device. That is the
honest and cheap thing to do, and it is what the paper needs: evidence that the
trained model's decisions survive a real readout.

Two scope limits follow from the budget and must be stated wherever these
numbers appear. **One seed**, so the hardware column carries no seed variance
and will not equal the 5- and 10-seed means reported in sections 5.2 and 5.5.
**A subsample of the test split** (default 150, stratified), so its balanced
accuracy is noisier than the full-split figure; the simulator is therefore
re-scored on the *same* subsample and that is the only fair comparison in the
output. ``balacc_qnn_sim_full`` is context, not the baseline.

**It is not a hardware re-ranking of the two encodings, and must not be written
up as one.** The two arms are not equally exposed to device noise: amplitude is
3 qubits x 5 layers (~15 CNOTs), angle is 8 qubits x 5 layers (~40 CNOTs) plus
routing overhead on real connectivity. The deeper circuit is penalised by depth,
independent of anything about encodings. The supported claim is *per-encoding
agreement between hardware and simulator*; the transpiled two-qubit-gate count
is recorded per cell so the asymmetry is visible in the data rather than merely
asserted in prose.

Safety design
-------------
* **Dry run is the default.** ``--submit`` is required to touch a device, so a
  mistyped command costs nothing.
* **Nothing is checked for the first time on hardware.** The counts-to-logit
  path is pinned offline against the verified simulator in
  ``tests/test_hardware_run.py``, including a per-basis-state bit-ordering test.
* **Calibrate before committing.** ``--calibrate`` submits a handful of circuits
  and reports measured QPU usage, so the full run is planned from a measurement
  rather than from an estimate.
* **Raw counts are written the moment they arrive**, before any analysis, so a
  crash in the scoring code cannot destroy paid-for data.
* **A budget ledger** (``outputs/a2_hardware/usage_ledger.json``) accumulates
  reported usage across invocations.
* **Resume**: completed (dataset, encoding) cells are skipped.

Credentials
-----------
This script never takes a token as an argument and never prints one. Supply it
the way IBM intends -- either a saved account, or ``IBM_QUANTUM_TOKEN`` in the
environment:

    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=...)

Usage
-----
    python scripts/run_hardware_arm.py                       # dry run, free
    python scripts/run_hardware_arm.py --submit --calibrate   # ~16 circuits
    python scripts/run_hardware_arm.py --submit               # the real run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
for _path in (str(_SRC), str(_REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Reuse the shot-noise arm's preprocessing verbatim rather than restating it.
# The hardware numbers are only comparable to sections 5.2/5.5 if the SVD, the
# padding and the split are bit-identical, and a copied helper would drift.
from run_shot_noise_arm import _features, _prepare  # noqa: E402

from qnn_vs_classical.hardware_export import (  # noqa: E402
    amplitude_circuit,
    angle_circuit,
    model_logit,
    statevector_to_project_order,
)
from qnn_vs_classical.hardware_run import (  # noqa: E402
    counts_from_pub,
    expectations_from_counts,
    sample_counts,
    stratified_subsample,
)
from qnn_vs_classical.models import (  # noqa: E402
    AmplitudeQNN,
    ClassicalTinyNN,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.models_angle import AngleQNN, angle_parameter_count  # noqa: E402
from qnn_vs_classical.train import train_binary_classifier  # noqa: E402

OUT_DIR = _REPO_ROOT / "outputs" / "a2_hardware"
LEDGER = OUT_DIR / "usage_ledger.json"
RESULTS = OUT_DIR / "hardware_arm.csv"

# Two datasets whose predicted ordering is opposite, so the run tests the
# paper's claim rather than merely demonstrating that a circuit executes:
#   breast_cancer  probe_advantage +0.230, amplitude gap +0.340 vs angle -0.006
#   churn          probe_advantage -0.027, amplitude gap +0.031 vs angle +0.077
DEFAULT_DATASETS = ("breast_cancer", "churn")

# Matches run_shot_noise_arm so the trained model is the same object the rest of
# Phase 4 reports.
EPOCHS = 80
BATCH_SIZE = 16
LEARNING_RATE = 0.03
N_LAYERS = 5


# ---------------------------------------------------------------------------
# Simulation side (fully testable offline)
# ---------------------------------------------------------------------------


def _train_cell(f_train, y_train, f_test, y_test, encoding, n_qubits, seed):
    """Train the QNN and its parameter-matched classical control, in simulation."""

    torch.manual_seed(seed)
    if encoding == "angle":
        model = AngleQNN(n_features=n_qubits, n_layers=N_LAYERS)
        params = angle_parameter_count(n_qubits, N_LAYERS)
    else:
        model = AmplitudeQNN(n_qubits=n_qubits, n_layers=N_LAYERS)
        params = qnn_parameter_count(n_qubits, N_LAYERS)
    train_binary_classifier(
        model, f_train, y_train, f_test, y_test, seed=seed,
        epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )

    torch.manual_seed(seed)
    hidden = matched_classical_hidden_units(f_train.shape[1], params)
    classical = ClassicalTinyNN(input_dim=f_train.shape[1], hidden_units=hidden)
    train_binary_classifier(
        classical, f_train, y_train, f_test, y_test, seed=seed,
        epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    )
    return model, classical


def _logits(model, features) -> np.ndarray:
    with torch.no_grad():
        return model(torch.as_tensor(features, dtype=torch.float32)).numpy()


def _balacc(y_true, logits) -> float:
    return float(balanced_accuracy_score(y_true, (np.asarray(logits) > 0).astype(int)))


def _build_circuits(model, features, encoding: str, n_qubits: int):
    """One measured circuit per sample, in the project's qubit convention."""

    theta = model.theta.detach().numpy()
    circuits = []
    for row in features:
        if encoding == "angle":
            circuit = angle_circuit(row, theta, n_qubits)
        else:
            circuit = amplitude_circuit(row, theta, n_qubits)
        # measure_all maps qubit i -> clbit i, and the transpiler preserves that
        # mapping through routing, so counts keys stay in virtual-qubit order.
        # expectations_from_counts depends on exactly this (see its docstring).
        circuit.measure_all()
        circuits.append(circuit)
    return circuits


def _dry_run_counts(circuits, n_qubits: int, shots: int, seed: int) -> list[dict]:
    """Exercise the whole pipeline offline by sampling the exact distribution.

    Uses the same :func:`sample_counts` key format the device path produces, so
    the dry run genuinely tests the scoring code rather than a shortcut.
    """

    from qiskit.quantum_info import Statevector

    counts_list = []
    for index, circuit in enumerate(circuits):
        # Statevector cannot simulate a circuit containing measurements.
        unmeasured = circuit.remove_final_measurements(inplace=False)
        amplitudes = np.asarray(Statevector(unmeasured).data)
        probabilities = statevector_to_project_order(np.abs(amplitudes) ** 2, n_qubits)
        counts_list.append(sample_counts(probabilities, shots, n_qubits, seed=seed + index))
    return counts_list


# ---------------------------------------------------------------------------
# Device side (the surface that cannot be tested without an account)
# ---------------------------------------------------------------------------


def _reported_qpu_seconds(job):
    """Read billed QPU time via the documented ``RuntimeJobV2.usage`` method.

    ``job.usage(partial=True)`` is the API IBM documents for this (checked
    against the installed qiskit-ibm-runtime 0.49 client -- ``metrics()``'s
    ``usage`` dict is not it and was silently returning nothing before this
    fix). Even with ``partial=True`` the number can read as 0 immediately
    after ``result()`` returns if IBM's usage accounting has not caught up
    yet, so the caller must not treat 0.0 here as proof nothing was billed --
    check the IBM Quantum dashboard for the job id if this looks suspicious.
    Never fatal, since the counts are already written to disk regardless.
    """

    try:
        return float(job.usage(partial=True))
    except Exception as exc:  # pragma: no cover - depends on live service
        return f"unavailable ({type(exc).__name__}: {exc})"


# Resolved once and reused. Letting ``least_busy`` run per cell would be a real
# confound: the amplitude and angle arms could land on different devices with
# different error rates, and the per-encoding comparison would then partly
# measure which machine was free.
_BACKEND_CACHE: dict[str, object] = {}


def _resolve_backend(backend_name: str | None, min_qubits: int):
    """Pick the device once, then keep using it for every cell in the run."""

    if "backend" in _BACKEND_CACHE:
        backend = _BACKEND_CACHE["backend"]
        if backend.num_qubits < min_qubits:
            raise RuntimeError(
                f"backend {backend.name} has {backend.num_qubits} qubits but a "
                f"cell needs {min_qubits}; pin a larger device with --backend"
            )
        return backend

    from qiskit_ibm_runtime import QiskitRuntimeService

    # The token is read from the environment and never logged. Older clients do
    # not accept a channel argument, hence the fallback.
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if token:
        try:
            service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
        except TypeError:  # pragma: no cover - depends on client version
            service = QiskitRuntimeService(token=token)
    else:
        service = QiskitRuntimeService()

    if backend_name:
        backend = service.backend(backend_name)
    else:
        # `operational=True` is the documented kwarg filter. A `simulator=False`
        # filter is deliberately NOT passed: IBMBackend exposes no `simulator`
        # field on the current platform (checked against qiskit-ibm-runtime
        # 0.49), so that filter can match nothing and raise instead of
        # selecting a device. Cloud simulators are retired, so it buys nothing.
        try:
            backend = service.least_busy(
                operational=True, min_num_qubits=min_qubits
            )
        except Exception as exc:  # pragma: no cover - depends on live service
            print(f"  least_busy(operational=True) failed ({exc}); retrying "
                  f"without filters", flush=True)
            backend = service.least_busy(min_num_qubits=min_qubits)
    print(f"  backend selected for the whole run: {backend.name} "
          f"({backend.num_qubits} qubits)", flush=True)
    _BACKEND_CACHE["backend"] = backend
    return backend


def _run_on_backend(circuits, shots: int, backend_name: str | None, min_qubits: int):
    """Transpile and execute on a real device. Returns (counts, stats)."""

    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    backend = _resolve_backend(backend_name, min_qubits)

    pass_manager = generate_preset_pass_manager(optimization_level=3, backend=backend)
    isa_circuits = pass_manager.run(circuits)
    two_qubit = int(
        np.mean([_two_qubit_count(circuit) for circuit in isa_circuits])
    )
    depth = int(np.mean([circuit.depth() for circuit in isa_circuits]))
    print(f"  transpiled: mean depth {depth}, mean 2q gates {two_qubit}", flush=True)

    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_circuits, shots=shots)
    print(f"  job id: {job.job_id()} -- waiting", flush=True)
    result = job.result()
    counts = [counts_from_pub(pub) for pub in result]
    stats = {
        "backend": backend.name,
        "twoq_gates": two_qubit,
        "depth": depth,
        "qpu_seconds": _reported_qpu_seconds(job),
        "job_id": job.job_id(),
    }
    return counts, stats


def _two_qubit_count(circuit) -> int:
    return sum(count for name, count in circuit.count_ops().items() if name in
               ("cx", "cz", "ecr", "cnot"))


# IBM's heavy-hex lattice has girth 12, so a CNOT *ring* over n <= 8 qubits is
# not embeddable and the router must insert SWAPs. A line is the realistic
# best case for a contiguous block of qubits, so it is the honest pre-flight
# proxy: measured here at 43 two-qubit gates for the 3-qubit amplitude circuit
# and 157 for the 8-qubit angle circuit, against 15 and 40 logical.
_PREFLIGHT_BASIS = ("ecr", "rz", "sx", "x")


def _preflight_cost(circuit, n_qubits: int) -> tuple[int, int]:
    """Estimate transpiled cost against line connectivity, with no backend."""

    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    transpiled = transpile(
        circuit,
        coupling_map=CouplingMap.from_line(n_qubits),
        basis_gates=list(_PREFLIGHT_BASIS),
        optimization_level=3,
        seed_transpiler=0,
    )
    return _two_qubit_count(transpiled), transpiled.depth()


def _survival_estimate(two_qubit_gates: int, error_rate: float = 0.005) -> float:
    """Crude circuit-fidelity proxy: (1 - e)^(2q gates). Order of magnitude only."""

    return float((1.0 - error_rate) ** two_qubit_gates)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------


def _load_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return {"entries": [], "total_qpu_seconds": 0.0}


def _record_usage(kind, backend, circuits, shots, seconds, job_id=None) -> None:
    ledger = _load_ledger()
    ledger["entries"].append(
        {
            "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "kind": kind,
            "backend": backend,
            "circuits": circuits,
            "shots": shots,
            "qpu_seconds": seconds,
            "job_id": job_id,
        }
    )
    if isinstance(seconds, (int, float)):
        ledger["total_qpu_seconds"] = float(ledger["total_qpu_seconds"]) + float(seconds)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        print(
            f"  [ledger] this cell: {seconds:.2f}s -- cumulative reported QPU "
            f"time: {ledger['total_qpu_seconds']:.2f}s of your budget",
            flush=True,
        )
        if seconds == 0.0 and kind != "DRY RUN":
            print(
                "  [ledger] WARNING: this job reported 0.0s. That can mean IBM's "
                "usage accounting has not caught up yet (job.usage(partial=True) "
                "is allowed to read 0 right after result() returns) -- it does "
                "NOT prove nothing was billed. Check the IBM Quantum dashboard "
                f"for job {ledger['entries'][-1]['job_id'] or '(see above)'} "
                "before trusting this ledger.",
                flush=True,
            )
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        print(
            f"  [ledger] WARNING: could not read usage for this job ({seconds}). "
            f"The ledger's cumulative total ({ledger['total_qpu_seconds']:.2f}s) "
            f"does NOT include this cell. Check the IBM Quantum dashboard "
            f"directly before submitting more.",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--encodings", nargs="+", default=["amplitude", "angle"])
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=150,
                        help="test samples per (dataset, encoding) cell")
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", default=None,
                        help="device name; default is the least busy real device")
    parser.add_argument("--submit", action="store_true",
                        help="actually run on hardware (otherwise a free dry run)")
    parser.add_argument("--calibrate", action="store_true",
                        help="submit only --calibrate-circuits circuits, to measure cost")
    parser.add_argument("--calibrate-circuits", type=int, default=16)
    parser.add_argument("--max-circuits", type=int, default=800,
                        help="hard ceiling; the run aborts rather than exceeding it")
    parser.add_argument("--max-twoq", type=int, default=200,
                        help=("skip a cell whose transpiled two-qubit gate count "
                              "exceeds this; such a circuit returns noise, not data"))
    parser.add_argument("--force-deep", action="store_true",
                        help="run cells that exceed --max-twoq anyway")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mode = "CALIBRATE" if (args.submit and args.calibrate) else (
        "SUBMIT" if args.submit else "DRY RUN"
    )
    print(f"=== hardware arm: {mode} ===", flush=True)
    if not args.submit:
        print("no device will be contacted; pass --submit to run for real\n", flush=True)

    done: set[tuple[str, str]] = set()
    rows: list[dict] = []
    if RESULTS.exists():
        existing = pd.read_csv(RESULTS)
        rows = existing.to_dict("records")
        done = set(zip(existing["dataset"], existing["encoding"], strict=True))
        print(f"resuming: {len(done)} cell(s) already recorded", flush=True)

    # Plan first, so the circuit budget is known before anything is submitted.
    plan: list[dict] = []
    for name in args.datasets:
        prep = _prepare(name, args.components)
        if prep is None:
            print(f"  [skip] {name}: fewer than {args.components} features", flush=True)
            continue
        for encoding in args.encodings:
            if (name, encoding) in done:
                print(f"  [skip] {name}/{encoding}: already done", flush=True)
                continue
            f_train, f_test, n_qubits, _ = _features(prep, encoding)
            index = stratified_subsample(prep["y_test"], args.max_samples, seed=args.seed)
            plan.append(
                {
                    "dataset": name, "encoding": encoding, "prep": prep,
                    "f_train": f_train, "f_test": f_test, "n_qubits": n_qubits,
                    "index": index,
                }
            )

    if not plan:
        print("nothing to do")
        return 0

    total_circuits = sum(len(cell["index"]) for cell in plan)
    if args.submit and args.calibrate:
        total_circuits = min(total_circuits, args.calibrate_circuits)
    print(f"\nplanned: {len(plan)} cell(s), {total_circuits} circuits "
          f"x {args.shots} shots", flush=True)
    if total_circuits > args.max_circuits:
        print(f"ABORT: {total_circuits} circuits exceeds --max-circuits "
              f"{args.max_circuits}. Lower --max-samples or raise the ceiling "
              f"deliberately.", flush=True)
        return 2

    for cell in plan:
        name, encoding = cell["dataset"], cell["encoding"]
        prep, n_qubits, index = cell["prep"], cell["n_qubits"], cell["index"]
        y_test = prep["y_test"]
        y_sub = y_test[index]
        f_test_sub = cell["f_test"][index]
        print(f"\n--- {name}/{encoding}: {n_qubits} qubits, "
              f"{len(index)} of {len(y_test)} test samples", flush=True)

        model, classical = _train_cell(
            cell["f_train"], prep["y_train"], cell["f_test"], y_test,
            encoding, n_qubits, args.seed,
        )
        sim_logits_full = _logits(model, cell["f_test"])
        sim_logits_sub = sim_logits_full[index]
        sim_full = _balacc(y_test, sim_logits_full)
        sim_sub = _balacc(y_sub, sim_logits_sub)
        classical_full = _balacc(y_test, _logits(classical, cell["f_test"]))
        print(f"  simulator: full {sim_full:.3f}, subsample {sim_sub:.3f}, "
              f"classical {classical_full:.3f}", flush=True)

        circuits = _build_circuits(model, f_test_sub, encoding, n_qubits)
        if args.submit and args.calibrate:
            circuits = circuits[: args.calibrate_circuits]

        # Pre-flight: routing cost is knowable locally and for free, so a cell
        # that cannot survive the device is refused before any QPU time is spent.
        pre_twoq, pre_depth = _preflight_cost(circuits[0], n_qubits)
        survival = _survival_estimate(pre_twoq)
        print(f"  pre-flight (line connectivity): {pre_twoq} 2q gates, "
              f"depth {pre_depth}, crude survival ~{survival:.2f}", flush=True)
        if pre_twoq > args.max_twoq and not args.force_deep:
            print(f"  SKIP: {pre_twoq} two-qubit gates exceeds --max-twoq "
                  f"{args.max_twoq}. This cell would likely return noise. "
                  f"Pass --force-deep to run it anyway.", flush=True)
            continue

        if args.submit:
            counts_list, stats = _run_on_backend(
                circuits, args.shots, args.backend, n_qubits
            )
        else:
            counts_list = _dry_run_counts(circuits, n_qubits, args.shots, args.seed)
            # Logical, not transpiled: no device coupling map is applied in a
            # dry run, so the real 2q count will be higher after routing.
            stats = {
                "backend": "dry-run (sampled from the exact distribution)",
                "twoq_gates": _two_qubit_count(circuits[0]),
                "depth": circuits[0].depth(),
                "qpu_seconds": 0.0,
                "job_id": None,
            }
            print(f"  logical (untranspiled): depth {stats['depth']}, "
                  f"2q gates {stats['twoq_gates']}", flush=True)

        # Persist raw counts BEFORE any scoring: paid-for data must survive a
        # bug in the analysis below.
        # Calibration counts go to their own file so they cannot overwrite the
        # real run's data.
        suffix = "_calib" if (args.submit and args.calibrate) else ""
        raw_path = OUT_DIR / f"counts_{name}_{encoding}{suffix}.json"
        raw_path.write_text(
            json.dumps(
                {
                    "dataset": name, "encoding": encoding, "n_qubits": n_qubits,
                    "shots": args.shots, "seed": args.seed,
                    "test_indices": [int(i) for i in index[: len(counts_list)]],
                    "stats": stats, "counts": counts_list,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  raw counts -> {raw_path.relative_to(_REPO_ROOT)}", flush=True)
        _record_usage(mode, stats["backend"], len(counts_list), args.shots,
                      stats["qpu_seconds"], job_id=stats.get("job_id"))

        measured = np.array(
            [
                model_logit(model, expectations_from_counts(counts, n_qubits))
                for counts in counts_list
            ]
        )
        scored = len(measured)
        y_scored = y_sub[:scored]
        hardware_acc = _balacc(y_scored, measured)
        reference_acc = _balacc(y_scored, sim_logits_sub[:scored])
        agreement = float(
            np.mean((measured > 0) == (sim_logits_sub[:scored] > 0))
        )
        logit_mae = float(np.mean(np.abs(measured - sim_logits_sub[:scored])))
        print(f"  hardware:  {hardware_acc:.3f}  (simulator on the same "
              f"{scored}: {reference_acc:.3f})", flush=True)
        print(f"  sign agreement {agreement:.3f}, logit MAE {logit_mae:.4f}", flush=True)

        if args.calibrate and args.submit:
            print("\ncalibration cell complete -- check the ledger above, then "
                  "re-run without --calibrate.", flush=True)
            return 0

        rows.append(
            {
                "dataset": name, "encoding": encoding, "n_qubits": n_qubits,
                "backend": stats["backend"], "job_id": stats["job_id"],
                "seed": args.seed, "shots": args.shots,
                "n_samples_scored": scored, "n_test_full": len(y_test),
                "balacc_classical_full": classical_full,
                "balacc_qnn_sim_full": sim_full,
                "balacc_qnn_sim_subsample": reference_acc,
                "balacc_qnn_hardware": hardware_acc,
                "gap_sim_full": classical_full - sim_full,
                "deviation_hw_vs_sim": hardware_acc - reference_acc,
                "sign_agreement": agreement,
                "logit_mae": logit_mae,
                "transpiled_twoq_gates": stats["twoq_gates"],
                "transpiled_depth": stats["depth"],
                "qpu_seconds": stats["qpu_seconds"],
            }
        )
        pd.DataFrame(rows).to_csv(RESULTS, index=False)

    print(f"\nwrote {RESULTS.relative_to(_REPO_ROOT)} ({len(rows)} rows)")
    if not args.submit:
        print("\nThis was a DRY RUN. Numbers above come from sampling the exact\n"
              "distribution, not from a device. Re-run with --submit --calibrate\n"
              "first, then --submit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
