"""Add balacc_classical_subsample to the hardware arm's CSV.

The arm stored the classical control's accuracy on the *full* test split
(``balacc_classical_full``), but the fair comparison against a hardware or
simulator result scored on a stratified *subsample* is the classical model
scored on that same subsample -- the two coincide for `breast_cancer` (whose
143-sample test split fits entirely under the 150-sample cap) but differ for
`churn` (149 of 552). This retrains nothing new that wasn't already trained by
the arm; it just re-derives the same classical model (fixed seed) and scores it
on the recorded ``test_indices`` from each cell's raw counts file. No QPU time.

    python scripts/add_hardware_subsample_classical.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from run_hardware_arm import OUT_DIR, RESULTS, _balacc, _logits, _train_cell  # noqa: E402
from run_shot_noise_arm import _features, _prepare  # noqa: E402


def main() -> int:
    if not RESULTS.exists():
        print(f"no {RESULTS} found; run the hardware arm first")
        return 1

    table = pd.read_csv(RESULTS)
    values = []
    for _, row in table.iterrows():
        name, encoding = row["dataset"], row["encoding"]
        counts_path = OUT_DIR / f"counts_{name}_{encoding}.json"
        idx = json.loads(counts_path.read_text(encoding="utf-8"))["test_indices"]

        prep = _prepare(name, 8)
        f_train, f_test, n_qubits, _ = _features(prep, encoding)
        _, classical = _train_cell(
            f_train, prep["y_train"], f_test, prep["y_test"], encoding, n_qubits, int(row["seed"]),
        )
        y_sub = prep["y_test"][idx]
        acc = _balacc(y_sub, _logits(classical, f_test[idx]))
        values.append(acc)
        print(f"  {name}/{encoding}: classical on subsample = {acc:.4f} "
              f"(full test was {row['balacc_classical_full']:.4f})", flush=True)

    table["balacc_classical_subsample"] = values
    table["gap_hardware"] = table["balacc_classical_subsample"] - table["balacc_qnn_hardware"]
    table["gap_sim_subsample"] = table["balacc_classical_subsample"] - table["balacc_qnn_sim_subsample"]
    table.to_csv(RESULTS, index=False)
    print(f"\nwrote {RESULTS} with balacc_classical_subsample, gap_hardware, gap_sim_subsample")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
