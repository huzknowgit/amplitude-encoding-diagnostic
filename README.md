# Quantum Neural Network vs. Classical Neural Network

A reproducible **data-efficiency comparison** between a small variational quantum
neural network (QNN, statevector-simulated in PyTorch) and a parameter-matched
classical neural network on binary classification tasks.

**Research question:** does the QNN outperform, match, or underperform a small
classical NN in held-out accuracy as the available training data shrinks?

Key documents:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — component map and data flow
- [docs/AUDIT.md](docs/AUDIT.md) — pre-publication audit findings
- [docs/FAIRNESS.md](docs/FAIRNESS.md) — fairness-control checklist
- [docs/DISSERTATION.md](docs/DISSERTATION.md) — full dissertation
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — reproducibility checklist
- [CHANGELOG.md](CHANGELOG.md) — audit repairs

## Datasets

The default task uses `sklearn.datasets.load_digits`, restricted to digits 3 vs 8.
Each image is 8x8 pixels, so the 64-pixel vector maps exactly to 6 amplitude-encoded
qubits. The same amplitude-normalized vectors are supplied to both models.

The experiment runner supports the same protocol on:

| Dataset | Source | Features → encoded | Qubits |
|---|---|---|---|
| Heart Disease (Statlog) | OpenML id 53 | 13 → 16 | 4 |
| Digits 3 vs 8 | sklearn | 64 → 64 | 6 |
| Fashion-MNIST Pullover vs Coat | torchvision (capped at 1,600/class, resized 8x8) | 64 → 64 | 6 |
| Breast Cancer Wisconsin | sklearn | 30 → 32 | 5 |
| Ionosphere | OpenML id 59 | 34 → 64 | 6 |

Tabular datasets are standardized using statistics fit on the training split only,
zero-padded to the next power-of-two dimension, then amplitude-normalized.

## Models

- **QNN**: n amplitude-encoded qubits, 5 RY/RZ variational layers, ring CNOT
  entanglement, trainable linear readout over per-qubit Z expectations. Simulated
  with a fast dense-unitary statevector implementation (verified against an
  independent reference; exact autograd gradients).
- **Classical NN**: input → h → 1 tanh network, with h chosen so parameter counts
  match the QNN as closely as possible (exactly 67 = 67 on 64-dim tasks;
  approximate otherwise — counts are reported in every table).
- **Shared procedure**: BCE-with-logits, Adam, same learning rate, batch size,
  epochs, fixed train/test split, and identical stratified subset per
  seed/fraction condition. Fractions: 100/50/25/10/5% of the training pool;
  10 seeds by default.

## Setup

```powershell
pip install -r requirements.txt
```

## Running experiments

Quick smoke run (2 seeds, 5 epochs, 2 fractions):

```powershell
python .\run_experiment.py --quick
```

Paper-grade single dataset:

```powershell
python .\run_experiment.py --seeds 10 --epochs 80 --fractions 1.0 0.5 0.25 0.10 0.05
```

Full dataset suite (one subdirectory per dataset + `combined_summary.csv`):

```powershell
python .\run_experiment.py --all-datasets --seeds 10 --epochs 80 --fractions 1.0 0.5 0.25 0.10 0.05
```

Each run directory under `outputs/` contains:

| File | Contents |
|---|---|
| `config.json` | exact settings + full software/hardware environment |
| `data_diagnostics.json` | class balance, dimensions, normalization checks |
| `results.csv` | one row per model/fraction/seed: accuracy, loss, timing, memory, gradient diagnostics |
| `histories.csv` | per-epoch train loss and test accuracy for every run |
| `predictions.csv` | final test-set logits and labels for every run |
| `checkpoints/*.pt` | trained model state_dicts |
| `summary.csv` | grouped mean/std/95%-CI accuracy table |
| `accuracy_vs_training_fraction.png` | headline plot |
| `report.md` | written summary with fairness notes |
| `run.log` | timestamped training log |

## Statistical analysis and figures

After a run finishes:

```powershell
python .\run_analysis.py outputs\<run_dir>
```

This writes `statistical_analysis.csv` (paired t-test, Wilcoxon signed-rank,
bootstrap 95% CIs, Cohen's d_z, Holm-Bonferroni correction), `auc_per_seed.csv`,
`statistical_report.md`, and publication figures under `figures/` (training
curves, box plots, confusion matrices, ROC/PR curves, gradient diagnostics,
runtime comparison; suites also get a cross-dataset significance heatmap).

## Useful variants

```powershell
python .\run_experiment.py --classes 4 9 --seeds 10 --epochs 80   # other digit pair
python .\run_experiment.py --dataset breast_cancer --quick        # one dataset
python .\run_experiment.py --seed-list 0,3,8,11,19 --epochs 80    # explicit seeds
python .\run_experiment.py --device cuda --quick                  # CUDA (CPU usually faster here)
```

## Tests

```powershell
python -m pytest
```

46 tests, including verification of the quantum simulator against an independent
NumPy dense-unitary reference, autograd-vs-finite-difference gradient checks,
unitarity, determinism, and end-to-end artifact consistency.

Static analysis:

```powershell
python -m ruff check src tests run_experiment.py run_analysis.py
python -m mypy src run_experiment.py run_analysis.py
```

## Interpreting outcomes honestly

The pipeline is designed to accept any outcome. If the QNN underperforms, that is
still valid evidence as long as the gradient diagnostics show the model was
trainable and the comparison was controlled. Inspect `initial_grad_*` columns in
`results.csv` before tuning: near-zero gradients across all QNN conditions point
to a trainability issue; healthy gradients with weak accuracy suggest the chosen
circuit/encoding does not exploit the task better than the classical baseline.
Significance claims must come from `run_analysis.py` (paired tests with Holm
correction), never from raw mean differences.
