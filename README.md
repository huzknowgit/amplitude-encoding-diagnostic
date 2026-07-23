# Amplitude-Encoding Diagnostic for Quantum Classifiers

A pre-training **diagnostic** that predicts when amplitude-encoded variational
quantum classifiers will fail — before you spend any training compute — together
with **validated symmetry-breaking remedies**. Simulator-only (exact PyTorch
statevector, verified against an independent dense-NumPy reference to ~1e-7).

This repository hosts two linked studies:

1. **The A1 diagnostic paper** (flagship) — *A Pre-Training Diagnostic for
   Amplitude-Encoding Failure in Quantum Classifiers, with Validated
   Symmetry-Breaking Remedies.* See [`docs/DISSERTATION_A1.md`](docs/DISSERTATION_A1.md).
2. **The companion study** it builds on — a data-efficiency comparison of a small
   QNN against a parameter-matched classical network. See
   [`docs/DISSERTATION.md`](docs/DISSERTATION.md).

## The diagnostic in one paragraph

Real amplitude encoding maps `x` to a state whose density satisfies
`rho(x) = rho(-x)`, so any preprocessing that drives the two class means
antipodally — most commonly z-scoring of mean-shift-separated data — collapses the
encoded classes onto near-identical states and imposes a loss barrier. The
mechanism is established theory; this work supplies the missing practitioner
**workflow**: a one-pass, pre-training **risk score** (principally the class-mean
cosine, with the class-mean trace distance `T` and a cheap classical linear probe
forming a conservative go/no-go flag), plus three remedies (append-bias-feature,
positive-orthant scaling, data re-uploading) A/B-tested under a fully paired,
Holm-corrected protocol.

**Headline result (honest).** Across 15 public binary datasets, the class-mean
cosine predicts the classical-minus-QNN balanced-accuracy gap at dataset-level
Spearman `rho = -0.72` (dataset-permutation `p = 0.003`), with **10 datasets held
out** from the rule's calibration — an out-of-sample validation. Trace distance
`T` alone is non-predictive (`rho = -0.37`). The *continuous cosine risk score*
transfers out-of-sample; the *absolute binary thresholds* do not (they are
encoding-dimension-dependent), so the transferable instrument is the continuous
score, not a universal cutoff.

## Key documents

**A1 diagnostic paper**
- [docs/DISSERTATION_A1.md](docs/DISSERTATION_A1.md) — the manuscript
- [docs/A1_APPENDIX_THEORY.md](docs/A1_APPENDIX_THEORY.md) — loss-floor / Helstrom-ceiling theory
- [docs/A1_RELATED_WORK.md](docs/A1_RELATED_WORK.md) · [docs/A1_REFERENCES.md](docs/A1_REFERENCES.md) — web-verified related work and bibliography
- [docs/A1_COVER_LETTER.md](docs/A1_COVER_LETTER.md) — submission cover letter + suggested reviewers
- [A1_paper_plan.md](A1_paper_plan.md) — outline and design rationale

**Companion study**
- [docs/DISSERTATION.md](docs/DISSERTATION.md) — full dissertation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/AUDIT.md](docs/AUDIT.md) · [docs/FAIRNESS.md](docs/FAIRNESS.md) · [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) · [CHANGELOG.md](CHANGELOG.md)

## Datasets

All processed through one pipeline: train-only standardization (or a remedy
preprocessing), zero-padding to the next power of two, then amplitude
normalization. Categorical features are one-hot encoded; identifier columns dropped.

**Original five** (calibration + companion study)

| Dataset | Source | Features → encoded | Qubits |
|---|---|---|---|
| Digits 3 vs 8 | sklearn | 64 → 64 | 6 |
| Fashion-MNIST Pullover vs Coat | torchvision (capped 1,600/class, 8x8) | 64 → 64 | 6 |
| Heart Disease (Statlog) | OpenML 53 | 13 → 16 | 4 |
| Breast Cancer Wisconsin | sklearn | 30 → 32 | 5 |
| Ionosphere | OpenML 59 | 34 → 64 | 6 |

**Extended ten** (held out from threshold calibration; used for the n=15 validation)

| Dataset | OpenML id | Qubits | | Dataset | OpenML id | Qubits |
|---|---|---|---|---|---|---|
| Sonar | 40 | 6 | | Spambase | 44 | 6 |
| Pima diabetes | 37 | 3 | | German credit | 31 | 6 |
| Banknote | 1462 | 2 | | Musk (v1) | 1116 | 8 |
| QSAR biodegradation | 1494 | 6 | | Parkinsons | 1488 | 5 |
| Blood transfusion | 1464 | 2 | | Climate-model crashes | 40994 | 5 |

## Models and remedies

- **Amplitude QNN**: n amplitude-encoded qubits, 5 RY/RZ variational layers, ring
  CNOT entanglement, trainable linear readout over per-qubit Z expectations.
- **Re-uploading QNN** (`--model-variant reuploading`): Pérez-Salinas-style circuit
  that injects features through rotation angles, escaping the `rho(x) = rho(-x)`
  symmetry rather than patching it.
- **Classical NN**: parameter-matched `input → h → 1` tanh network, held identical
  across all remedy arms as the fairness anchor.
- **Preprocessing remedies** (`--preprocessing-variant`): `bias_pad` (append a
  constant feature), `positive_orthant` (min-max into a strictly positive orthant
  instead of z-scoring).

## Setup

```bash
pip install -r requirements.txt
```

## Running

Smoke test (2 seeds, 5 epochs):

```bash
python run_experiment.py --quick
```

Baseline amplitude QNN vs classical, one dataset (any of the 15):

```bash
python run_experiment.py --dataset heart --seeds 10 --epochs 80 --fractions 1.0 0.5 0.25 0.10 0.05
```

Apply a remedy (paired against the baseline):

```bash
python run_experiment.py --dataset heart --model-variant reuploading
python run_experiment.py --dataset heart --preprocessing-variant bias_pad
```

Pre-training diagnostic table (T, cosine, linear/even-quadratic probes):

```bash
python scripts/regenerate_mechanism_analysis.py --datasets all
```

**Extended n=15 validation** — diagnostics + baselines for the ten new datasets,
combined with the original five, then the dataset-level permutation correlation:

```bash
python scripts/run_expanded_suite.py --seeds 10 --epochs 80 --fractions 1.0
python scripts/balanced_accuracy_validation.py   # balanced-accuracy headline
python scripts/plot_extended_validation.py       # cosine-vs-gap scatter
```

To run the extended suite on free cloud compute (e.g. Kaggle), see
[`notebooks/kaggle_expanded_suite.ipynb`](notebooks/kaggle_expanded_suite.ipynb).

Remedy A/B statistics and figures for the A1 suite are produced by the
`qnn_vs_classical.analysis_diagnostics` CLI (paired t / Wilcoxon, Holm correction,
bootstrap CIs, Cohen's d_z, dataset-level permutation test). Companion-study
analysis: `python run_analysis.py outputs/<run_dir>`.

Each run directory under `outputs/` contains `config.json`, `data_diagnostics.json`,
`results.csv`, `histories.csv`, `predictions.csv`, `summary.csv`, a headline plot,
`report.md`, and `run.log`.

## Tests

```bash
python -m pytest
```

123 tests, including verification of the quantum simulator against an independent
NumPy dense-unitary reference, autograd-vs-finite-difference gradient checks, the
non-even re-uploading logit, the dataset-level permutation statistics, and
end-to-end artifact consistency.

Static analysis:

```bash
python -m ruff check src tests
python -m mypy src run_experiment.py run_analysis.py
```

## Interpreting outcomes honestly

The pipeline is designed to accept any outcome, and this project reports several
that cut against a naive "quantum wins" narrative: the small QNN never
significantly beats a matched classical network in the companion study; the
diagnostic's binary thresholds do **not** transfer out-of-sample even though the
continuous risk score does; and one remedy-ranking forecast was refuted (surfacing
a post-hoc, not-yet-validated hypothesis, flagged as such). Significance claims
come only from the paired tests with Holm correction, never from raw mean
differences.
