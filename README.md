# Quantum Data-Encoding Diagnostics

Pre-training **diagnostics** that predict when a quantum classifier's data encoding
has already thrown away what the task needs, before any training compute is spent.
Exact PyTorch statevector simulation, verified against an independent dense-NumPy
reference to ~1e-7 and against Qiskit, plus a small real-hardware run on IBM Quantum.

This repository holds two linked papers and the code that reproduces every number in
both:

| | Paper | Manuscript | PDF | Status |
|---|---|---|---|---|
| **A1** | *A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Evaluated Symmetry-Breaking Remedies* | [`docs/DISSERTATION_A1_v2.md`](docs/DISSERTATION_A1_v2.md) | [v2 PDF](docs/Farooq_2026_Amplitude-Encoding-Diagnostic_v2.pdf) | v1 preprint on Zenodo ([10.5281/zenodo.22323357](https://doi.org/10.5281/zenodo.22323357)); v2 revision ready to submit |
| **A2** | *The encoding is the hypothesis class: a group-indexed diagnostic that predicts which datasets fail under which quantum data embedding* | [`docs/A2_MANUSCRIPT.md`](docs/A2_MANUSCRIPT.md) | [PDF](docs/Farooq_2026_Encoding-Hypothesis-Class_A2.pdf) | complete draft, targeting npj Quantum Information |

A third, earlier study (a QNN-vs-classical data-efficiency comparison) is the
companion that A1 grew out of: [`docs/DISSERTATION.md`](docs/DISSERTATION.md).

**Start here:** [`HANDOFF.md`](HANDOFF.md) gives the current state and the
two-minute verification. [`docs/ROADMAP.md`](docs/ROADMAP.md) is the plan from here.

## The two results in one paragraph each

**A1.** Real amplitude encoding satisfies `rho(x) = rho(-x)`, so preprocessing that
drives the two class means toward opposite directions (routine z-scoring often does)
collapses the classes onto near-identical quantum states. A1 turns that known
mechanism into a one-pass, pre-training **risk score**: the class-mean cosine. Across
15 public datasets, 10 of them held out from calibration, the pooled cosine association
with the classical-minus-QNN balanced-accuracy gap is Spearman `rho = -0.72`
(dataset-permutation `p = 0.003`); restricted to the ten held-out datasets it points the
same way but is suggestive rather than conclusive (`rho = -0.64`, `p = 0.055`). Three
remedies (bias padding, positive-orthant scaling, data re-uploading) recover both
flagged calibration datasets under a paired, Holm-corrected protocol, though not always
to classical parity and not without side effects. A fixed binary cutoff does **not**
transfer out of sample; the continuous score is a tentative ranking to confirm against
a classical baseline.

**A2.** An encoding is a choice of hypothesis class: whatever group leaves the encoded
state invariant caps the achievable accuracy, and no ansatz can recover it. For
amplitude encoding the group-indexed diagnostic reduces *exactly* to A1's. On 30
datasets, a training-free ceiling-difference instrument predicts the
encoding-attributable gap (`rho = +0.786`, `p < 1e-4`); a pre-registered synthetic
test passes 4 of 5 predictions, including a reversal where amplitude encoding wins.
Negative results are reported as such: a pre-registered null failed
(`rho = -0.363`, `p = 0.049`), and swapping encodings helps on only 15 of 30 datasets.
A four-cell IBM Quantum run (`ibm_marrakesh`) shows the simulator's encoding ranking
surviving real noise, n = 2, one seed.

No quantum advantage is claimed anywhere; the contribution is diagnostic.

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` is the loose list. `requirements-lock.txt` pins the exact versions
that produced the v2.0.0 release. Real-device submission additionally needs
`pip install qiskit-ibm-runtime` (or `pip install -e .[hardware]`).

## Verify everything (~2 minutes)

```bash
python -m pytest tests/ -q                      # 192 passed
python scripts/verify_manuscript_claims.py      # 50 A2 claims, 0 mismatches
python scripts/verify_references.py             # 11 entries, 10 citations, 0 dangling/orphan
python scripts/make_figures.py                  # A2 figures 1-5 + Table 1, byte-reproducible
python -m ruff check src tests scripts kaggle run_experiment.py run_analysis.py
python -m mypy src run_experiment.py run_analysis.py
```

## Build the papers and the release

Both papers are LaTeX in `docs/latex/` (MiKTeX or TeX Live, `pdflatex` twice):

```bash
cd docs/latex && pdflatex A1_v2.tex && pdflatex A1_v2.tex
```

One command builds submission-ready bundles for both papers (LaTeX source plus
figures, compiled and checked), the code archive for Zenodo, and a SHA-256 manifest:

```bash
python scripts/package_release.py
```

Output goes to `dist/release-<version>/`, which git ignores. See
[`docs/RELEASE.md`](docs/RELEASE.md) for what each file is for and where it gets
uploaded.

## Running experiments

Smoke test (2 seeds, 5 epochs):

```bash
python run_experiment.py --quick
```

Amplitude QNN vs a parameter-matched classical network, one dataset:

```bash
python run_experiment.py --dataset heart --seeds 10 --epochs 80 --fractions 1.0 0.5 0.25 0.10 0.05
```

A1 remedies (paired against the baseline):

```bash
python run_experiment.py --dataset heart --model-variant reuploading
python run_experiment.py --dataset heart --preprocessing-variant bias_pad
```

A1 diagnostics and the n = 15 validation:

```bash
python scripts/regenerate_mechanism_analysis.py --datasets all
python scripts/run_expanded_suite.py --seeds 10 --epochs 80 --fractions 1.0
python scripts/balanced_accuracy_validation.py
python scripts/plot_extended_validation.py
python scripts/postfix_gaps.py
```

A2 arms: `scripts/run_angle_encoding_arm.py`, `scripts/group_indexed_diagnostic.py`,
`scripts/run_phase3c_prospective.py`, `scripts/run_shot_noise_arm.py`,
`scripts/run_multiclass_arm.py`. The long ones run headless on Kaggle; see
[`kaggle/README.md`](kaggle/README.md). The hardware arm
(`scripts/run_hardware_arm.py`) is a dry run unless `--submit` is passed.

## Repository layout

```
src/qnn_vs_classical/   simulator, models (amplitude, angle, re-uploading, noisy,
                        multiclass), diagnostics, remedies, datasets, statistics,
                        Qiskit export and hardware counts-to-logit reconstruction
scripts/                experiment arms, analyses, figure generation, verifiers,
                        release packaging
tests/                  191 tests, incl. simulator vs dense-NumPy and vs Qiskit
docs/                   manuscripts, PDFs, LaTeX, figures, references, status boards
outputs/                committed result artifacts the papers cite (others ignored)
kaggle/                 headless Kaggle runner for the long A2 arms
```

## Citation

See [`CITATION.cff`](CITATION.cff). A1 (v1 preprint):

> Farooq, M. H. (2026). *A Pre-Training Diagnostic for Amplitude-Encoding Failure in
> Quantum Classifiers, with Validated Symmetry-Breaking Remedies.* Preprint, Zenodo.
> https://doi.org/10.5281/zenodo.22323357

## Interpreting outcomes honestly

The pipeline is built to accept any outcome, and both papers report several that cut
against a tidy story: the small QNN never significantly beats a matched classical
network; A1's binary thresholds do not transfer even though its continuous score
does; one of A1's remedy forecasts was refuted; one of A2's pre-registered
predictions failed and another weakened at scale. Significance claims come only from
paired tests with Holm correction or dataset-level permutation tests, never from raw
mean differences or pseudo-replicated pooling.
