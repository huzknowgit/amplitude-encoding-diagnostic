# Data Efficiency of Small Variational Quantum Neural Networks: A Controlled Comparison with Parameter-Matched Classical Networks

**An Undergraduate Honours Dissertation**

*Author: Huzaifa Farook*
*Date: 2 July 2026*
*Repository: qnn-vs-classical, version 0.2.0*

---

## Abstract

Variational quantum machine learning models are frequently conjectured to be more *data-efficient* than classical models of comparable size, yet controlled empirical evidence at matched parameter budgets is scarce. This dissertation presents a systematically controlled comparison between a small amplitude-encoded variational quantum neural network (QNN) and a parameter-matched classical neural network on five public binary classification tasks (Digits 3-vs-8, Fashion-MNIST Pullover-vs-Coat, Heart Disease Statlog, Breast Cancer Wisconsin, and Ionosphere). Both models receive identical amplitude-normalized inputs, identical stratified training subsets at five training-set fractions (100% down to 5%), identical optimization procedure (binary cross-entropy, Adam, fixed epoch budget), and identical seeds, in a fully paired experimental design repeated over ten seeds per condition. The QNN is simulated exactly with a verified PyTorch statevector implementation providing analytic gradients. Statistical evaluation uses paired t-tests and Wilcoxon signed-rank tests with Holm-Bonferroni correction, bootstrap confidence intervals, and paired effect sizes. Across 500 training runs, the QNN never significantly outperformed the classical baseline at any training-set size (0 of 25 conditions). On the three image-derived tasks the models were statistically indistinguishable (all differences ≤ 1.4 percentage points); on both standardized tabular tasks the classical network was significantly better at every size (13.5-39.0 points, Holm-corrected p ≤ 0.01, |d_z| ≥ 1.4), with the deficit *growing* as data shrank. The deficit is traced to a verified structural cause: the amplitude-encoded Pauli-Z architecture computes an even quadratic form (f(x) = f(−x) exactly), which cannot separate the near-antipodal class means that standardization produces; a classical model restricted to the same even-quadratic function class reproduces the QNN's accuracy ceiling within ~3 points on all five datasets. Gradient diagnostics confirm the QNN was trainable throughout, ruling out barren-plateau artifacts. The study contributes: (i) a fully reproducible, fairness-audited open pipeline; (ii) exact-simulation evidence *against* the data-efficiency conjecture at the ~50-70 parameter scale, with a mechanism-level explanation and a falsifiable follow-up prediction; and (iii) verified-simulator engineering (independent-reference validation; exact ~7x operator-fusion speedup).

---

## Acknowledgements

*(Placeholder: the author thanks the maintainers of the open-source scientific Python ecosystem — PyTorch, NumPy, SciPy, scikit-learn, pandas, and Matplotlib — on which this work builds.)*

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Literature Review](#2-literature-review)
3. [Background](#3-background)
4. [Methodology](#4-methodology)
5. [Implementation Details](#5-implementation-details)
6. [Datasets](#6-datasets)
7. [Experimental Setup](#7-experimental-setup)
8. [Results](#8-results)
9. [Statistical Analysis](#9-statistical-analysis)
10. [Discussion](#10-discussion)
11. [Limitations and Threats to Validity](#11-limitations-and-threats-to-validity)
12. [Future Work](#12-future-work)
13. [Conclusion](#13-conclusion)
14. [References](#14-references)
15. [Appendices](#appendix-a-per-run-report-artifacts)

## List of Figures

- Figure 1: Held-out accuracy versus training-pool fraction, per dataset (`<dataset>/accuracy_vs_training_fraction.png`)
- Figure 2: Training dynamics (loss and held-out accuracy per epoch) per dataset (`<dataset>/figures/training_curves.png`)
- Figure 3: Per-seed accuracy distributions (box plots) per dataset (`<dataset>/figures/accuracy_boxplots.png`)
- Figure 4: Confusion matrices at 100% and 5% data per dataset (`<dataset>/figures/confusion_matrices.png`)
- Figure 5: ROC and precision-recall curves per dataset (`<dataset>/figures/roc_pr_curves.png`)
- Figure 6: Initial gradient magnitudes (trainability diagnostics) per dataset (`<dataset>/figures/gradient_diagnostics.png`)
- Figure 7: Cross-dataset accuracy-difference heatmap with significance markers (`figures/difference_heatmap.png`)
- Figure 8: Training-time comparison across datasets (`figures/runtime_comparison.png`)

## List of Tables

- Table 1: Dataset characteristics and encodings
- Table 2: Model architectures and parameter counts
- Table 3: Shared hyperparameters
- Table 4: Cross-dataset accuracy summary (from `combined_summary.csv`)
- Table 5: Paired statistical comparison (from `statistical_analysis.csv`)

---

## 1. Introduction

### 1.1 Research motivation

Quantum machine learning (QML) sits at the intersection of two fields with very different maturity levels. Quantum computing offers, in principle, access to state spaces whose dimension grows exponentially with the number of qubits, and variational quantum circuits — parameterized unitaries trained by classical gradient descent — have emerged as the leading candidate for near-term quantum learning models [Benedetti et al., 2019; Cerezo et al., 2021]. A recurring hope in this literature is that quantum models might learn from *fewer examples* than classical models of similar capacity, because amplitude encoding embeds a normalized data vector into an entangled state on logarithmically many qubits and the circuit manipulates the entire vector with a small number of parameters [Schuld and Petruccione, 2018; Abbas et al., 2021].

That hope is difficult to evaluate from the existing literature. Published comparisons frequently differ from their classical baselines in parameter count, preprocessing, optimizer, training budget, or number of repetitions, and positive results obtained on hand-picked tasks resist generalization [Huang et al., 2021]. Meanwhile, negative theoretical results — most prominently the barren-plateau phenomenon, in which gradients of random deep circuits vanish exponentially in qubit count [McClean et al., 2018] — raise the possibility that small variational models underperform not because quantum features are useless but because the models are hard to train.

This dissertation asks a deliberately narrow, answerable question:

> **RQ: Given identical amplitude-encoded inputs, identical training procedure, and matched parameter budgets, does a small variational QNN outperform, match, or underperform a small classical neural network in held-out accuracy as the amount of training data shrinks?**

The question is narrow by design. It does not ask whether quantum computers will ever beat classical learning pipelines in general — the classical baseline is intentionally restricted to the same unit-norm inputs and the same ~50-70 parameter budget as the QNN, not the best classical model money can buy. It asks whether, *within that controlled setting*, the quantum parameterization extracts more from less data.

### 1.2 Research questions

- **RQ1 (data efficiency).** Across training-pool fractions of 100%, 50%, 25%, 10% and 5%, how does the held-out accuracy of the QNN compare with the parameter-matched classical network, per dataset and per fraction?
- **RQ2 (statistical reliability).** Which of the observed differences survive paired significance testing with multiple-comparison correction at ten seeds per condition?
- **RQ3 (trainability).** Do initial gradient magnitudes indicate that the QNN is trainable at this scale (i.e., that any underperformance is not a trivial vanishing-gradient artifact)?
- **RQ4 (cost).** What is the computational cost (wall-clock time, memory) of the exactly simulated QNN relative to the classical model?

### 1.3 Contributions

1. A **fairness-audited, fully reproducible pipeline** for paired QNN/classical comparisons: identical inputs, splits, subsets, optimization, seeds; all raw artifacts (per-epoch histories, final logits, checkpoints) persisted; single-command reproduction.
2. A **verified exact simulator**: the PyTorch statevector implementation is cross-checked against an independent dense-unitary NumPy reference (max logit deviation ~1e-7) and against finite-difference gradients, and is ~7x faster than a naive gate-by-gate implementation through mathematically exact operator fusion.
3. **Empirical evidence on the data-efficiency conjecture** at the small-model scale across five public datasets, with conservative statistics (paired tests, Holm correction, bootstrap CIs, effect sizes).
4. **Trainability diagnostics** linking the results to the barren-plateau literature.

### 1.4 Dissertation structure

Section 2 reviews related work. Section 3 develops the quantum-computing and neural-network background needed to define the models. Section 4 gives the experimental design and its mathematical formulation. Sections 5-7 document implementation, datasets, and setup. Sections 8-9 report results and statistics; Sections 10-13 interpret, qualify, and conclude.

---

## 2. Literature Review

**Variational quantum models.** Parameterized quantum circuits (PQCs) trained by classical optimizers were proposed as machine-learning models in several near-simultaneous works: quantum circuit learning [Mitarai et al., 2018], circuit-centric quantum classifiers [Schuld et al., 2020], and quantum neural networks for near-term processors [Farhi and Neven, 2018]. Benedetti et al. [2019] survey the family. These models are the natural fit for noisy intermediate-scale quantum (NISQ) hardware [Preskill, 2018], since they require only shallow circuits and expectation-value measurements, with the optimization loop running classically [Cerezo et al., 2021].

**Encodings.** How classical data enters the circuit dominates what the model can express [Schuld and Petruccione, 2018]. *Amplitude encoding* stores a normalized vector x in R^(2^n) directly as the amplitudes of an n-qubit state, achieving exponential compression in qubit count at the price of a state-preparation circuit whose depth is, in general, exponential in n [Möttönen et al., 2005; Shende et al., 2006; Plesch and Brukner, 2011]. This study simulates amplitude encoding exactly and therefore sidesteps the preparation cost, a choice discussed further in Section 11. Alternative encodings (angle encoding, data re-uploading [Pérez-Salinas et al., 2020]) trade qubit count for circuit depth and expressivity.

**Expressivity and claimed advantages.** Abbas et al. [2021] argue via an effective-dimension analysis that certain QNNs possess higher capacity and faster training than classical networks with the same parameter count — one of the few explicitly parameter-matched comparisons — though on specific, favourable tasks. Havlíček et al. [2019] demonstrate kernel-based quantum classifiers on hardware. Schuld [2021] shows that many supervised quantum models are formally kernel methods, which frames their statistical behaviour in classical learning-theoretic terms. Huang et al. [2021] sharpen the discussion by showing that the *data* can confer or destroy quantum advantage: with enough training data, classical models can learn to match quantum models on many tasks, and genuine advantage requires specific structure. Caro et al. [2022] prove generalization bounds for QML models that scale favourably with the number of trainable gates — one theoretical motivation for the data-efficiency conjecture tested here.

**Trainability.** McClean et al. [2018] show that sufficiently deep random PQCs concentrate: gradients vanish exponentially in qubit count ("barren plateaus"). At 4-6 qubits and 5 layers, this study's circuits are well below the asymptotic regime, but the phenomenon motivates the small-angle initialization used here (Section 4.4) and the recorded initial-gradient diagnostics [cf. Grant et al., 2019].

**Empirical comparisons and methodology.** Systematic, fair classical-vs-quantum comparisons remain rare; methodological guidance from classical ML applies directly. Demšar [2006] discusses statistical comparison of classifiers over multiple runs; this study follows the paired-design recommendations (identical folds/subsets across the compared models, nonparametric complements to t-tests) and adds Holm's [1979] correction across conditions, Efron's [1979] bootstrap for interval estimates, and Cohen's [1988] effect sizes.

**Positioning.** Relative to prior work, this study is deliberately small-scale but strictly controlled: it fixes essentially every free variable that has confounded published comparisons (inputs, splits, subsets, optimizer, budget, seeds, parameter count within achievable limits) and reports every outcome including negative ones, an approach argued for across empirical ML [LeCun et al., 2015; Demšar, 2006].

---

## 3. Background

### 3.1 Quantum computing fundamentals

**States.** A qubit is a unit vector in C^2 with basis states |0> and |1>. An n-qubit register lives in the tensor-product space (C^2)^(⊗n) = C^(2^n); a pure state is

    |psi> = sum_{i=0}^{2^n - 1} alpha_i |i>,   sum_i |alpha_i|^2 = 1,

where |i> denotes the computational basis state whose binary expansion is i. This project uses the **big-endian** convention: qubit 0 is the most significant bit of i.

**Gates.** Deterministic evolution is unitary: |psi'> = U|psi> with U†U = I. The single-qubit rotations used here are

    RY(θ) = [[cos(θ/2), −sin(θ/2)],
             [sin(θ/2),  cos(θ/2)]],

    RZ(θ) = [[e^{−iθ/2}, 0],
             [0,  e^{+iθ/2}]].

A gate G acting on qubit q of an n-qubit register acts as I^{⊗q} ⊗ G ⊗ I^{⊗(n−q−1)}. The two-qubit CNOT gate flips a target qubit conditioned on a control qubit; on basis states, CNOT_{c→t}|i> = |i XOR (bit_c(i) · 2^{pos_t})>. Because it permutes basis states, its action on a statevector is an index permutation — the property the simulator exploits.

**Measurement.** Measuring the Pauli-Z observable on qubit q yields expectation

    <Z_q> = sum_i |alpha_i|^2 · z_q(i),   z_q(i) = +1 if bit_q(i)=0 else −1,

a differentiable function of the state's probability vector.

**Amplitude encoding.** A data vector x in R^d with d = 2^n and ||x||_2 = 1 is loaded as alpha_i = x_i. Vectors of other dimensions are zero-padded to the next power of two and L2-normalized. Encoding is exponentially compact in qubits (64 features → 6 qubits) but physically requires a state-preparation routine of depth O(2^n) in general [Möttönen et al., 2005]; in exact simulation the state is set directly.

### 3.2 Variational quantum neural networks

A variational QNN is the map

    f_θ(x) = w · m(U(θ) |x>) + b,

where |x> is the encoded state, U(θ) a parameterized unitary (the *ansatz*), m(·) a vector of measured expectations, and (w, b) a classical readout. Training minimizes a loss on f_θ(x) by gradient descent; in exact simulation the gradient ∂f/∂θ is available analytically through automatic differentiation (on hardware one would use parameter-shift rules [Mitarai et al., 2018]).

The ansatz used here (defined precisely in Section 4.3) is a standard hardware-efficient layout: alternating single-qubit RY/RZ rotations and a ring of CNOTs. RY rotations move probability mass between basis states (real rotations); RZ rotations introduce relative phases; CNOT rings create entanglement so that later rotations act on correlated subspaces. With L layers the model has 2Ln rotation angles.

### 3.3 Classical neural networks

A one-hidden-layer network with h units computes

    g(x) = W2 · tanh(W1 x + b1) + b2,   W1 in R^{h×d}, W2 in R^{1×h},

with h(d+2)+1 trainable parameters. With h = 1 and d = 64 this is 67 parameters — exactly the QNN's count at n = 6, L = 5 (2·5·6 + 6 + 1 = 67). Such a network is a *projection-pursuit*-style model: it learns one (or h) linear direction(s) of the input and a scalar nonlinearity — a sensible minimal baseline at this parameter budget. Universal-approximation results require h to grow, so both models here are strongly capacity-limited by design; the question is which parameterization uses its budget more efficiently.

**Loss.** Both models emit one logit z and are trained with binary cross-entropy with logits,

    L(z, y) = −[y·log σ(z) + (1−y)·log(1−σ(z))],   σ(z) = 1/(1+e^{−z}),

using the numerically stable log-sum-exp form (`BCEWithLogitsLoss`).

**Optimizer.** Adam [Kingma and Ba, 2015] with shared learning rate for both models (Section 7.3).

---

## 4. Methodology

### 4.1 Experimental design

The design is **fully paired**. For each dataset D, training-pool fraction f in {1.0, 0.5, 0.25, 0.10, 0.05}, and seed s in {0,...,9}:

1. A stratified subset S_{f,s} of the fixed training pool is drawn once (deterministically from (f, s)).
2. Both models are initialized under the same seed s, trained on the *same* S_{f,s} with the same shuffled minibatch order (same seeded generator), the same loss, the same optimizer and learning rate, and the same fixed epoch budget.
3. Both are evaluated on the *same* fixed held-out test set (stratified 25% split, split seed 2027, drawn before any training).

The per-seed accuracy difference Δ_{f,s} = acc_QNN − acc_classical is the unit of statistical analysis (Section 4.6). Pairing removes between-subset and between-split variance from the comparison, substantially increasing power at a fixed number of repetitions [Demšar, 2006].

Test-set hygiene: per-epoch test accuracy is recorded for monitoring and figures but never influences training — there is no early stopping and no checkpoint selection; the final epoch is always the reported model.

### 4.2 Mathematical formulation of the task

Given a binary dataset {(x_i, y_i)}, y_i in {0,1}, all preprocessing produces unit vectors x̃_i in R^{2^n} (Section 6). Both models are trained to minimize the empirical BCE risk over the training subset; the reported metric is held-out accuracy

    acc = (1/|T|) · sum_{(x̃,y) in T} 1[σ(f(x̃)) ≥ 0.5 ⟺ y = 1],

on the fixed test set T with the standard threshold (logit ≥ 0). Saved logits additionally support threshold-free metrics (ROC/PR analysis, Section 9).

### 4.3 Quantum circuit description

For n qubits and L layers with parameters θ in R^{L×n×2}:

    |psi_0> = sum_i x̃_i |i>                          (amplitude encoding)
    |psi_l> = P_ring · [ ⊗_{q=0}^{n−1} RZ(θ_{l,q,1}) RY(θ_{l,q,0}) ] · |psi_{l−1}>,  l = 1..L

where P_ring = CNOT_{n−1→0} ··· CNOT_{1→2} CNOT_{0→1} is the ring entangler (skipped when n < 2; a self-CNOT is undefined). The readout is

    f_θ(x) = sum_{q=0}^{n−1} w_q <Z_q>_{psi_L} + b,

with trainable w in R^n, b in R. Total parameters: 2Ln + n + 1. The defaults are L = 5 layers, giving 67 (n=6), 56 (n=5), 45 (n=4) parameters.

Because every CNOT is a basis-state permutation, P_ring is itself a single permutation; and because the per-qubit rotations act on disjoint qubits, their tensor product is one 2^n × 2^n unitary. The implementation exploits both facts (Section 5.2) — an *exact* algebraic regrouping, not an approximation.

### 4.4 Initialization policy

- **QNN.** Angles θ ~ N(0, 1/(nL)) · I. The 1/sqrt(nL) scale keeps the initial circuit close to identity, avoiding the scrambled/high-concentration regime associated with barren plateaus in deeper circuits [McClean et al., 2018; Grant et al., 2019]; readout weights start uniform (w_q = 1/n) and b = 0, so the initial logit is a mean of Z-expectations of a near-product state. Initial gradient magnitudes are recorded per run to verify trainability empirically (RQ3).
- **Classical.** PyTorch's default (Kaiming-uniform) initialization for linear layers.
- Both models are constructed under `set_global_seed(s)` so their random draws are reproducible and seed-paired. The distributions necessarily differ across architectures (the parameters have different semantics); policy, seed, and trial count are identical.

### 4.5 Parameter matching

The classical hidden width h is chosen to minimize |h(d+2)+1 − (2Ln+n+1)|, ties toward smaller h.

**Table 2: Model architectures and parameter counts per dataset.**

| Dataset | Encoded dim d | Qubits n | QNN params (2Ln+n+1) | Classical h | Classical params (h(d+2)+1) |
|---|---|---|---|---|---|
| Digits, Fashion-MNIST, Ionosphere | 64 | 6 | 67 | 1 | 67 (exact match) |
| Breast Cancer | 32 | 5 | 56 | 2 | 69 |
| Heart | 16 | 4 | 45 | 2 | 37 |

On 64-dimensional tasks the match is exact. The residuals elsewhere are reported in every results table; note their sign differs across datasets (classical has *fewer* parameters on heart, *more* on breast cancer), so the imbalance does not systematically favour either architecture across the suite.

### 4.6 Evaluation metrics and statistical procedure

Primary metric: held-out accuracy. Secondary: ROC AUC from saved logits; training loss; wall-clock training time; initial gradient magnitudes.

For each (dataset, fraction), over seeds s = 0..9:

- **Paired t-test** on {Δ_{f,s}} (H0: mean difference 0).
- **Wilcoxon signed-rank test** as the nonparametric complement (accuracy differences over 10 seeds need not be normal; ties handled by the standard procedure) [Wilcoxon, 1945].
- **Shapiro-Wilk** on the differences, advisory only, to indicate which test is more trustworthy.
- **Bootstrap 95% CI** of the mean difference (10,000 seeded resamples, percentile method) [Efron, 1979].
- **Effect size** Cohen's d_z = mean(Δ)/sd(Δ) for paired designs [Cohen, 1988].
- **Holm-Bonferroni correction** across the five fractions within each dataset, separately per test family [Holm, 1979]. A condition is called significant only if the *corrected* p < 0.05.

With 10 seeds the power is limited; the analysis explicitly reports non-significant conditions as "no detectable difference at this sample size", never as equivalence.

---

## 5. Implementation Details

### 5.1 Software architecture

The pipeline is a small `src`-layout Python package (`qnn_vs_classical`) with strict separation of concerns: dataset loaders (`datasets/`), models (`models.py`), the shared training procedure (`train.py`), orchestration (`experiment.py`), descriptive reporting (`reporting.py`), inferential statistics (`analysis.py`), and figures (`figures.py`). Two CLI entry points (`run_experiment.py`, `run_analysis.py`) cover execution and post-hoc analysis. Every run persists: `config.json` (settings + full software/hardware environment), `data_diagnostics.json`, `results.csv` (one row per model/fraction/seed), `histories.csv` (per-epoch curves), `predictions.csv` (final test logits), `checkpoints/*.pt` (trained weights), `summary.csv`, a plot, a markdown report, and a timestamped log. See `docs/ARCHITECTURE.md`.

### 5.2 The statevector simulator

The QNN forward pass is implemented as dense linear algebra in PyTorch (complex64):

1. All L·n fused rotation gates RZ(θ_z)RY(θ_y) — each the 2×2 matrix
   [[e^{−iz}cos y, −e^{−iz}sin y], [e^{+iz}sin y, e^{+iz}cos y]] with y = θ_y/2, z = θ_z/2 —
   are built in one vectorized pass over the parameter tensor.
2. Per layer, the n gates are combined into one 2^n × 2^n unitary with Kronecker products, batched across layers via `einsum`.
3. The CNOT ring, being a composition of basis-state permutations, is precomposed once at construction into a single index permutation and applied as a row permutation of the layer unitary.
4. Each layer then costs one (batch × 2^n) @ (2^n × 2^n) matrix multiplication.

Every step is an exact algebraic identity; the fusion changes operation count, not mathematics. Verification (all in the test suite):

- Logits match an independently written NumPy dense-unitary reference to ≤ 2e-7 across five circuit sizes (1-6 qubits).
- Layer unitaries satisfy U†U = I to 1e-5 (complex64).
- The forward pass preserves total probability to 1e-5.
- Autograd gradients match central finite differences to ~6e-5.
- Training is bit-reproducible for a fixed seed.

The fused implementation reduced forward+backward wall-clock from ~34 ms to ~4.7 ms per 16-sample batch (6 qubits, 5 layers, CPU), a ~7× speedup that makes the 500-run suite practical, without changing any result beyond ~1e-7 numerical noise.

Gradients are exact autograd derivatives through the simulator — the idealized, noise-free limit of what parameter-shift estimation would provide on hardware.

### 5.3 Reproducibility engineering

Python/torch/numpy/pandas/scikit-learn versions, platform, processor, and thread count are recorded in every `config.json`. Global seeding covers Python, NumPy, and torch; deterministic torch kernels are requested. The train/test split seed (2027) is separate from trial seeds. Subset draws use `subset_seed = s + 10,000·round(1000f)` so every (fraction, seed) condition has a disjoint deterministic RNG stream. `results.csv` is rewritten after every run so an interrupted sweep retains partial results. See `docs/REPRODUCIBILITY.md` for the full checklist.

---

## 6. Datasets

**Table 1: Dataset characteristics.** All tasks are binary; all inputs end as unit-norm vectors in R^{2^n}.

| Dataset | Source | Classes | Raw features | Encoded dim | Qubits | Train pool | Test set |
|---|---|---|---|---|---|---|---|
| Digits 3 vs 8 | sklearn `load_digits` | 3 / 8 | 64 (8×8 px) | 64 | 6 | 267 | 90 |
| Fashion-MNIST | torchvision | Pullover / Coat | 784 → resized 64 | 64 | 6 | 2,400 | 800 |
| Heart (Statlog) | OpenML id 53 | absent / present | 13 | 16 | 4 | 202 | 68 |
| Breast Cancer | sklearn | malignant / benign | 30 | 32 | 5 | 426 | 143 |
| Ionosphere | OpenML id 59 | bad / good | 34 | 64 | 6 | 263 | 88 |

Digits and Breast Cancer Wisconsin ship with scikit-learn; Fashion-MNIST is the
benchmark of Xiao et al. [2017]; Ionosphere is the radar-return task of Sigillito
et al. [1989]; Heart (Statlog) is the UCI/Statlog heart-disease task served by
OpenML.

Preprocessing, applied identically for both models:

- **Digits**: pixel values divided by 16 (into [0,1]), then amplitude normalization. 64 = 2^6 exactly.
- **Fashion-MNIST**: official train and test sets merged (one uniform split protocol across datasets), classes 2 (Pullover) vs 4 (Coat), pixels scaled to [0,1], bilinear resize 28×28 → 8×8, then amplitude normalization. The pool is capped at 1,600 samples/class (stratified, deterministic in the split seed) so that its pool size (2,400) is commensurate with the other datasets (200-430); without the cap, the "5% fraction" condition would contain more data than other datasets' *full* pools, breaking the cross-dataset interpretation of "fraction".
- **Tabular (heart, breast cancer, ionosphere)**: standardization with mean/variance fit on the training split only (no test leakage), zero-padding to the next power of two, amplitude normalization.

Class balance, dimensions, and normalization checks for every run are recorded in `data_diagnostics.json`.

The train/test split is stratified 75/25 with split seed 2027, fixed once per dataset. Training subsets are stratified draws from the training pool with at least one sample per class.

## 7. Experimental Setup

### 7.1 Hardware

All experiments ran on CPU (the recorded environment for the reported run appears in `outputs/final_suite/suite_config.json`, including processor string and thread count). For 4-6-qubit statevectors, batched CPU linear algebra outperforms GPU dispatch overhead at these sizes.

### 7.2 Software

Python 3.13.7, PyTorch 2.12.1+cpu, NumPy 2.3.1, scikit-learn 1.9.0, SciPy 1.16.3, pandas and Matplotlib as recorded per run. OS: Windows 10 Pro (10.0.19045).

### 7.3 Hyperparameters

**Table 3: Shared hyperparameters (both models, all datasets).**

| Hyperparameter | Value | Notes |
|---|---|---|
| Loss | BCE with logits | numerically stable form |
| Optimizer | Adam (β1=0.9, β2=0.999) | PyTorch defaults |
| Learning rate | 0.03 | shared; see Section 11 |
| Batch size | 16 | |
| Epochs | 80 | fixed budget, no early stopping |
| Fractions | 1.0, 0.5, 0.25, 0.10, 0.05 | of the training pool |
| Seeds | 0..9 (10 per condition) | |
| Test split | 25%, stratified, seed 2027 | fixed before training |
| QNN layers | 5 | |
| QNN init | θ ~ N(0, 1/(nL)) | near-identity start |
| Classical hidden width | parameter-matched (Section 4.5) | |

No per-model hyperparameter tuning was performed. This is deliberate: tuning either model separately would break the controlled comparison; the shared configuration was fixed *before* the final suite was run. The consequences are examined in Section 11.

---

## 8. Results

All numbers in this and the following sections come from the executed final suite
(`outputs/final_suite`, 2026-07-02): 5 datasets × 5 fractions × 10 seeds × 2 models
= 500 training runs, all completed without failures, NaNs, or non-finite gradients.
Raw artifacts: `results.csv`, `histories.csv`, `predictions.csv`, and 100 checkpoints
per dataset.

### 8.1 Headline accuracy results

**Table 4: Mean held-out accuracy (%) over 10 seeds (QNN − classical difference in
percentage points).** Source: `combined_summary.csv`.

| Dataset | Fraction | Classical | QNN | Diff (pp) |
|---|---|---|---|---|
| breast_cancer | 100% | 99.3 | 78.4 | −20.9 |
| breast_cancer | 50% | 98.8 | 75.4 | −23.4 |
| breast_cancer | 25% | 98.0 | 71.6 | −26.4 |
| breast_cancer | 10% | 97.1 | 67.0 | −30.1 |
| breast_cancer | 5% | 96.9 | 57.8 | −39.0 |
| digits | 100% | 98.9 | 99.0 | +0.1 |
| digits | 50% | 97.9 | 97.3 | −0.6 |
| digits | 25% | 97.0 | 96.0 | −1.0 |
| digits | 10% | 96.1 | 95.3 | −0.8 |
| digits | 5% | 94.8 | 93.4 | −1.3 |
| fashion_mnist | 100% | 80.0 | 80.0 | −0.0 |
| fashion_mnist | 50% | 80.4 | 79.1 | −1.3 |
| fashion_mnist | 25% | 79.2 | 79.1 | −0.0 |
| fashion_mnist | 10% | 77.5 | 78.3 | +0.8 |
| fashion_mnist | 5% | 75.8 | 76.2 | +0.3 |
| heart | 100% | 76.5 | 60.7 | −15.7 |
| heart | 50% | 78.1 | 55.4 | −22.6 |
| heart | 25% | 71.5 | 57.5 | −14.0 |
| heart | 10% | 70.6 | 57.1 | −13.5 |
| heart | 5% | 70.0 | 56.5 | −13.5 |
| ionosphere | 100% | 91.2 | 91.0 | −0.2 |
| ionosphere | 50% | 90.3 | 89.0 | −1.4 |
| ionosphere | 25% | 86.9 | 85.7 | −1.2 |
| ionosphere | 10% | 81.4 | 80.2 | −1.1 |
| ionosphere | 5% | 78.2 | 77.0 | −1.1 |

Three regimes are visible (Figure 7, `figures/difference_heatmap.png`):

1. **Standardized tabular tasks (breast cancer, heart): the classical model wins
   decisively at every fraction**, by 13.5-39.0 pp. The gap *widens* as data
   shrinks on breast cancer (−20.9 pp at 100% → −39.0 pp at 5%): the opposite of
   the data-efficiency conjecture.
2. **Image tasks (digits, Fashion-MNIST): near-ties at every fraction** (|diff|
   ≤ 1.3 pp). The only positive QNN means anywhere occur on Fashion-MNIST at the
   two smallest fractions (+0.8, +0.3 pp) and digits at 100% (+0.1 pp); none is
   statistically significant (Section 9).
3. **Ionosphere: small consistent classical edge in accuracy** (0.2-1.4 pp, not
   significant) — but the QNN has *higher* mean ROC AUC (0.932 vs 0.886),
   i.e., it ranks the test set better while its default threshold is worse
   calibrated.

### 8.2 Training dynamics

Per-epoch curves (Figure 2 per dataset) show both models converging smoothly within
the 80-epoch budget; no oscillation or divergence in any of the 500 runs. Final
training losses expose *why* the tabular gaps arise:

| Dataset (fraction 1.0) | Classical final train BCE | QNN final train BCE |
|---|---|---|
| breast_cancer | 0.017 | 0.380 |
| heart | 0.221 | 0.382 |
| digits | 0.001 | 0.010 |
| fashion_mnist | 0.429 | 0.436 |
| ionosphere | 0.090 | 0.094 |

On breast cancer the classical model drives training loss to ~0.02 while the QNN
plateaus at 0.38 — the QNN **underfits the training data itself**; its deficit is
expressivity on this task, not generalization. Conversely, at the 5% fraction the
QNN fits its small training subsets well (train BCE 0.07-0.16 on the tabular tasks)
yet still generalizes poorly (56-58% test accuracy): what it can fit at small n does
not align with the true decision rule. Section 10.2 gives the structural explanation.

### 8.3 Trainability diagnostics (RQ3)

Initial gradient magnitudes (`initial_grad_abs_mean`) for the QNN lie between
1.5e-3 and 1.8e-2 across all 250 QNN runs — two to three orders of magnitude above
any vanishing-gradient regime, and of the same order as the classical model's
(Figure 6). No run triggered the non-finite-loss or non-finite-gradient guards.
**The QNN was trainable everywhere; its underperformance is not a barren-plateau
artifact.** This is consistent with expectation: at 4-6 qubits and 5 layers with
near-identity initialization, the circuits are far from the deep-random regime of
McClean et al. [2018].

### 8.4 Computational cost (RQ4)

Mean wall-clock training time per run: **QNN 6.49 s vs classical 1.38 s** (~4.7×;
Figure 8), with the exactly simulated QNN already using the fused dense-unitary
implementation (Section 5.2). A separate microbenchmark after fixing the Win32
memory-API signature (`memory_microbenchmark.json`) measured process RSS around one
representative 80-epoch digits run per model: both models' incremental memory is
small relative to the ~300 MB PyTorch runtime baseline (classical: +69 MB transient,
QNN: +5 MB on an already-warm process; both trivially fit in memory). The memory
columns inside `results.csv` for this suite recorded 0.0 due to that API bug and are
explicitly flagged as unusable in the artifact — they were *not* backfilled.
Simulation cost scales as O(L·4^n) per batch (dense layer unitaries), so this
approach is practical only for small n; hardware execution costs would be governed
by shot counts and state-preparation depth instead (Section 11).

---

## 9. Statistical Analysis

Full table: `statistical_analysis.csv`; conservative prose: `statistical_report.md`.
All differences are QNN − classical; the design is paired (Section 4.1); p-values
are Holm-corrected across the five fractions within each dataset; α = 0.05.

**Table 5: Paired comparison per condition (10 seeds).** CI = bootstrap 95% CI of
the mean difference (pp); d_z = Cohen's paired effect size; p values Holm-corrected
(t / Wilcoxon).

| Dataset | Fraction | Diff (pp) | 95% CI | d_z | p_t (Holm) | p_W (Holm) | Significant |
|---|---|---|---|---|---|---|---|
| breast_cancer | 100% | −20.9 | [−22.7, −19.3] | −7.30 | <0.0001 | 0.0098 | yes (both) |
| breast_cancer | 50% | −23.4 | [−25.0, −21.9] | −8.94 | <0.0001 | 0.0098 | yes (both) |
| breast_cancer | 25% | −26.4 | [−28.8, −23.8] | −6.13 | <0.0001 | 0.0098 | yes (both) |
| breast_cancer | 10% | −30.1 | [−33.0, −26.5] | −5.53 | <0.0001 | 0.0098 | yes (both) |
| breast_cancer | 5% | −39.0 | [−43.1, −35.2] | −5.68 | <0.0001 | 0.0098 | yes (both) |
| digits | 100% | +0.1 | [−0.9, +1.0] | +0.07 | 0.83 | 0.80 | no |
| digits | 50% | −0.6 | [−1.4, +0.3] | −0.37 | 0.59 | 0.70 | no |
| digits | 25% | −1.0 | [−2.2, +0.2] | −0.49 | 0.59 | 0.66 | no |
| digits | 10% | −0.8 | [−1.3, −0.2] | −0.85 | 0.12 | 0.35 | no |
| digits | 5% | −1.3 | [−2.9, +0.2] | −0.50 | 0.59 | 0.66 | no |
| fashion_mnist | 100% | −0.0 | [−0.9, +0.8] | −0.02 | 1.00 | 1.00 | no |
| fashion_mnist | 50% | −1.3 | [−2.2, −0.6] | −0.98 | 0.063 | 0.059 | no (borderline) |
| fashion_mnist | 25% | −0.0 | [−0.9, +0.7] | −0.04 | 1.00 | 1.00 | no |
| fashion_mnist | 10% | +0.8 | [−0.1, +2.0] | +0.45 | 0.77 | 1.00 | no |
| fashion_mnist | 5% | +0.3 | [−0.4, +1.1] | +0.24 | 1.00 | 1.00 | no |
| heart | 100% | −15.7 | [−17.6, −13.7] | −4.73 | <0.0001 | 0.0098 | yes (both) |
| heart | 50% | −22.6 | [−25.7, −19.4] | −4.08 | <0.0001 | 0.0098 | yes (both) |
| heart | 25% | −14.0 | [−19.7, −7.9] | −1.40 | 0.0017 | 0.0098 | yes (both) |
| heart | 10% | −13.5 | [−17.6, −9.4] | −1.93 | 0.0005 | 0.0098 | yes (both) |
| heart | 5% | −13.5 | [−18.1, −9.7] | −1.88 | 0.0005 | 0.0098 | yes (both) |
| ionosphere | 100% | −0.2 | [−1.4, +0.7] | −0.13 | 1.00 | 1.00 | no |
| ionosphere | 50% | −1.4 | [−3.5, +0.9] | −0.36 | 1.00 | 1.00 | no |
| ionosphere | 25% | −1.2 | [−4.3, +1.8] | −0.24 | 1.00 | 1.00 | no |
| ionosphere | 10% | −1.1 | [−4.3, +1.8] | −0.22 | 1.00 | 1.00 | no |
| ionosphere | 5% | −1.1 | [−5.3, +3.2] | −0.15 | 1.00 | 1.00 | no |

Reading of the table:

- **10 of 25 conditions are significant** after Holm correction, by *both* the
  paired t-test and the Wilcoxon signed-rank test — every one favours the
  **classical** model, with very large effect sizes (|d_z| 1.4-8.9). These are all
  breast-cancer and heart conditions. (Wilcoxon's corrected p floors at 0.0098
  with n = 10 pairs; the agreement of both tests plus the CIs excluding zero by
  wide margins makes these findings robust to the normality question — Shapiro-Wilk
  did not reject normality of the differences in any of these 10 conditions.)
- **Zero conditions favour the QNN significantly.** The QNN's best conditions
  (Fashion-MNIST 10%: +0.8 pp, CI [−0.1, +2.0], d_z = +0.45) do not approach
  corrected significance.
- **Fashion-MNIST 50%** is the only borderline condition (raw p ≈ 0.012 both
  tests; Holm-corrected ≈ 0.06, favouring classical); with 10 seeds it should be
  treated as inconclusive.
- Non-significant conditions (digits, Fashion-MNIST, ionosphere — 15 of 25) are
  reported as "no detectable difference at this sample size", **not** as
  equivalence: with 10 seeds and per-seed s.d. of 0.5-3 pp, differences smaller
  than roughly 1-2 pp are below reliable detection.

**AUC (secondary, threshold-free).** Mean ROC AUC over all fractions and seeds
(from `auc_per_seed.csv`): breast cancer 0.998 (classical) vs 0.734 (QNN); heart
0.807 vs 0.588; digits 0.996 vs 0.995; Fashion-MNIST 0.851 vs 0.856; ionosphere
0.886 vs **0.932 (QNN higher)**. The ionosphere inversion (equal accuracy, higher
QNN AUC) indicates the QNN produces a better *ranking* whose 0-logit threshold is
suboptimally placed — consistent with a well-shaped but miscalibrated score.

**Answer to RQ1/RQ2.** Under matched budgets and identical treatment, the QNN never
significantly outperformed the classical network at any training-set size on any of
the five tasks; it was significantly worse on both standardized tabular tasks at
every size, and statistically indistinguishable on the three remaining tasks. The
data-efficiency conjecture is **not supported** at this scale: where differences
exist, shrinking data *widens* the QNN's deficit (breast cancer: −20.9 → −39.0 pp).

---

## 10. Discussion

### 10.1 What the classical model learns

`ClassicalTinyNN` with h = 1 is a linear discriminant passed through tanh: it learns
one direction w in input space. Its near-ceiling results on breast cancer (99.3%)
and digits (98.9%) confirm that, after standardization/normalization, these tasks
are almost linearly separable in the encoded space — a well-known property of both
datasets. Its data-efficiency is high because estimating one good direction is a
low-variance problem: even 21 training samples (breast cancer at 5%) yield 96.9%.

### 10.2 What the QNN learns — and its structural handicap

The QNN's logit is

    f(x) = Σ_q w_q · (x/||x||)ᵀ A_q (x/||x||) + b,   A_q = Re[U(θ)† Z_q U(θ)],

a **quadratic form on the unit sphere**. Two consequences:

1. **Sign invariance: f(x) = f(−x) exactly** (a global phase of the encoded state
   cancels in all measurement probabilities). This was verified numerically in this
   codebase (max |f(x) − f(−x)| = 0.0; `mechanism_analysis.json`).
2. The reachable A_q are constrained to the manifold generated by the 5-layer
   ansatz, but even the *unconstrained* even-quadratic function class is
   informative as an upper envelope.

This predicts exactly the observed dataset split. Standardization centres each
feature, so the two classes of a mean-shift-separated tabular task sit roughly
antipodally in the encoded space — and an even function cannot separate antipodes.
Measured on the actual encoded training pools (`mechanism_analysis.json`):

| Dataset | cos(mean₀, mean₁) | Linear logreg CV | Even-quadratic logreg CV | QNN observed (100%) |
|---|---|---|---|---|
| breast_cancer | −0.959 | 0.967 | 0.760 | 0.784 |
| heart | −0.984 | 0.866 | 0.638 | 0.607 |
| ionosphere | −0.843 | 0.844 | **0.897** | 0.910 |
| digits | +0.899 | 0.978 | 0.978 | 0.990 |
| fashion_mnist | +0.982 | 0.785 | 0.789 | 0.800 |

The even-quadratic ceiling (fitted by classical logistic regression on x xᵀ
features, i.e., the QNN's function class without the ansatz constraint) tracks the
QNN's observed accuracy to within ~3 pp on every dataset. On breast cancer and
heart the class means are nearly antipodal (cos ≈ −0.96, −0.98) and the
even-quadratic ceiling collapses far below the linear one — the QNN hits a
**representational** wall, matching the underfitting seen in Section 8.2. On
ionosphere the even-quadratic class actually *exceeds* the linear one (0.897 vs
0.844), which is precisely where the QNN achieves its best relative result (higher
AUC than classical). On the nonnegative image data (class means nearly parallel,
cos ≈ +0.9), antipodal confusion cannot arise and both models perform equally.

This analysis reframes the headline result: the tabular losses are not evidence
that "quantum models are worse" — they are evidence that **amplitude encoding of
standardized data composed with Pauli-Z readouts is structurally mismatched to
mean-shift-separated tasks**. The mismatch is a property of the encoding/readout
choice, fixable in principle (Section 12), but it is the standard choice this
study set out to test.

### 10.3 Generalization and overfitting

Neither model shows classical overfitting dynamics at full data (test accuracy
curves are flat-to-rising late in training; Figure 2). At the smallest fractions the
QNN fits its subsets (train BCE < 0.17) while generalizing at 56-58% on the tabular
tasks — misgeneralization from a misaligned hypothesis class rather than classical
variance-driven overfitting. The classical model's tiny capacity (h = 1-2) acts as
a strong regularizer: its accuracy degrades gracefully (99.3 → 96.9 on breast
cancer) as data shrinks.

### 10.4 Training dynamics and optimization

Both models train stably with the shared configuration (Adam, lr 0.03, 80 epochs).
The gradient diagnostics (Section 8.3) rule out barren plateaus at this scale, as
theory predicts for shallow, near-identity-initialized circuits [McClean et al.,
2018; Grant et al., 2019]. The heart dataset's non-monotone fraction profile
(classical peaks at 50% rather than 100%) reflects the small test set (68 samples;
one sample = 1.5 pp) and genuine subset-to-subset variance at n ≈ 200 — visible in
the wide CIs of Table 5.

### 10.5 Computational complexity, memory, and scaling

Per training batch the simulator costs O(L·4^n) (building L dense 2^n × 2^n
unitaries) plus O(B·L·4^n) for the batched state evolution — trivially parallel on
CPU at n ≤ 6 but exponentially doomed beyond ~20 qubits, which is precisely the
regime where simulation would have to give way to hardware. On hardware, the
relevant costs invert: circuit *depth* (amplitude preparation is O(2^n) gates in
general [Möttönen et al., 2005]) and *shot count* for estimating <Z_q> to the
precision that exact simulation gets for free. The observed 4.7× wall-clock ratio
therefore understates the true near-term cost gap for this architecture on real
devices, while overstating what an asymptotically efficient encoding could achieve.
Memory is a non-issue for both models at this scale (Section 8.4).

### 10.6 Strengths, weaknesses, and failure cases

**QNN strengths observed:** parity with the classical baseline on all three
image-derived/positive-feature tasks at every data size; the best test-set
*ranking* on ionosphere (AUC 0.932); healthy gradients everywhere; graceful
degradation on image tasks.

**QNN weaknesses observed:** the sign-invariance handicap on centred data
(−13.5 to −39.0 pp, all 10 significant conditions); underfitting where its
function class is misaligned; ~4.7× training cost in exact simulation; threshold
calibration (ionosphere).

**Failure case, precisely characterized:** standardized inputs whose classes are
separated primarily by a mean shift (antipodal class means after normalization).
Both significant-loss datasets have cos(mean₀, mean₁) < −0.95.

---

## 11. Limitations and Threats to Validity

1. **Scale.** One ansatz family (RY/RZ + ring CNOT), one encoding (amplitude), 4-6
   qubits, 5 layers, ~50-70 parameters, binary tasks only. Conclusions must not be
   extrapolated to other encodings, deeper/wider circuits, or multiclass settings.
2. **Shared learning rate (internal validity).** One lr = 0.03 for both models; a
   per-model sweep might shift absolute numbers. It cannot plausibly reverse the
   tabular findings (d_z up to −8.9, and the QNN's ceiling is representational,
   Section 10.2), but the near-tie conditions are sensitive to tuning in both
   directions.
3. **Exact simulation (construct validity).** Noise-free statevectors with analytic
   gradients are the QNN's *best case*: no shot noise, no decoherence, no
   state-preparation cost. Real-hardware results would be no better.
4. **Scaler statistics** are fit on the full training pool even in reduced-data
   conditions (deliberate, documented; identical for both models). This makes the
   low-data simulation slightly optimistic for both models equally and does not
   affect the paired comparison (audit item 7).
5. **Parameter matching is approximate off the 64-dim tasks** (heart 37 vs 45 —
   the *classical* model has fewer parameters yet wins by 13-23 pp, which
   strengthens rather than weakens that finding; breast cancer 69 vs 56 — here the
   classical advantage includes a 23% parameter surplus, though the mechanism
   analysis shows the gap is representational, not budgetary).
6. **Statistical power.** 10 seeds detect |d_z| ≳ 1 reliably; effects below ~1-2 pp
   on these test sets are unresolvable. Non-significant ≠ equivalent.
7. **Test-set size.** Heart's 68-sample test set quantizes accuracy at 1.5 pp per
   sample; treat single-condition means there with the CIs, not alone.
8. **Sign-invariance confound is a choice, not a law.** Adding a bias qubit/offset
   to the encoding, or non-Z observables with phase sensitivity, breaks f(x)=f(−x).
   The study evaluates the *standard* pipeline; Section 12 lists the fix as the
   first follow-up.
9. **Fashion-MNIST pool cap** (1,600/class) aligns pool sizes across datasets but
   means "100%" there is not the full public dataset (documented in diagnostics).

---

## 12. Future Work

1. **Break the sign invariance and re-test.** Append a constant-bias feature before
   normalization (mapping data into a half-space) or measure phase-sensitive
   observables; re-run the identical protocol. The mechanism analysis predicts the
   tabular gap should shrink dramatically — a falsifiable prediction this pipeline
   can test with one flag.
2. **Encoding comparison at fixed budget:** angle encoding and data re-uploading
   [Pérez-Salinas et al., 2020] under the same paired protocol, isolating encoding
   choice as the experimental factor.
3. **Learning-rate sensitivity study:** per-model lr sweeps at 2-3 fractions to
   bound the shared-lr threat empirically.
4. **Scaling in qubits/layers:** repeat at n = 8-10 (still simulable) to observe
   whether the near-tie conditions separate and whether gradient magnitudes decay
   toward the barren-plateau regime.
5. **Kernel-view analysis:** compare the QNN against the induced quantum kernel
   [Schuld, 2021] and against a classical SVM on x xᵀ features, completing the
   function-class picture of Section 10.2.
6. **Hardware validation subset:** a small confirmatory grid (one dataset, two
   fractions, 3 seeds) on IBM Quantum hardware with error mitigation, comparing
   against the simulator baseline established here.
7. **Multiclass extension** via multiple readouts, preserving the paired design.
8. **More seeds (≥30) on the near-tie conditions** to resolve or bound the ≤1.3 pp
   differences that 10 seeds cannot.

---

## 13. Conclusion

This dissertation set out to answer a narrow question rigorously: at matched
parameter budgets (~50-70), identical amplitude-encoded inputs, and identical
training procedure, is a small variational QNN more data-efficient than a small
classical network? Across five public binary tasks, five training-set sizes, ten
seeds, and 500 fully paired training runs with exact simulation:

- **No.** The QNN never significantly outperformed the classical baseline at any
  data size (0 of 25 conditions). On the three image-derived tasks the models were
  statistically indistinguishable (differences ≤ 1.4 pp). On the two standardized
  tabular tasks the classical network was significantly better at every size
  (13.5-39.0 pp, Holm-corrected p ≤ 0.01, |d_z| ≥ 1.4), and the deficit *grew* as
  data shrank.
- The deficit was traced to a verifiable structural cause: the amplitude-encoded
  Pauli-Z QNN computes an even quadratic form (f(x) = f(−x) exactly), which cannot
  separate the near-antipodal class means that standardization produces
  (cos ≤ −0.96 on both failing datasets). A classical model restricted to the same
  even-quadratic function class reproduces the QNN's accuracy ceiling within ~3 pp
  on all five datasets.
- The QNN was demonstrably trainable throughout (no barren-plateau signatures), so
  the negative result reflects the model's inductive bias, not an optimization
  failure — and equally, the parity results on image tasks show a 67-parameter
  quantum circuit matching a 67-parameter classical network on real data.

The contribution is not merely the sign of the result but its reliability: a
fairness-audited, fully reproducible pipeline; a verified exact simulator;
conservative statistics; and a mechanism-level explanation with a falsifiable
prediction for the follow-up experiment. Within its stated scope, the evidence is
clear: at this scale and with this standard encoding/readout choice, variational
QNNs do not exhibit the conjectured data-efficiency advantage — and any future
claim to the contrary should be required to clear exactly this kind of controlled
bar.

---

## 14. References

- Abbas, A., Sutter, D., Zoufal, C., Lucchi, A., Figalli, A., & Woerner, S. (2021). The power of quantum neural networks. *Nature Computational Science*, 1(6), 403-409.
- Benedetti, M., Lloyd, E., Sack, S., & Fiorentini, M. (2019). Parameterized quantum circuits as machine learning models. *Quantum Science and Technology*, 4(4), 043001.
- Caro, M. C., Huang, H.-Y., Cerezo, M., Sharma, K., Sornborger, A., Cincio, L., & Coles, P. J. (2022). Generalization in quantum machine learning from few training data. *Nature Communications*, 13, 4919.
- Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021). Variational quantum algorithms. *Nature Reviews Physics*, 3(9), 625-644.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1-30.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics*, 7(1), 1-26.
- Farhi, E., & Neven, H. (2018). Classification with quantum neural networks on near term processors. *arXiv:1802.06002*.
- Grant, E., Wossnig, L., Ostaszewski, M., & Benedetti, M. (2019). An initialization strategy for addressing barren plateaus in parametrized quantum circuits. *Quantum*, 3, 214.
- Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M., & Gambetta, J. M. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567(7747), 209-212.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- Huang, H.-Y., Broughton, M., Mohseni, M., Babbush, R., Boixo, S., Neven, H., & McClean, J. R. (2021). Power of data in quantum machine learning. *Nature Communications*, 12, 2631.
- Kingma, D. P., & Ba, J. (2015). Adam: a method for stochastic optimization. *International Conference on Learning Representations (ICLR)*.
- LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, 521(7553), 436-444.
- McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812.
- Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. *Physical Review A*, 98(3), 032309.
- Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005). Transformation of quantum states using uniformly controlled rotations. *Quantum Information and Computation*, 5(6), 467-473.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Plesch, M., & Brukner, Č. (2011). Quantum-state preparation with universal gate decompositions. *Physical Review A*, 83(3), 032302.
- Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum*, 2, 79.
- Schuld, M. (2021). Supervised quantum machine learning models are kernel methods. *arXiv:2101.11020*.
- Schuld, M., Bocharov, A., Svore, K. M., & Wiebe, N. (2020). Circuit-centric quantum classifiers. *Physical Review A*, 101(3), 032308.
- Schuld, M., & Petruccione, F. (2018). *Supervised Learning with Quantum Computers*. Springer.
- Shende, V. V., Bullock, S. S., & Markov, I. L. (2006). Synthesis of quantum-logic circuits. *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, 25(6), 1000-1010.
- Sigillito, V. G., Wing, S. P., Hutton, L. V., & Baker, K. B. (1989). Classification of radar returns from the ionosphere using neural networks. *Johns Hopkins APL Technical Digest*, 10(3), 262-266.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80-83.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. *arXiv:1708.07747*.

---

## Appendix A: Per-run report artifacts

Each dataset directory under `outputs/final_suite/` contains the complete audit
trail: `config.json` (settings + environment), `data_diagnostics.json`,
`results.csv`, `histories.csv`, `predictions.csv`, `checkpoints/` (100 state
dicts), `summary.csv`, `statistical_analysis.csv`, `auc_per_seed.csv`,
`statistical_report.md`, `report.md`, `run.log`, and `figures/` (Figures 1-6).
Cross-dataset artifacts at the suite root: `combined_summary.csv`,
`statistical_analysis.csv`, `statistical_report.md`, `figures/` (Figures 7-8),
`memory_microbenchmark.json`, and `mechanism_analysis.json`.

## Appendix B: Recorded environment of the reported run

Python 3.13.7; PyTorch 2.12.1+cpu; NumPy 2.3.1; pandas/scikit-learn 1.9.0/SciPy
1.16.3 as pinned in each `config.json`; Windows 10 Pro 10.0.19045; CPU-only, 6
torch threads. Total suite wall-clock: ~33 minutes for all 500 runs (02:05:47-02:38:44 in the run logs).

## Appendix C: Verification summary of the simulator

| Check | Method | Result |
|---|---|---|
| Forward correctness | independent NumPy dense-unitary reference, 5 circuit sizes | max logit deviation ≤ 2e-7 |
| Unitarity | U†U = I per layer | ≤ 1e-5 (complex64) |
| Probability conservation | Σ\|ψ\|² after all layers | ≤ 1e-5 |
| Gradient correctness | central finite differences vs autograd | ≤ 6e-5 |
| Determinism | identical seeds → identical losses/logits | exact |
| Sign invariance (Section 10.2) | max \|f(x) − f(−x)\| | 0.0 |
