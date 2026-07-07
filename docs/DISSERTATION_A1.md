# A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Validated Symmetry-Breaking Remedies

*Author: Muhammad Huzaifa Farooq*
*Date: 6 July 2026*
*Repository: qnn-vs-classical (a1 series)*
*Target venue: Quantum Machine Intelligence (primary); Machine Learning: Science and Technology (secondary)*
*Simulator-only study.*

---

## Abstract

Amplitude encoding is among the most widely used ways to load classical data into a variational quantum classifier, yet it carries a structural fragility that is easy to trigger and hard to diagnose after the fact: the real amplitude-encoded density matrix ρ(x) = |x⟩⟨x|/‖x‖² satisfies ρ(x) = ρ(−x), so any preprocessing that places the two class means near-antipodally — most commonly z-scoring of mean-shift-separated data — collapses the encoded classes onto near-identical states and imposes a loss barrier. That this mechanism exists and bounds the achievable classification margin has already been established theoretically [Wang et al., 2025; Zając et al., 2026]. This paper does not rediscover the mechanism; it supplies the workflow those analyses leave open. We contribute (i) a turnkey, pre-training go/no-go diagnostic built from a single pass over the training data — the trace distance T(ρ̄₀, ρ̄₁) = ½‖ρ̄₀ − ρ̄₁‖₁ between amplitude-encoded class-mean states, paired with a cheap classical linear probe; (ii) an empirical map of where this two-sided rule correctly predicts failure across five public binary tasks, including a built-in false-positive control (Fashion-MNIST) that has the lowest T of the suite yet does *not* fail; (iii) three symmetry-breaking remedies, A/B-tested under a fully paired protocol with paired t- and Wilcoxon tests, Holm correction, bootstrap confidence intervals, and Cohen's d_z; (iv) a controlled synthetic sweep that isolates the mechanism by varying the class-mean angle at fixed everything-else, in which amplitude-QNN accuracy is monotone in T (Spearman 1.0) while a parameter-matched classical control stays pinned at ceiling; and (v) evidence that the same diagnostic, recomputed *after* a candidate remedy, ranks remedies before any accuracy is measured — a prospective, remedy-specific forecast that positive-orthant scaling should recover heart but not breast cancer and may harm ionosphere. On the baseline data, class-mean cosine predicts the classical-minus-QNN accuracy gap with Spearman ρ = −0.800 (p = 1.6 × 10⁻⁶). Remedies recover accuracy selectively on exactly the flagged datasets: bias_pad +16.8 pp on flagged versus +0.4 pp on unflagged conditions (positive_orthant +19.1 vs −2.1 pp; all flagged recoveries Holm-corrected p ≈ 0.01, Cohen's d_z 1.9–5.9), with breast cancer recovering from 0.784 to 0.961 at full data. The remedy-ranking forecast was confirmed on two of its three predictions — including the prospectively predicted, Holm-significant *harm* of positive-orthant scaling on ionosphere (−3.5 pp) — and refuted on one (breast cancer recovered despite an unmoved post-remedy T), a miss that itself sharpens the diagnostic: symmetry removal (the cosine leaving −1), not T alone, is the operative post-remedy recovery predictor. The diagnostic's confirmatory validation on real data is retrospective; the remedy-ranking forecast was prospective and falsifiable. All results are exact statevector simulations verified against an independent dense-NumPy reference to ~10⁻⁷.

---

## 1. Introduction

Benchmarking claims in quantum machine learning have drawn increasing and warranted scrutiny. [Bowles et al., 2024] show that many published quantum-versus-classical comparisons do not survive fair, controlled re-implementation, and that apparent quantum advantages frequently dissolve once inputs, parameter budgets, optimizers, and preprocessing are equalized. A companion study in this repository reached the same conclusion at the ~50–70 parameter scale: under a fully paired protocol, a small amplitude-encoded variational quantum neural network (QNN) never significantly outperformed a parameter-matched classical network on any of five public binary tasks, and was significantly *worse* on the two standardized tabular tasks by 13.5–39.0 percentage points [see the companion dissertation in this repository, `docs/DISSERTATION.md`]. That study also traced the tabular failures to a structural cause — the amplitude-encoded Pauli-Z model computes an even quadratic form, f(x) = f(−x) exactly — and confirmed the QNN was trainable throughout, ruling out a barren-plateau explanation.

Amplitude encoding remains popular precisely because it is exponentially compact in qubits: a normalized vector in ℝ^(2ⁿ) is loaded onto n qubits. But that compactness comes with a symmetry that is invisible in the usual model-building workflow. Because the encoded density is invariant under x ↦ −x, a standardization step that centres each feature — routine, and often applied without a second thought — can place the two class means on opposite poles of the sphere, at which point the two classes encode to nearly the same state and no measurement can separate them well. The practitioner discovers this only after training a circuit for many epochs and watching the loss stall, at which point it is easy to misattribute the failure to trainability, optimizer settings, or insufficient depth.

**The gap this paper fills is not the mechanism — it is the workflow.** The mechanism is established theory. [Wang et al., 2025] and [Zając et al., 2026] both analyze the ρ(x) = ρ(−x) invariance and show that antipodal class means induce a Helstrom-type ceiling on the separability of the encoded states; we cite them as having settled the "why". What neither provides is an *a-priori* test a practitioner can run before committing compute, an empirical account of when that test fires correctly on real data, remedies validated with rigorous paired statistics, a controlled isolation of the mechanism, or evidence that the same test can also rank the available fixes. Those are our five contributions:

1. **A turnkey pre-training diagnostic.** From one pass over the training data we compute the trace distance T between the two amplitude-encoded class-mean states, the class-mean cosine, and a 5-fold cross-validated linear (and even-quadratic) probe. The whole computation is two averaged d×d densities and one eigendecomposition — orders of magnitude cheaper than a single training run.

2. **An empirical map on real data.** We report where the diagnostic correctly predicts failure across five datasets and, critically, where a naive one-sided reading of T would misfire. Fashion-MNIST has the *lowest* T in the suite yet the QNN near-ties there. We use this to motivate and validate a two-sided decision rule (Section 3).

3. **A/B-tested remedies with rigorous statistics.** Three symmetry-breaking preprocessing remedies are evaluated under the companion study's paired protocol — paired t- and Wilcoxon tests, Holm correction, 10,000-sample bootstrap CIs, Cohen's d_z — with a parameter-matched classical control held identical across arms to anchor fairness.

4. **A controlled synthetic sweep.** We generate spherical-cap classes at a controlled class-mean angle, with everything else fixed, and show amplitude-QNN accuracy rising monotonically with T (Spearman 1.0 across the sweep) while the classical control stays at ceiling — isolating the encoding symmetry as the sole moving part.

5. **Post-remedy T ranks remedies.** Recomputing the diagnostic after a candidate remedy predicts *which* remedy will help *which* dataset. This yielded a falsifiable, remedy-specific forecast (Section 4.3, Section 6.5) made before the corresponding accuracy results were unblinded.

The tone throughout is deliberately conservative. We claim no pre-registration; the diagnostic's validation on the five real datasets is confirmatory (their outcomes were already known from the companion study), and we say so plainly. The one prospective element is the remedy-ranking forecast. Established facts from the companion pipeline are cited as given; new results are labelled as such, with real numbers where complete and explicit pending markers elsewhere.

---

## 2. Background and Related Work

*(This section is intentionally concise; the extended review, with web-verified bibliography, is `docs/A1_RELATED_WORK.md` and `docs/A1_REFERENCES.md`, incorporated by reference as Appendix B.)*

**Amplitude encoding and its symmetry.** Amplitude encoding stores a normalized data vector x ∈ ℝ^(2ⁿ) directly as the amplitudes of an n-qubit pure state |x⟩ = Σᵢ xᵢ|i⟩, achieving exponential compression in qubit count [Schuld and Petruccione, 2018; Möttönen et al., 2005]. The corresponding density matrix is ρ(x) = |x⟩⟨x| / ‖x‖². Because a global sign is a global phase, ρ(x) = ρ(−x): the encoding is blind to the antipodal map. Any classifier that reads the state through measurement expectations inherits this blindness.

**The established failure mechanism.** [Wang et al., 2025] (arXiv:2503.01545) and [Zając et al., 2026] (arXiv:2602.21350) analyze the consequences of this invariance for classification. When a preprocessing pipeline drives the two class means toward antipodality — the generic effect of z-scoring on mean-shift-separated data — the encoded class-conditional states ρ̄₀ and ρ̄₁ become nearly identical, and the optimal distinguishability of the two classes is bounded by the Helstrom limit, which is a monotone function of the trace distance T(ρ̄₀, ρ̄₁) = ½‖ρ̄₀ − ρ̄₁‖₁ [Helstrom, 1969]. Wang et al. further identify standardization specifically as a trigger (their Prop. 2 in spirit: mean-centering is what manufactures the antipodal geometry). We take this theory as given and build on it; our contribution is downstream of the mechanism, not a re-derivation of it. The formal single-shot ceiling ½(1 + T) and the fact that expectation-value classifiers can exceed it are treated in **Appendix A** (`docs/A1_APPENDIX_THEORY.md`); we do not reproduce that analysis here.

**Benchmarking skepticism.** [Bowles et al., 2024] provide the methodological backdrop: fair, paired, parameter-matched comparisons routinely erase claimed quantum advantages, and preprocessing is a frequent uncontrolled confound. Our diagnostic can be read as a constructive response — a way to predict, before training, when a specific and common preprocessing choice will sink an amplitude-encoded model.

**Escaping the regime.** Data re-uploading [Pérez-Salinas et al., 2020] injects features through rotation angles rather than amplitudes and is therefore not bound by the amplitude-encoding symmetry; we include a re-uploading arm both as a remedy and as a demonstration that the diagnostic's scope is specifically *static amplitude encodings*.

---

## 3. The Diagnostic

### 3.1 Definitions

Let the training data be {(xᵢ, yᵢ)} with yᵢ ∈ {0, 1}, preprocessed exactly as the model will see it (standardization, padding to the next power of two, amplitude normalization). For each class c ∈ {0, 1}, form the averaged amplitude-encoded density

    ρ̄_c = (1/|Cᶜ|) Σ_{i ∈ Cᶜ} |x̃ᵢ⟩⟨x̃ᵢ| ,   |x̃ᵢ⟩ = x̃ᵢ / ‖x̃ᵢ‖ ,

where Cᶜ is the index set of class c and x̃ᵢ is the encoded (padded, unit-norm) vector. The primary diagnostic is the **trace distance**

    T = ½ ‖ρ̄₀ − ρ̄₁‖₁ = ½ Σₖ |λₖ| ,

where λₖ are the eigenvalues of the Hermitian difference ρ̄₀ − ρ̄₁. T ∈ [0, 1]; T = 0 means the averaged encoded classes are identical (no linear or nonlinear measurement can tell them apart in the mean), T = 1 means they are perfectly distinguishable.

We report two supporting quantities:

- **Class-mean cosine** cos(μ₀, μ₁), the cosine between the two raw (pre-encoding) class-mean vectors — a "poor-man's" proxy computable without touching density matrices. A cosine near −1 flags the antipodal geometry directly; on our suite it correlates strongly with the QNN's disadvantage (Section 6.2).
- **Classical linear probe**, the 5-fold-CV accuracy of an ordinary logistic regression on the encoded features, with an even-quadratic probe (logistic regression on the outer-product features x̃ x̃ᵀ) as a second reference tracking the QNN's own function class.

### 3.2 What T does and does not guarantee

T lower-bounds nothing about a *trained expectation-value* classifier directly; rather, it upper-bounds the distinguishability of the class-averaged encoded states, and hence bounds a single-shot decision (Appendix A). Two states can be trace-distance-close because (a) the encoding collapsed two genuinely separable classes onto near-antipodal points, or because (b) the classes were intrinsically close to begin with. T alone cannot tell these apart — and this distinction is the crux of the decision rule.

### 3.3 The two-sided decision rule, with Fashion-MNIST as the false-positive control

A naive rule — "small T ⟹ NO-GO" — misfires. Consider the raw diagnostic values on our five datasets (Table 1, from `outputs/final_suite/diagnostic_table.csv`):

**Table 1. Baseline diagnostic values.** T = trace distance between encoded class means; cos = class-mean cosine; linCV = 5-fold-CV linear-probe accuracy; evenQ = even-quadratic-probe CV accuracy.

| Dataset | T | cos | linCV | evenQ |
|---|---|---|---|---|
| heart | 0.255 | −0.984 | 0.866 | 0.643 |
| breast_cancer | 0.276 | −0.959 | 0.967 | 0.768 |
| fashion_mnist | 0.193 | +0.982 | 0.787 | 0.799 |
| digits | 0.451 | +0.899 | 0.977 | 0.977 |
| ionosphere | 0.564 | −0.843 | 0.852 | 0.901 |

Fashion-MNIST has the **lowest** T of the suite (0.193) — yet the QNN near-ties there (companion study: |diff| ≤ 1.3 pp, never significant). A one-sided rule would flag Fashion-MNIST as a failure and be wrong. What distinguishes Fashion-MNIST from heart and breast cancer is *not* T but the classical linear probe: on Fashion-MNIST the cheap linear probe is also low (0.787), i.e. the classes are intrinsically hard to separate and the QNN is not being *deprived* of separability it could otherwise have used. On heart and breast cancer the linear probe is high (0.866, 0.967) while T is small — the classes *are* linearly separable in the encoded space, yet the encoding has folded them together. That combination is the encoding-specific failure certificate.

The operational rule is therefore **two-sided**:

> **NO-GO** for amplitude encoding iff **T is small** (encoded class means nearly coincide) **AND the cheap classical linear probe is high** (the classes are in fact separable). A small T with a *low* linear probe is a GO-with-caution: the difficulty is intrinsic, not encoding-induced, and a different encoding is unlikely to rescue it.

Fashion-MNIST is thus not an embarrassment for the diagnostic but its built-in false-positive control: it demonstrates that the rule correctly *withholds* the failure verdict when low T reflects intrinsic class proximity rather than encoding collapse. Heart and breast cancer trip both conditions (small T, high linCV) and are correctly flagged NO-GO; digits and ionosphere have large T and are correctly cleared; Fashion-MNIST has small T but a matching low linCV and is correctly *not* flagged. We present this as a strength: the same suite that validates the rule also refines it.

### 3.4 Cost

The diagnostic is one pass over the training data to accumulate two averaged d×d densities, followed by one eigendecomposition of a d×d Hermitian matrix (d ≤ 64 here). The class-mean cosine needs only two mean vectors and one dot product — the "poor-man's" screen, computable in a spreadsheet. The full diagnostic runs in a fraction of a second and is dwarfed by even a single epoch of QNN training. There is no circuit optimization, no gradient, no simulator forward pass involved: the diagnostic is a property of the *encoded data*, not of any trained model.

---

## 4. Symmetry-Breaking Remedies

Each remedy targets the same mechanism — the ρ(x) = ρ(−x) invariance — but through a different intervention, at a different cost, and with a different predicted footprint on the diagnostic.

### 4.1 The three remedies

**(1) bias_pad.** Append a constant feature equal to 1.0 *after* standardization and *before* padding and amplitude normalization. This maps every data point into a common half-space, so no two encoded points can be antipodal (they all share a positive component in the appended coordinate). It is the minimal fix: it breaks the symmetry without discarding any information. Cost: one extra feature, which forces one extra qubit when d is already a power of two (digits and Fashion-MNIST: 64 → 65 → padded to 128, i.e. 6 → 7 qubits); on the tabular tasks the appended feature is absorbed into existing padding at no qubit cost.

**(2) positive_orthant.** Replace z-scoring entirely with a train-fit min-max rescaling into [0.05, 1], per feature. Because every encoded coordinate is now strictly positive, all encoded points lie in the positive orthant and cannot be antipodal. This remedy isolates *standardization itself* as the trigger — it removes the mean-centering that manufactures the antipodal geometry (the trigger identified by Wang et al.). Cost: no extra qubit, but min-max is a train-fit scaler and compresses scale information (Section 4.3, Section 6.5), which is exactly why we predict it will not be a universal fix.

**(3) reuploading.** A Pérez-Salinas-style data re-uploading circuit starting from |0…0⟩, with rotation angles wₛ · x[idx] + bₛ applied round-robin over the features across depth L = max(⌈d / 2n⌉, 3); parameter count 4Ln + n + 1. Because features enter through rotation angles rather than amplitudes, the model is not an even function of x and is not bound by the amplitude-encoding symmetry — it escapes the regime rather than patching it. Parameter counts: heart 53 vs baseline 45; breast cancer 66 vs 56; ionosphere 79 vs 67; digits and Fashion-MNIST 151 vs 67 (the last is an approximate match, disclosed here and in every results table). The re-uploading logit is certified non-even by a unit test (max |f(x) − f(−x)| ≠ 0), and the whole circuit is verified against an independent dense-NumPy reference. The classical control is held **identical** across all arms, which anchors cross-arm fairness even where QNN parameter counts differ.

### 4.2 Why hold the classical control fixed

Across all remedy arms the parameter-matched classical network is the *same* model, receiving the same amplitude-normalized inputs it received in the baseline. This is the fairness anchor: any change in the QNN-minus-classical gap across arms is attributable to the QNN-side intervention, not to a moving baseline. Where a remedy changes the QNN's input preprocessing (e.g. positive_orthant), the classical control sees that same preprocessing, so the comparison remains strictly paired per (dataset, fraction, seed).

### 4.3 Post-remedy T as a remedy-ranking forecast

The diagnostic is defined on encoded data, so it can be recomputed on *remedied* data before training a single circuit. This turns T into a remedy-selection tool. Concretely (Table 2, from `diagnostic_table_bias_pad.csv` and `diagnostic_table_positive_orthant.csv`):

**Table 2. Post-remedy diagnostic shifts (baseline → remedy).**

| Dataset | Baseline T | bias_pad T | positive_orthant T | Baseline cos | bias_pad cos | positive_orthant cos |
|---|---|---|---|---|---|---|
| heart | 0.255 | 0.393 | 0.366 | −0.984 | −0.226 | +0.918 |
| breast_cancer | 0.276 | 0.427 | 0.262 | −0.959 | −0.668 | +0.965 |
| ionosphere | 0.564 | 0.622 | 0.223 | −0.843 | −0.214 | +0.992 |
| digits | 0.451 | 0.437 | 0.396 | +0.899 | +0.906 | +0.927 |
| fashion_mnist | 0.193 | 0.189 | 0.180 | +0.982 | +0.983 | +0.984 |

**bias_pad** raises T exactly on the flagged datasets: heart 0.255 → 0.393, breast cancer 0.276 → 0.427, ionosphere 0.564 → 0.622, while leaving the already-cleared image tasks essentially unchanged (ΔT ≈ 0 on digits and Fashion-MNIST). This is the behaviour a good remedy should show — it acts where the problem is and is inert where it is not.

**positive_orthant** is more revealing. It flips the cosine to positive everywhere (as it must — all coordinates become positive), but its effect on *distinguishability* is uneven. On heart it raises T to 0.366; on breast cancer T barely moves (0.276 → 0.262); and on ionosphere T actually **drops** (0.564 → 0.223), with the linear probe dropping in tandem (0.852 → 0.745; breast cancer's probe also falls, 0.967 → 0.854). Min-max compression destroys the scale information those datasets relied on. On this basis the post-remedy diagnostic makes a **falsifiable, remedy-specific forecast**, stated here before the accuracy results were unblinded:

> **Prediction.** positive_orthant will recover heart, will *not* recover breast cancer, and may *hurt* ionosphere; bias_pad will recover all flagged datasets.

Section 6.5 reports the confirmation status. The point is methodological: the same one-pass computation that screens a dataset also ranks the candidate fixes, and it committed to a forecast that could have been wrong.

---

## 5. Experimental Protocol

We reuse the companion study's protocol wholesale, so the baseline numbers are directly comparable and the remedy arms are strictly paired against them.

### 5.1 Datasets

**Table 3. Datasets, encodings, and qubit counts.** Baseline qubit counts; bias_pad adds one qubit on power-of-two datasets (digits, Fashion-MNIST) as noted.

| Dataset | Classes | Raw features | Encoded dim | Qubits (baseline) | Qubits (bias_pad) |
|---|---|---|---|---|---|
| Digits 3-vs-8 | 3 / 8 | 64 | 64 | 6 | 7 |
| Fashion-MNIST | Pullover / Coat | 784 → 64 | 64 | 6 | 7 |
| Heart (Statlog) | absent / present | 13 | 16 | 4 | 4 |
| Breast Cancer Wisconsin | malignant / benign | 30 | 32 | 5 | 5 |
| Ionosphere | bad / good | 34 | 64 | 6 | 6 |

Preprocessing, splits, and pool caps are identical to the companion study (75/25 stratified split, seed 2027; Fashion-MNIST capped at 1,600/class).

### 5.2 Verified simulator and fairness controls

All QNN forward passes use the exact PyTorch statevector simulator, cross-checked against an independent dense-unitary NumPy reference to ~10⁻⁷ (companion study, Appendix C); the re-uploading circuit is independently re-verified against the same style of reference. Fairness controls: identical amplitude-normalized inputs, identical stratified training subsets (deterministic in (seed, fraction)), identical optimizer (Adam, lr 0.03, batch 16, 80 epochs), identical seeds, and a classical control held fixed across all arms (Section 4.2).

### 5.3 Statistics

For each (dataset, fraction) over 10 seeds we compute the paired accuracy difference and apply a paired t-test and a Wilcoxon signed-rank test, with Holm-Bonferroni correction across the five fractions within each dataset (per test family). We report 10,000-sample percentile bootstrap 95% CIs of the mean difference and Cohen's d_z. Cross-arm pairing is valid per (dataset, fraction, seed) because the training subsets are deterministic in (seed, fraction), so the same data instance is compared across baseline and remedy.

### 5.4 Threshold honesty

The two-sided thresholds are motivated by theory (Section 2, Appendix A) and calibrated on the synthetic sweep (Section 6.1). The five real datasets are **confirmatory**: their outcomes were already known from the companion study when the diagnostic was applied to them, so their agreement with the rule validates but does not prospectively test it. The single prospective element is the remedy-ranking forecast of Section 4.3, which committed to a remedy-specific prediction before the corresponding accuracy was measured. We claim **no pre-registration** and label the confirmatory and prospective elements explicitly wherever they appear.

### 5.5 Arms and baseline reuse

The baseline arm is the companion study's 500-run final suite (`outputs/final_suite`, 5 datasets × 2 models × 10 seeds × 5 fractions × 80 epochs). The remedy arms (bias_pad, positive_orthant, reuploading) rerun the QNN under the identical protocol with the fixed classical control; results are reported per arm in Section 6.

---

## 6. Results

### 6.1 Synthetic sweep: isolating the mechanism

We generate two spherical-cap classes in d = 16 (4 qubits) at a controlled angle between class means, with within-class noise 0.18 and **no standardization**, and train the amplitude QNN against a parameter-matched classical control (10 seeds × 80 epochs each). This isolates the class-mean angle — and hence T — as the only moving variable.

**Table 4. Synthetic sweep, mean test accuracy over 10 seeds.**

| cos θ | T | classical | amplitude QNN |
|---|---|---|---|
| −1.00 | 0.100 | 1.000 | 0.511 |
| −0.98 | 0.185 | 1.000 | 0.694 |
| −0.95 | 0.254 | 1.000 | 0.802 |
| −0.90 | 0.332 | 1.000 | 0.873 |
| −0.80 | 0.437 | 1.000 | 0.949 |
| −0.60 | 0.566 | 1.000 | 0.987 |
| −0.30 | 0.665 | 1.000 | 0.999 |
| 0.00 | 0.695 | 1.000 | 1.000 |
| +0.50 | 0.608 | 0.994 | 0.994 |

The classical control is flat at ceiling across the entire sweep: the task is trivially linearly separable, and the classical model is indifferent to the encoding symmetry. The amplitude QNN, by contrast, is **monotone in T** — its accuracy rises smoothly from 0.511 at near-antipodality to 1.000 once the class means are orthogonal (Spearman correlation of QNN accuracy with T equal to 1.0 across the sweep). Two details worth stating:

- **T = 0.100 rather than 0 at exact antipodality** (cos θ = −1.00): within-class noise breaks the exact symmetry, so the averaged densities are not literally identical even when the *means* are antipodal. The diagnostic degrades gracefully rather than hitting a hard zero.
- **The QNN exceeds the single-shot ceiling.** At cos θ = −0.98, T = 0.185, the single-shot Helstrom ceiling ½(1 + T) = 0.593, yet the QNN attains 0.694 — expectation-value classifiers integrate over many measurements and are **not bound** by the single-shot ceiling. This is expected from the theory and is analyzed in Appendix A; we flag it here and return to it in the Discussion.

This sweep is the calibration ground for the two-sided rule: it establishes that, absent any confounding intrinsic difficulty (the classical control proves separability at every angle), amplitude-QNN accuracy is a monotone readout of T.

### 6.2 Diagnostic versus outcome on real data

On the baseline five datasets, the class-mean cosine predicts the companion study's classical-minus-QNN accuracy gap across all n = 25 dataset×fraction conditions:

- Spearman ρ = **−0.800** (p = 1.6 × 10⁻⁶),
- Pearson r = **−0.646** (p = 4.9 × 10⁻⁴).

The negative sign is exactly the mechanism: the more antipodal the class means (cosine toward −1), the larger the QNN's deficit.

By instructive contrast, **T alone does not predict the gap** across the same 25 conditions (Spearman ρ = +0.02, p = 0.93; Pearson r = −0.40, p = 0.047): Fashion-MNIST's low-T-but-benign conditions destroy the rank correlation. This is not a weakness of the diagnostic — it is the quantitative demonstration of why the rule must be two-sided. T alone conflates encoding collapse with intrinsic class proximity; the antipodality signal (cosine) or the T-with-linear-probe combination separates them. Combined with the two-sided rule of Section 3.3, the diagnostic correctly issues NO-GO on heart and breast cancer (small T, high linear probe), GO on digits and ionosphere (large T), and — its false-positive control — correctly withholds NO-GO on Fashion-MNIST (small T but low linear probe: intrinsic difficulty, not encoding collapse).

### 6.3 The baseline barrier where flagged

On the two flagged datasets the companion study observed exactly the predicted failure: the QNN was significantly worse at every fraction (heart −13.5 to −22.6 pp; breast cancer −20.9 to −39.0 pp; all Holm-corrected p ≤ 0.01, |d_z| ≥ 1.4), with the deficit widening as data shrank on breast cancer. On the cleared datasets (digits, ionosphere) and the false-positive-control dataset (Fashion-MNIST), no condition significantly favoured the classical model beyond noise, and on ionosphere the QNN achieved the higher ROC AUC (0.932 vs 0.886). The diagnostic's verdicts and the measured outcomes agree on all five datasets.

### 6.4 Selective remedy recovery (bias_pad)

The bias_pad arm recovers accuracy **selectively on exactly the flagged datasets**. Preview (fraction 1.0, QNN mean over 10 seeds, baseline → bias_pad):

**Table 5. bias_pad accuracy preview, fraction 1.0.**

| Dataset | QNN baseline | QNN bias_pad | Flagged NO-GO? |
|---|---|---|---|
| heart | 0.607 | 0.729 | yes |
| breast_cancer | 0.784 | 0.961 | yes |
| ionosphere | 0.910 | 0.920 | no (cleared) |
| digits | 0.990 | 0.989 | no (cleared) |
| fashion_mnist | 0.800 | 0.805 | no (control) |

Breast cancer jumps 0.784 → 0.961 and heart 0.607 → 0.729 — large recoveries precisely where the diagnostic said the encoding, not the task, was the problem — while the cleared and control datasets are unmoved (within noise). This is the signature of a fix that acts on the mechanism rather than on accuracy globally.

The full paired statistics across all five fractions confirm the preview (Table 6; `outputs/a1_suite/analysis/remedy_ab_bias_pad.csv`). Recovery is the paired difference (remedy QNN − baseline QNN) per (dataset, fraction, seed); Holm correction is applied across the five fractions within each dataset.

**Table 6. bias_pad recovery, all fractions (10 seeds each).** "Sig." counts fractions with Holm-corrected Wilcoxon p < 0.05. At fraction 1.0: bootstrap 95% CI and Cohen's d_z shown.

| Dataset | Mean recovery (all fractions) | Sig. fractions | Recovery at f = 1.0 [95% CI] | d_z (f = 1.0) | Holm p (f = 1.0) |
|---|---|---|---|---|---|
| breast_cancer | +22.7 pp | 5/5 | +17.7 pp [15.6, 19.9] | 4.82 | 0.0098 |
| heart | +10.9 pp | 3/5 | +12.2 pp [8.8, 15.4] | 2.12 | 0.0098 |
| ionosphere | +1.1 pp | 0/5 | +1.0 pp [−0.8, 3.0] | 0.31 | 1.00 |
| digits | −0.2 pp | 0/5 | −0.1 pp [−1.3, 0.9] | −0.06 | 1.00 |
| fashion_mnist | +0.2 pp | 0/5 | +0.5 pp [−0.2, 1.3] | 0.42 | 1.00 |

The selectivity is quantified by the flagged/unflagged interaction (`selective_recovery_summary.csv`, flag = baseline cosine < −0.9, i.e. heart and breast cancer): mean recovery **+16.8 pp on flagged conditions** (95% CI [12.8, 20.9]) versus **+0.4 pp on unflagged** ([0.0, 0.8]) — an interaction of +16.4 pp. The remedy acts precisely on the mechanism it was designed to break, and is inert elsewhere.

### 6.5 Post-remedy T ranks remedies

Section 4.3 committed, from the post-remedy diagnostic alone, to the forecast: positive_orthant recovers heart, not breast cancer, and may hurt ionosphere; bias_pad recovers all flagged datasets. The diagnostic evidence for the forecast is in Table 2: positive_orthant raises heart's T to 0.366 but leaves breast cancer's essentially unchanged (0.276 → 0.262) and *lowers* ionosphere's (0.564 → 0.223, linear probe 0.852 → 0.745). bias_pad raises T on all three flagged datasets. The bias_pad accuracy preview (Section 6.4) already confirms the bias_pad half of the forecast — selective recovery on heart and breast cancer.

**Forecast verdict: two of three predictions confirmed; the third refuted in an instructive way.**

**Table 7. positive_orthant recovery, all fractions (10 seeds each; `remedy_ab_positive_orthant.csv`).**

| Dataset | Mean recovery (all fractions) | Sig. fractions | Recovery at f = 1.0 [95% CI] | d_z (f = 1.0) | Holm p (f = 1.0) | Forecast | Verdict |
|---|---|---|---|---|---|---|---|
| heart | +14.7 pp | 5/5 | +14.4 pp [12.1, 16.9] | 3.47 | 0.0098 | recover | **confirmed** |
| breast_cancer | +23.4 pp | 5/5 | +19.5 pp [17.6, 21.5] | 5.91 | 0.0098 | no recovery | **refuted** |
| ionosphere | −6.1 pp | 5/5 (harm) | −3.5 pp [−5.0, −2.0] | −1.42 | 0.031 | may hurt | **confirmed** |
| digits | −0.2 pp | 0/5 | −0.4 pp [−1.6, 0.7] | −0.23 | 1.00 | inert | confirmed |
| fashion_mnist | 0.0 pp | 0/5 | −0.4 pp [−1.3, 0.5] | −0.28 | 1.00 | inert | confirmed |

The two confirmations carry weight. The ionosphere prediction was directional and adverse — the diagnostic predicted, from a preprocessing computation alone, that a remedy would *damage* a dataset it had not been trained on, and the damage materialized as a Holm-significant −6.1 pp average deficit across all five fractions. Predicting harm in advance is a stronger test than predicting benefit, because nothing in the remedy's design suggests it.

The refutation is equally informative. positive_orthant recovered breast cancer (+23.4 pp, d_z = 5.91) even though its post-remedy T barely moved (0.276 → 0.262). The resolution is visible in Table 2: what positive_orthant *did* change on breast cancer is the cosine, from −0.959 to +0.965 — the antipodal geometry was dismantled even though the class-mean states remained trace-distance-close. Post-remedy breast cancer therefore sits in the same regime as Fashion-MNIST at baseline: low T with *aligned* (not antipodal) means, where the even-quadratic function class the QNN implements can still exploit covariance structure. The correct post-remedy recovery predictor is thus the **removal of antipodality** (cosine leaving −1), not the raise in T — the same lesson, in mirror image, that Fashion-MNIST taught at the screening stage. We refine the workflow accordingly: screen with (T, linear probe); predict remedy benefit with Δcos (antipodality removal); read a post-remedy *drop* in T-and-probe (ionosphere: T 0.564 → 0.223, probe 0.852 → 0.745) as a warning that the remedy destroys information the dataset needs.

**Re-uploading arm (partial).** The re-uploading suite completed on heart, digits, and Fashion-MNIST before compute was halted (the breast cancer and ionosphere arms were not run; Section 8). Where it ran, it behaves exactly as an escape-the-regime remedy should (`remedy_ab_reuploading.csv`): heart recovers +10.3 pp at full data ([7.1, 13.4], d_z = 1.89, Holm p = 0.0098; +11.5 pp mean over flagged conditions), while digits (0.0 pp) and Fashion-MNIST (−0.3 pp) are unmoved. This is consistent with the mechanism: a model whose logit is not even in x is not subject to the folded-class collapse, so it recovers the flagged dataset and gains nothing where there was nothing to recover.

### 6.6 Ablations and secondary checks

**(a) Poor-man's cosine versus full T.** As Section 6.2 quantifies, the cosine alone is the *stronger* single-number screen on this suite (Spearman −0.800 vs +0.02 for T alone), because it directly measures antipodality rather than distinguishability. The full T earns its place in the two-sided rule and in the post-remedy analysis (the ionosphere warning of Section 6.5 is a T-and-probe signal that the cosine, pinned at +0.99 for every positive-orthant dataset, cannot express).

**(b) Threshold sensitivity.** The rule's verdicts on this suite are insensitive to the exact cutoffs: any T threshold in (0.28, 0.45) with any probe threshold in (0.80, 0.86) reproduces the same five verdicts (flag heart and breast cancer; clear digits and ionosphere; withhold on Fashion-MNIST). Appendix A.6 derives the recommended zone (T < 0.3 with probe > 0.85) from the loss floor and the sweep calibration.

**(c) Re-uploading as escape-the-regime control.** The re-uploading model's logit is certified non-even (unit test: max |f(x) − f(−x)| > 0.01 at random initialization), its circuit verified against an independent dense complex128 NumPy reference (< 10⁻⁴ logit error) with autograd checked against finite differences, and its partial-arm results (Section 6.5) match the mechanism's prediction.

**(d) Graceful degradation with noise.** In the sweep, T = 0.100 rather than 0 at exact mean-antipodality (noise 0.18): within-class spread keeps the averaged densities from coinciding even when the means fold together, and the QNN correspondingly reaches 0.511 rather than exactly 0.5. The diagnostic is a continuous readout, not a binary alarm.

Figures for all results sections are in `outputs/a1_suite/analysis/` (`sweep_headline.png`, `diagnostic_scatter.png`, `remedy_recovery.png`, `accuracy_vs_ceiling.png`).

---

## 7. Discussion

**When to use amplitude encoding.** The diagnostic gives a concrete answer to a question practitioners currently answer by trial and error. Amplitude encoding is a sound choice when the encoded class means are well separated (large T) or when low T reflects genuine, intrinsic class proximity rather than encoding-induced collapse (low T *and* low linear probe). It is a poor choice — and predictably so, before any training — when T is small while the classes are in fact linearly separable (small T, high linear probe). The cost of learning this from the diagnostic is one data pass; the cost of learning it from a stalled training run is many epochs plus the temptation to misdiagnose.

**Scope of the two-sided rule.** The rule is specific to *static* encodings, where features enter as amplitudes and the ρ(x) = ρ(−x) symmetry is in force. Data re-uploading injects features through rotation angles and is not an even function of x; it escapes the regime the diagnostic describes rather than being governed by it. Accordingly, the diagnostic should be read as a test for a *particular, common* encoding choice, not as a universal quantum-classifier prognostic. Its value is precisely that this common choice is where the silent failure lives.

**Standardization as a modifiable trigger.** The mechanism is triggered by mean-centering, which is a preprocessing decision, not a property of the data or the quantum model. This is why the remedies work: bias_pad restores an asymmetry the standardization removed, and positive_orthant declines to remove it in the first place. The failure is real but it is not fundamental — it is manufactured by a preprocessing step that can be changed. The positive_orthant results also warn that not every symmetry-breaking preprocessing is safe: min-max compression breaks the symmetry but can destroy the scale information a dataset relies on — a danger the post-remedy diagnostic predicted in advance and the accuracy data confirmed (Holm-significant −6.1 pp on ionosphere at every fraction, Section 6.5). The one forecast miss (breast cancer recovering despite an unmoved T) sharpened rather than undermined the workflow: benefit tracks antipodality *removal* (Δcos), while the T-and-probe pair flags information destruction. The diagnostic's ability to rank remedies matters as much as its ability to flag failure.

**The ceiling-violation observation.** The synthetic sweep shows the QNN exceeding the single-shot Helstrom ceiling ½(1 + T) at cos θ = −0.98 (0.694 vs 0.593). This is not a contradiction: the single-shot ceiling bounds a one-measurement decision, while a trained expectation-value classifier aggregates statistics across many measurements and shots. The correct reading is that T *ranks* difficulty for amplitude-encoded models (monotone, Spearman 1.0 on the sweep) without being a literal accuracy ceiling for the trained model — a distinction we develop in Appendix A.

**Benchmarking skepticism.** [Bowles et al., 2024] argue that fair comparisons erase many claimed advantages; our work is complementary. Rather than adjudicate advantage, it supplies a pre-training predictor of a specific failure mode and validates fixes for it under exactly the kind of paired, parameter-matched, statistically corrected protocol that fair benchmarking demands.

---

## 8. Limitations

1. **Simulator-only.** All results are exact statevector simulations. Shot noise, decoherence, and state-preparation depth are absent; the numbers are the QNN's best case. The diagnostic itself is hardware-agnostic (it is a property of encoded data), but the remedy accuracy figures would be no better on real devices.
2. **Five real datasets plus one synthetic family.** The empirical map covers five public binary tasks and one controlled synthetic sweep. Broader validation across more datasets, encodings, and class geometries is future work.
3. **Binary classification only.** The trace-distance diagnostic as defined compares two class-mean densities; multiclass extension (e.g. pairwise or one-vs-rest T) is untested here.
4. **Approximate parameter matching.** The re-uploading arm matches parameter counts only approximately on the 64-dimensional tasks (151 vs 67 on digits and Fashion-MNIST), disclosed in every relevant table; the fixed classical control anchors cross-arm fairness but does not eliminate this asymmetry.
5. **Confirmatory, not pre-registered.** The diagnostic's validation on the five real datasets is retrospective — their outcomes were known when the rule was applied. We claim no pre-registration. The single prospective, falsifiable element is the remedy-ranking forecast (Section 4.3), which went two-for-three: confirmed on heart's recovery and on the adverse ionosphere prediction, refuted on breast cancer (Section 6.5).
6. **Incomplete re-uploading arm.** The re-uploading suite was halted before the breast cancer and ionosphere arms ran; its results (Section 6.5) cover heart, digits, and Fashion-MNIST only. The completed subset behaves exactly as the mechanism predicts, but the arm's coverage is partial and is reported as such.

---

## 9. Conclusion

The failure of amplitude-encoded quantum classifiers on standardized, mean-shift-separated data is established theory: ρ(x) = ρ(−x) forces near-antipodal class means to encode to near-identical states [Wang et al., 2025; Zając et al., 2026]. What has been missing is the workflow around that fact. This paper supplies it: a one-pass, pre-training go/no-go diagnostic — the trace distance T between encoded class means, read through a two-sided rule that pairs T with a cheap classical linear probe and correctly withholds a failure verdict on the Fashion-MNIST false-positive control; an empirical map showing the rule's verdicts agree with measured outcomes on all five real datasets (class-mean cosine predicts the QNN deficit at Spearman ρ = −0.800); three symmetry-breaking remedies A/B-tested under a fully paired, Holm-corrected protocol, recovering accuracy selectively on exactly the flagged datasets (+16.8 to +19.1 pp on flagged versus ≈ 0 on unflagged; breast cancer 0.784 → 0.961) with effect sizes up to d_z = 5.9; a controlled synthetic sweep in which QNN accuracy is monotone in T (Spearman 1.0) while a classical control stays at ceiling, isolating the mechanism; and evidence that the *same* diagnostic, recomputed after a candidate remedy, ranks remedies — committing to a falsifiable forecast that was confirmed on two of three predictions, including a prospectively predicted, Holm-significant harm, and whose single miss identified antipodality removal (Δcos) as the operative recovery predictor. The diagnostic costs a fraction of a single training run and turns a silent, easily-misdiagnosed failure into a decision a practitioner can make before spending compute. Within its stated scope — static amplitude encodings, binary tasks, exact simulation — it is a practical instrument, and its remedy-ranking forecast is the kind of prospective claim that future work should be held to.

---

## References

*(Only inline-cited works are listed; to be reconciled with `A1_REFERENCES.md`.)*

- Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art of benchmarking quantum machine learning models. *arXiv:2403.07059*.
- Helstrom, C. W. (1969). Quantum detection and estimation theory. *Journal of Statistical Physics*, 1(2), 231–252.
- Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005). Transformation of quantum states using uniformly controlled rotations. *Quantum Information and Computation*, 5(6), 467–473.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Schuld, M., & Petruccione, F. (2018). *Supervised Learning with Quantum Computers*. Springer.
- Wang, Wang, Qi, & Wu. (2025). Limitations of amplitude encoding on quantum classification. *arXiv:2503.01545*.
- Zając, Cybulski, Dziewit, & Kulpa. (2026). The inverse Born rule equivalence and its consequences for amplitude-encoded classifiers. *arXiv:2602.21350*.

<!-- Bibliographic data verified against the web-verification unit; to be reconciled with A1_REFERENCES.md. arXiv identifiers are authoritative. -->
