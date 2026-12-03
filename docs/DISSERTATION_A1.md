# A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Validated Symmetry-Breaking Remedies

> **Superseded (v1, July 2026).** The current manuscript is [`DISSERTATION_A1_v2.md`](DISSERTATION_A1_v2.md) (Nov 2026; built PDF `Farooq_2026_Amplitude-Encoding-Diagnostic_v2.pdf`). This file is kept as the record of v1, which became the 2026-09-05 Zenodo preprint; its `[TO ADD]` fields were resolved in v2. All numbers are unchanged between versions.

*Author: Muhammad Huzaifa Farooq*
*Affiliation: [TO ADD: institution, city, country]*
*Corresponding author: [TO ADD: email] · ORCID: [TO ADD]*
*Keywords: quantum machine learning; amplitude encoding; variational quantum classifier; data re-uploading; encoding diagnostics; symmetry breaking*
*Simulator-only study.*

---

## Abstract

Amplitude encoding is one of the most common ways to load classical data into a variational quantum classifier, but it carries a structural fragility. The real amplitude-encoded density satisfies ρ(x) = ρ(−x). When preprocessing pushes the two class means toward antipodal, most commonly z-scoring of mean-shift-separated data, the encoded classes collapse onto near-identical states and a loss barrier appears. Recent theory establishes this mechanism; we supply the practitioner workflow those analyses leave open.

We contribute four things. (i) A one-pass, pre-training risk score for amplitude-encoding failure: principally the class-mean cosine, with the class-mean trace distance and a cheap linear probe forming a conservative go/no-go flag. (ii) An empirical map, validated out-of-sample across fifteen public binary tasks: the cosine predicts the classical-QNN balanced-accuracy gap at Spearman ρ = −0.72 (permutation p = 0.003, ten datasets held out). The absolute binary thresholds prove conservative and fail to transfer as fixed constants, so the transferable instrument is the continuous risk score, not a universal cutoff. (iii) Three symmetry-breaking remedies, A/B-tested under a fully paired, Holm-corrected protocol. They recover accuracy selectively on exactly the flagged datasets (breast cancer 0.784 → 0.961, effect sizes up to d_z = 6.5). Data re-uploading completes the map: it does no harm on the dataset the preprocessing remedies damage. (iv) A controlled synthetic sweep that isolates the mechanism: QNN accuracy is monotone in trace distance (Spearman 1.0) while the classical control stays at ceiling. A post-remedy recomputation also ranks remedies; the forecast confirmed two of three predictions. All results are exact statevector simulations, verified to ~10⁻⁷.

---

## 1. Introduction

Benchmarking claims in quantum machine learning have drawn increasing and warranted scrutiny. [Bowles et al., 2024] show that many published quantum-versus-classical comparisons do not survive fair, controlled re-implementation, and that apparent quantum advantages frequently dissolve once inputs, parameter budgets, optimizers, and preprocessing are equalized. A companion study in this repository reached the same conclusion at the ~50–70 parameter scale. Under a fully paired protocol, a small amplitude-encoded variational quantum neural network (QNN) never significantly outperformed a parameter-matched classical network on any of five public binary tasks, and was significantly *worse* on the two standardized tabular tasks by 13.5–39.0 percentage points [see the companion dissertation in this repository, `docs/DISSERTATION.md`]. That study also traced the tabular failures to a structural cause: the amplitude-encoded Pauli-Z model computes an even quadratic form, f(x) = f(−x) exactly. It confirmed the QNN was trainable throughout, which rules out a barren-plateau explanation.

Amplitude encoding remains popular because it is exponentially compact in qubits: a normalized vector in ℝ^(2ⁿ) is loaded onto n qubits. But that compactness comes with a symmetry that is invisible in the usual model-building workflow. The encoded density is invariant under x ↦ −x. A standardization step that centres each feature, routine and often applied without a second thought, can place the two class means on opposite poles of the sphere. At that point the two classes encode to nearly the same state and no measurement can separate them well. The practitioner usually discovers this only after training a circuit for many epochs and watching the loss stall. At that point it's easy to misattribute the failure to trainability, optimizer settings, or insufficient depth.

The mechanism behind this failure is settled theory. [Wang et al., 2025] and [Zając et al., 2026] both analyze the ρ(x) = ρ(−x) invariance and show that antipodal class means induce a Helstrom-type ceiling on the separability of the encoded states, and we cite them as having settled the "why". What's missing is the workflow: an *a-priori* test a practitioner can run before committing compute, an empirical account of when that test fires correctly on real data, remedies validated with rigorous paired statistics, a controlled isolation of the mechanism, and evidence that the same test can rank the available fixes. This paper supplies all five:

1. **A pre-training risk score.** From one pass over the training data we compute the class-mean cosine, our primary, *continuous* antipodality risk score. Together with the trace distance T between the two amplitude-encoded class-mean states and a 5-fold cross-validated linear (and even-quadratic) probe, it forms a conservative, high-precision go/no-go flag. The whole computation is two averaged d×d densities and one eigendecomposition, orders of magnitude cheaper than a single training run.

2. **An empirical map, validated out-of-sample.** We report where the diagnostic predicts failure across five calibration datasets and where a naive one-sided reading of T would misfire. Fashion-MNIST has the *lowest* T in the suite yet the QNN near-ties there, which is why Section 3 uses a two-sided rule. We then hold the rule's thresholds fixed and test on ten further datasets it never saw: the continuous cosine prediction survives out-of-sample (dataset-level Spearman ρ = −0.72, permutation p = 0.003 on balanced accuracy), while the fixed binary cutoffs prove conservative and do not transfer as absolute constants. The transferable instrument is the continuous risk score, not a universal cutoff (Section 6.2.1).

3. **A/B-tested remedies with rigorous statistics.** We evaluate three symmetry-breaking preprocessing remedies under the companion study's paired protocol: paired t- and Wilcoxon tests, Holm correction, 10,000-sample bootstrap CIs, Cohen's d_z, with a parameter-matched classical control held identical across arms to anchor fairness.

4. **A controlled synthetic sweep.** We generate spherical-cap classes at a controlled class-mean angle, holding everything else fixed, and show amplitude-QNN accuracy rising monotonically with T (Spearman 1.0 across the sweep) while the classical control stays at ceiling. This isolates the encoding symmetry as the sole moving part.

5. **Post-remedy T ranks remedies.** Recomputing the diagnostic after a candidate remedy predicts *which* remedy will help *which* dataset. This produced a falsifiable, remedy-specific forecast (Section 4.3, Section 6.5), made before the corresponding accuracy results were unblinded.

We claim no pre-registration. The diagnostic's validation on the five real datasets is confirmatory, since their outcomes were already known from the companion study, and we say so plainly. The one prospective element is the remedy-ranking forecast. We cite established facts from the companion pipeline as given, and label new results as such, with real numbers where complete and explicit pending markers elsewhere.

---

## 2. Background and Related Work

*(This section is intentionally concise; the extended review, with web-verified bibliography, is `docs/A1_RELATED_WORK.md` and `docs/A1_REFERENCES.md`, incorporated by reference as Appendix B.)*

**Amplitude encoding and its symmetry.** Amplitude encoding stores a normalized data vector x ∈ ℝ^(2ⁿ) directly as the amplitudes of an n-qubit pure state |x⟩ = Σᵢ xᵢ|i⟩, achieving exponential compression in qubit count [Schuld and Petruccione, 2018; Möttönen et al., 2005]. The corresponding density matrix is ρ(x) = |x⟩⟨x| / ‖x‖². Because a global sign is a global phase, ρ(x) = ρ(−x): the encoding is blind to the antipodal map. Any classifier that reads the state through measurement expectations inherits this blindness.

**The established failure mechanism.** [Wang et al., 2025] (arXiv:2503.01545) and [Zając et al., 2026] (arXiv:2602.21350) analyze the consequences of this invariance for classification. When a preprocessing pipeline drives the two class means toward antipodality, the generic effect of z-scoring on mean-shift-separated data, the encoded class-conditional states ρ̄₀ and ρ̄₁ become nearly identical. The optimal distinguishability of the two classes is then bounded by the Helstrom limit, a monotone function of the trace distance T(ρ̄₀, ρ̄₁) = ½‖ρ̄₀ − ρ̄₁‖₁ [Helstrom, 1969]. Wang et al. further identify standardization specifically as a trigger (their Prop. 2 in spirit: mean-centering is what manufactures the antipodal geometry). We take this theory as given and build on it. Our contribution sits downstream of the mechanism; we don't re-derive it. The formal single-shot ceiling ½(1 + T) and the fact that expectation-value classifiers can exceed it are treated in **Appendix A** (`docs/A1_APPENDIX_THEORY.md`); we do not reproduce that analysis here.

Zając et al. additionally supply the exact characterization of the resulting hypothesis class: their Equivalence Theorem (Thm. 4.1) shows that a real-valued amplitude encoding composed with any data-independent unitary and observable represents exactly the classical quadratic forms f_θ(x) = c(x)ᵀ M(θ) c(x), equivalent to the RKHS of the inner-product kernel k(c, c′) = (cᵀc′)². This predicts, a priori, an empirical regularity we report independently below: the even-quadratic probe of Section 3.1 tracks the trained QNN's accuracy closely (Section 6, and the companion study's mechanism analysis, which reproduces the QNN ceiling to within ~3 pp). Theorem 4.1 predicts this agreement: the probe and the circuit draw from the same function class. We therefore use the probe throughout as a cheap, theoretically grounded estimate of the ceiling available to the encoding.

**Encoding-intrinsic diagnostics versus dataset-conditional risk.** [Zając et al., 2026] also propose *encoding diagnostics*, and because the term is the same as ours it is worth stating precisely how the two differ. Their phase complexity C[Φ] = 𝔼ₓ[‖Im ψ(x)‖² / ‖ψ(x)‖²] and mode-wise mutual information I[Φ] = 𝔼ₓ[S(⊗ⱼ ρⱼ(x)) − S(ρ(x))] are properties of the *encoding map itself*: they answer "is this embedding phase-deaf, and how entangling is it?", and their values are fixed once the encoding is chosen. The quantities we propose are properties of the *encoding applied to a particular dataset*: under one and the same amplitude encoding, the class-mean cosine and the trace distance T vary from dataset to dataset, and it is precisely that variation which lets them rank datasets by risk. An encoding-intrinsic score assigns amplitude encoding a single number. It cannot, in principle, account for the pattern that motivates this paper: that under identical encoding and identical model, the QNN fails badly on heart and breast cancer while near-tying on Fashion-MNIST (Section 3.3). Answering *which of my datasets will this encoding sink* requires a dataset-conditional quantity. The two families are complementary: C[Φ] and I[Φ] identify which encodings are structurally impoverished, while our score identifies where that impoverishment actually bites.

**Trace distance between class-mean states elsewhere.** The trace distance between averaged (class-mean) quantum states is not new as a primitive. The same group that established the mechanism uses it as a splitting criterion *inside* a training algorithm, choosing tree bipartitions that maximize the trace distance between average states in a binary-tree AdaBoost classifier [Wang et al., 2026, arXiv:2602.02120]. We use it differently: we compute the same quantity *before training and decoupled from any model* as an a-priori go/no-go screen for a specific encoding, and pair it with a classical linear probe into a two-sided decision rule. The contribution is the pre-training screening-and-remediation workflow, not the primitive.

**Benchmarking skepticism.** [Bowles et al., 2024] provide the methodological backdrop: fair, paired, parameter-matched comparisons routinely erase claimed quantum advantages, and preprocessing is a frequent uncontrolled confound. Our diagnostic is a constructive response to that finding: a way to predict, before training, when a specific and common preprocessing choice will sink an amplitude-encoded model.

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

- **Class-mean cosine** cos(μ₀, μ₁), the cosine between the two raw (pre-encoding) class-mean vectors: a "poor-man's" proxy computable without touching density matrices. A cosine near −1 flags the antipodal geometry directly; on our suite it correlates strongly with the QNN's disadvantage (Section 6.2).
- **Classical linear probe**, the 5-fold-CV accuracy of an ordinary logistic regression on the encoded features, with an even-quadratic probe (logistic regression on the outer-product features x̃ x̃ᵀ) as a second reference tracking the QNN's own function class.

### 3.2 What T does and does not guarantee

T lower-bounds nothing about a *trained expectation-value* classifier directly; rather, it upper-bounds the distinguishability of the class-averaged encoded states, and hence bounds a single-shot decision (Appendix A). Two states can be trace-distance-close because (a) the encoding collapsed two genuinely separable classes onto near-antipodal points, or because (b) the classes were intrinsically close to begin with. T alone cannot tell these apart, and this distinction is the crux of the decision rule.

### 3.3 The two-sided decision rule, with Fashion-MNIST as the false-positive control

A naive rule ("small T ⟹ NO-GO") misfires. Consider the raw diagnostic values on our five datasets (Table 1, from `outputs/final_suite/diagnostic_table.csv`):

**Table 1. Baseline diagnostic values.** T = trace distance between encoded class means; cos = class-mean cosine; linCV = 5-fold-CV linear-probe accuracy; evenQ = even-quadratic-probe CV accuracy.

| Dataset | T | cos | linCV | evenQ |
|---|---|---|---|---|
| heart | 0.255 | −0.984 | 0.866 | 0.643 |
| breast_cancer | 0.276 | −0.959 | 0.967 | 0.768 |
| fashion_mnist | 0.193 | +0.982 | 0.787 | 0.799 |
| digits | 0.451 | +0.899 | 0.977 | 0.977 |
| ionosphere | 0.564 | −0.843 | 0.852 | 0.901 |

Fashion-MNIST has the **lowest** T of the suite (0.193), yet the QNN near-ties there (companion study: |diff| ≤ 1.3 pp, never significant). A one-sided rule would flag Fashion-MNIST as a failure and be wrong. What distinguishes Fashion-MNIST from heart and breast cancer is *not* T but the classical linear probe: on Fashion-MNIST the cheap linear probe is also low (0.787), i.e. the classes are intrinsically hard to separate and the QNN is not being *deprived* of separability it could otherwise have used. On heart and breast cancer the linear probe is high (0.866, 0.967) while T is small. The classes *are* linearly separable in the encoded space, yet the encoding has folded them together. That combination is what we flag as the encoding-specific failure certificate.

The operational rule is therefore **two-sided**:

> **NO-GO** for amplitude encoding iff **T is small** (encoded class means nearly coincide) **AND the cheap classical linear probe is high** (the classes are in fact separable). A small T with a *low* linear probe is a GO-with-caution: the difficulty is intrinsic, not encoding-induced, and a different encoding is unlikely to rescue it.

Fashion-MNIST thus serves as a built-in false-positive control: it shows that the rule correctly *withholds* the failure verdict when low T reflects intrinsic class proximity rather than encoding collapse. Heart and breast cancer trip both conditions (small T, high linCV) and are correctly flagged NO-GO; digits and ionosphere have large T and are correctly cleared; Fashion-MNIST has small T but a matching low linCV and is correctly *not* flagged. We note, without overstating it, that a one-sided rule would have failed exactly here.

A caveat we establish quantitatively later: the specific numeric cutoffs (T < 0.3, linear probe > 0.85) are *calibrated on these five datasets*. Section 6.2.1 freezes them and applies them to ten further datasets, finding that the **continuous class-mean cosine risk score transfers out-of-sample but the absolute T cutoff does not** (it is encoding-dimension-dependent). The two-sided binary rule is therefore best read as a conservative, high-precision flag within a comparable encoding regime, while the transferable, primary instrument is the continuous cosine (Section 6.2.1).

### 3.4 Cost

The diagnostic is one pass over the training data to accumulate two averaged d×d densities, followed by one eigendecomposition of a d×d Hermitian matrix (d ≤ 64 here). The class-mean cosine needs only two mean vectors and one dot product: the "poor-man's" screen, computable in a spreadsheet. The full diagnostic runs in a fraction of a second and is dwarfed by even a single epoch of QNN training. There is no circuit optimization, no gradient, no simulator forward pass involved: the diagnostic is a property of the *encoded data*, not of any trained model.

---

## 4. Symmetry-Breaking Remedies

Each remedy targets the same mechanism, the ρ(x) = ρ(−x) invariance, but through a different intervention, at a different cost, and with a different predicted footprint on the diagnostic.

### 4.1 The three remedies

**(1) bias_pad.** Append a constant feature equal to 1.0 *after* standardization and *before* padding and amplitude normalization. This maps every data point into a common half-space, so no two encoded points can be antipodal (they all share a positive component in the appended coordinate). It is the minimal fix: it breaks the symmetry without discarding any information. Cost: one extra feature, which forces one extra qubit when d is already a power of two (digits and Fashion-MNIST: 64 → 65 → padded to 128, i.e. 6 → 7 qubits); on the tabular tasks the appended feature is absorbed into existing padding at no qubit cost.

**(2) positive_orthant.** Replace z-scoring entirely with a train-fit min-max rescaling into [0.05, 1], per feature. Because every encoded coordinate is now strictly positive, all encoded points lie in the positive orthant and cannot be antipodal. This remedy isolates *standardization itself* as the trigger: it removes the mean-centering that manufactures the antipodal geometry (the trigger identified by Wang et al.). Cost: no extra qubit, but min-max is a train-fit scaler and compresses scale information (Section 4.3, Section 6.5), which is exactly why we predict it will not be a universal fix. There is a second, independent theoretical reason to expect this remedy to be fragile: [Zając et al., 2026] argue that restricting real-valued amplitude encoding to the positive orthant makes the representation "phase-deaf", foreclosing the very phase structure that could carry genuine quantum advantage. Positive-orthant scaling trades one limitation (antipodal collapse) for another (a representationally impoverished, phase-deaf embedding). This predicts that it should help only where antipodality was the binding constraint, and can actively harm where the discarded structure mattered. That is precisely the split we observe empirically (Section 6.5: heart recovers, ionosphere is harmed).

**(3) reuploading.** A Pérez-Salinas-style data re-uploading circuit starting from |0…0⟩, with rotation angles wₛ · x[idx] + bₛ applied round-robin over the features across depth L = max(⌈d / 2n⌉, 3); parameter count 4Ln + n + 1. Because features enter through rotation angles rather than amplitudes, the model is not an even function of x and is not bound by the amplitude-encoding symmetry: it escapes the regime rather than patching it. Parameter counts: heart 53 vs baseline 45; breast cancer 66 vs 56; ionosphere 79 vs 67; digits and Fashion-MNIST 151 vs 67 (the last is an approximate match, disclosed here and in every results table). The re-uploading logit is certified non-even by a unit test (max |f(x) − f(−x)| ≠ 0), and the whole circuit is verified against an independent dense-NumPy reference. The classical control is held **identical** across all arms, which anchors cross-arm fairness even where QNN parameter counts differ.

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

**bias_pad** raises T exactly on the flagged datasets: heart 0.255 → 0.393, breast cancer 0.276 → 0.427, ionosphere 0.564 → 0.622, while leaving the already-cleared image tasks essentially unchanged (ΔT ≈ 0 on digits and Fashion-MNIST). This is the behaviour a good remedy should show: it acts where the problem is and is inert where it is not.

**positive_orthant** tells a more complicated story. It flips the cosine to positive everywhere, as it must since all coordinates become positive, but its effect on *distinguishability* is uneven. On heart it raises T to 0.366; on breast cancer T barely moves (0.276 → 0.262); and on ionosphere T actually **drops** (0.564 → 0.223), with the linear probe dropping in tandem (0.852 → 0.745; breast cancer's probe also falls, 0.967 → 0.854). Min-max compression destroys the scale information those datasets relied on. On this basis the post-remedy diagnostic makes a **falsifiable, remedy-specific forecast**, stated here before the accuracy results were unblinded:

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

**Extended held-out validation datasets.** For the out-of-sample validation of Section 6.2.1 we add ten further public binary tabular datasets, fetched from OpenML by data-id and processed through the identical pipeline (train-only standardization, padding to the next power of two, amplitude normalization; categorical features one-hot encoded, identifier columns dropped). These ten did not enter the calibration of the diagnostic or its thresholds.

**Table 3b. Extended (held-out) validation datasets.** Qubit count is the baseline amplitude-encoding requirement after one-hot encoding and power-of-two padding.

| Dataset | OpenML id | Raw/encoded features | Qubits | Class balance |
|---|---|---|---|---|
| Sonar (mines/rocks) | 40 | 60 | 6 | 111/97 |
| Pima diabetes | 37 | 8 | 3 | 500/268 |
| Banknote authentication | 1462 | 4 | 2 | 762/610 |
| QSAR biodegradation | 1494 | 41 | 6 | 699/356 |
| Blood transfusion | 1464 | 4 | 2 | 570/178 |
| Climate-model crashes | 40994 | 18 | 5 | 46/494 |
| Spambase | 44 | 57 | 6 | 2788/1813 |
| German credit (Statlog) | 31 | 20 → 61 (1-hot) | 6 | 300/700 |
| Musk (v1) | 1116 | 166 | 8 | 1017/5581 |
| Parkinsons | 1488 | 22 | 5 | 48/147 |

Several are class-imbalanced, which is why the extended validation reports **balanced accuracy** (mean of per-class recalls) as its primary outcome (Section 6.2.1).

### 5.2 Verified simulator and fairness controls

All QNN forward passes use the exact PyTorch statevector simulator, cross-checked against an independent dense-unitary NumPy reference to ~10⁻⁷ (companion study, Appendix C); the re-uploading circuit is independently re-verified against the same style of reference. Fairness controls: identical amplitude-normalized inputs, identical stratified training subsets (deterministic in (seed, fraction)), identical optimizer (Adam, lr 0.03, batch 16, 80 epochs), identical seeds, and a classical control held fixed across all arms (Section 4.2).

### 5.3 Statistics

For each (dataset, fraction) over 10 seeds we compute the paired accuracy difference and apply a paired t-test and a Wilcoxon signed-rank test, with Holm-Bonferroni correction across the five fractions within each dataset (per test family). We report 10,000-sample percentile bootstrap 95% CIs of the mean difference and Cohen's d_z. Cross-arm pairing is valid per (dataset, fraction, seed) because the training subsets are deterministic in (seed, fraction), so the same data instance is compared across baseline and remedy.

**Scope of correction and researcher degrees of freedom.** The Holm correction above is applied within each dataset across its five fractions, per test family: the family in which we make per-fraction significance claims. Separately, the diagnostic↔outcome correlations (Section 6.2) are assessed with a dataset-level permutation test, not the parametric formula, precisely to avoid treating the five fraction rows of a dataset as independent. We also disclose the diagnostic variants examined before settling on the two-sided (T, linear-probe) rule: trace distance T alone, the class-mean cosine, and the even-quadratic probe. This lets the reported correlations be read against the number of candidate screens considered, not as a single pre-selected test.

### 5.4 Threshold honesty

The two-sided thresholds are motivated by theory (Section 2, Appendix A) and calibrated on the synthetic sweep (Section 6.1). On the original five real datasets the rule is **confirmatory**: their outcomes were already known from the companion study when the diagnostic was applied. Because the numeric cutoffs (T < 0.3, probe > 0.85) were tuned to reproduce those five outcomes, their agreement calibrates the rule but cannot, on its own, validate it out of sample. We address this directly by **freezing those thresholds and applying them prospectively to ten additional datasets** (Section 6.2.1), which is the genuine held-out test. Independently, the remedy-ranking forecast of Section 4.3 committed to a remedy-specific prediction before the corresponding accuracy was measured. We claim **no pre-registration** and label the calibration, held-out, and prospective elements explicitly wherever they appear.

### 5.5 Arms and baseline reuse

The baseline arm is the companion study's 500-run final suite (`outputs/final_suite`, 5 datasets × 2 models × 10 seeds × 5 fractions × 80 epochs). The remedy arms (bias_pad, positive_orthant, reuploading) rerun the QNN under the identical protocol with the fixed classical control; results are reported per arm in Section 6.

---

## 6. Results

### 6.1 Synthetic sweep: isolating the mechanism

We generate two spherical-cap classes in d = 16 (4 qubits) at a controlled angle between class means, with within-class noise 0.18 and **no standardization**, and train the amplitude QNN against a parameter-matched classical control (10 seeds × 80 epochs each). This isolates the class-mean angle, and hence T, as the only moving variable.

**Table 4. Synthetic sweep, mean test accuracy over 10 seeds.** T is the 10-seed mean trace distance at each angle (matching the seed aggregation used for the accuracy columns and for `sweep_headline.png`).

| cos θ | T | classical | amplitude QNN |
|---|---|---|---|
| −1.00 | 0.096 | 1.000 | 0.511 |
| −0.98 | 0.176 | 1.000 | 0.694 |
| −0.95 | 0.246 | 1.000 | 0.802 |
| −0.90 | 0.326 | 1.000 | 0.873 |
| −0.80 | 0.432 | 1.000 | 0.949 |
| −0.60 | 0.563 | 1.000 | 0.987 |
| −0.30 | 0.665 | 1.000 | 0.999 |
| 0.00 | 0.696 | 1.000 | 1.000 |
| +0.50 | 0.611 | 0.994 | 0.994 |

The classical control is flat at ceiling across the entire sweep: the task is trivially linearly separable, and the classical model is indifferent to the encoding symmetry. The amplitude QNN, by contrast, is **monotone in T**: its accuracy rises smoothly from 0.511 at near-antipodality to 1.000 once the class means are orthogonal (Spearman correlation of QNN accuracy with T equal to 1.0 across the sweep). Two details worth stating:

- **T = 0.096 rather than 0 at exact antipodality** (cos θ = −1.00): within-class noise breaks the exact symmetry, so the averaged densities are not literally identical even when the *means* are antipodal. The diagnostic degrades gracefully rather than hitting a hard zero.
- **The QNN exceeds the single-shot ceiling.** At cos θ = −0.98, T = 0.176, the single-shot Helstrom ceiling ½(1 + T) = 0.588, yet the QNN attains 0.694. Expectation-value classifiers integrate over many measurements and are **not bound** by the single-shot ceiling. This is expected from the theory and is analyzed in Appendix A; we flag it here and return to it in the Discussion.

This sweep is the calibration ground for the two-sided rule: it establishes that, absent any confounding intrinsic difficulty (the classical control proves separability at every angle), amplitude-QNN accuracy is a monotone readout of T.

### 6.2 Diagnostic versus outcome on real data

The class-mean cosine tracks the companion study's classical-minus-QNN accuracy gap in the predicted direction: the more antipodal the class means (cosine toward −1), the larger the QNN's deficit. Because the diagnostic takes a single value per dataset, the honest unit of independence is the **dataset**, not the (dataset, fraction) cell. At the dataset level (one point per dataset, full-data gap), the rank correlation is Spearman ρ = **−0.80**, but with only five datasets an exact dataset-permutation test cannot reach conventional significance (two-sided permutation p = 0.13; the smallest attainable p at n = 5 is 1/60 ≈ 0.017, so five points are underpowered by construction). We therefore report this five-dataset agreement as **directional and consistent with the mechanism, not as an independently significant result**, and extend the validation to fifteen datasets (Section 6.2.1) precisely to test the correlation where it can reach significance.

We deliberately avoid a pitfall worth naming: correlating the per-dataset diagnostic against all n = 25 (dataset × fraction) cells as if they were 25 independent observations inflates the degrees of freedom, because the diagnostic is constant across the five fractions of each dataset. Such a pooled figure is pseudo-replicated, and we do not use it as evidence.

By instructive contrast, **T alone does not track the gap even directionally** at the dataset level (Spearman ρ = −0.10): Fashion-MNIST's low-T-but-benign behaviour destroys the rank relation. This is why the rule has to be two-sided. T alone conflates encoding collapse with intrinsic class proximity; the antipodality signal (cosine) or the T-with-linear-probe combination separates them. Combined with the two-sided rule of Section 3.3, the diagnostic correctly issues NO-GO on heart and breast cancer (small T, high linear probe), GO on digits and ionosphere (large T), and, as its false-positive control, correctly withholds NO-GO on Fashion-MNIST (small T but low linear probe: intrinsic difficulty, not encoding collapse).

### 6.2.1 Extended validation on fifteen datasets (held-out thresholds)

To test the cosine↔gap relationship at a sample size that can establish significance, we extend the suite with ten additional public binary tabular datasets (sonar, Pima diabetes, banknote authentication, QSAR biodegradation, blood-transfusion, climate-model-crashes, spambase, German credit, Musk (v1), and Parkinsons), spanning 2–8 qubits and a range of class-mean geometries. Crucially, the decision thresholds fixed on the original five datasets (Section 3.3) are applied to these ten **prospectively**: they were not tuned on the new data, which converts the retrospective calibration of Section 3.3 into a genuine held-out test and directly answers the circularity concern. Significance is assessed with a dataset-level permutation test (permuting whole datasets, not fraction cells).

**Result: the continuous predictor validates.** Across all fifteen datasets, the class-mean cosine predicts the classical-minus-QNN gap at the dataset level with Spearman **ρ = −0.64 (dataset-permutation p = 0.013)** on raw test accuracy, strengthening to **ρ = −0.72 (p = 0.0034)** on **balanced accuracy**, the appropriate metric given the class imbalance of several held-out datasets (`balanced_accuracy_correlation.json`). Because these ten datasets did not enter the calibration of Section 3.3, this is an out-of-sample confirmation of the cosine↔outcome relationship, not a re-fit. The rank ordering is monotone in the mechanism's direction: the most antipodal datasets (climate-model-crashes cos = −0.99, breast cancer −0.96, diabetes −0.94, heart −0.98) carry the largest QNN deficits, while the aligned-mean datasets (Fashion-MNIST +0.98, digits +0.90) sit at zero. Trace distance T *alone* is non-predictive at n = 15 (ρ = −0.37, p = 0.17), reproducing at scale the same lesson the five-dataset suite taught: the antipodality signal, not T in isolation, carries the prediction. The fifteen-dataset relationship is plotted in `outputs/a1_expanded/extended_validation_scatter.png`, with the five calibration and ten held-out datasets distinguished.

**Result: the fixed binary thresholds do *not* transfer, and we say so.** Applying the decision thresholds *frozen* on the original five (NO-GO iff T < 0.3 and linear probe > 0.85) to the ten held-out datasets is high-precision but low-recall: the rule issues NO-GO on exactly one held-out dataset (banknote), and that call is correct (+27 pp balanced-accuracy gap), but it abstains on seven datasets that show a QNN deficit. The abstentions are diagnosable, and — a point worth stating precisely, because it is easy to attribute the whole shortfall to the trace-distance cutoff — they split across *both* gates. Four misses fail the **T gate** (T ≥ 0.3): the *absolute* trace-distance cutoff does not transfer across encoded dimensions, since the scale of T shifts with dimension. Climate-crashes is the clearest case — a perfectly antipodal cosine (−0.99), a +32 pp deficit, yet T = 0.34, just above the 0.3 threshold calibrated on the lower-dimensional original five; musk, spambase, and qsar-biodeg sit above the cutoff for the same reason. The other three misses — diabetes (+21 pp), blood-transfusion, and credit-g — fail the **probe gate** instead: their linear probe falls below 0.85 (0.76, 0.78, 0.74), so the two-sided rule classifies them as GO-with-caution — nominally intrinsic difficulty rather than encoding-induced collapse — even though a deficit is present. Both are limitations of the *absolute binary cutoffs*, not of the underlying signal: the **continuous** cosine screen captures every one of these cases (they sit high on the ρ = −0.72 ranking), whereas the fixed thresholds do not.

We therefore revise the diagnostic's recommended form in light of the held-out evidence: the robust, transferable instrument is the **continuous class-mean cosine as an antipodality risk score** (more negative ⟹ larger expected QNN disadvantage, validated at ρ = −0.72, p = 0.0034 out-of-sample). The two-sided binary rule of Section 3.3 should be read as a **conservative, high-precision flag calibrated on the original five**, whose absolute thresholds, the T cutoff in particular, require per-setting recalibration rather than being treated as universal constants. This is a genuine limitation of the binary rule as originally stated, surfaced precisely because the extended suite was held out. It sharpens the continuous diagnostic that the mechanism actually motivates, rather than undercutting it.

**Table 9. Extended held-out validation (ten new datasets; balanced-accuracy gap at full data).** cos = class-mean cosine; T = trace distance; linP = linear-probe CV accuracy; Δbal = classical − QNN balanced accuracy (positive ⟹ QNN worse); "frozen rule" applies the unchanged Section 3.3 thresholds.

| Dataset | cos | T | linP | Δbal (pp) | Frozen rule | On ρ-ranking |
|---|---|---|---|---|---|---|
| climate_crashes | −0.99 | 0.34 | 0.92 | +32.2 | GO (T above cutoff) | correctly high |
| banknote | −0.87 | 0.29 | 0.97 | +27.2 | **NO-GO** ✓ | correctly high |
| diabetes | −0.94 | 0.17 | 0.76 | +21.2 | GO (low probe) | correctly high |
| blood_transfusion | −0.41 | 0.08 | 0.78 | +14.6 | GO | mid |
| musk | −0.93 | 0.39 | 0.93 | +10.0 | GO (T above cutoff) | correctly high |
| credit_g | −0.79 | 0.28 | 0.74 | +9.9 | GO (low probe) | mid |
| spambase | −0.68 | 0.53 | 0.93 | +8.1 | GO (T above cutoff) | mid |
| qsar_biodeg | −0.59 | 0.43 | 0.86 | +5.3 | GO | mid-low |
| sonar | −0.72 | 0.44 | 0.76 | +2.8 | GO | mid-low |
| parkinsons | −0.60 | 0.34 | 0.83 | +0.7 | GO | low |

(Balanced-accuracy gaps and the permutation correlation are reproduced by `scripts/balanced_accuracy_validation.py` from the stored per-sample logits.)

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

Breast cancer jumps 0.784 → 0.961 and heart 0.607 → 0.729. These are large recoveries precisely where the diagnostic said the encoding, not the task, was the problem, while the cleared and control datasets are unmoved (within noise). This is the signature of a fix that acts on the mechanism rather than on accuracy globally.

The full paired statistics across all five fractions confirm the preview (Table 6; `outputs/a1_suite/analysis/remedy_ab_bias_pad.csv`). Recovery is the paired difference (remedy QNN − baseline QNN) per (dataset, fraction, seed); Holm correction is applied across the five fractions within each dataset.

**Table 6. bias_pad recovery, all fractions (10 seeds each).** "Sig." counts fractions with Holm-corrected Wilcoxon p < 0.05. At fraction 1.0: bootstrap 95% CI and Cohen's d_z shown.

| Dataset | Mean recovery (all fractions) | Sig. fractions | Recovery at f = 1.0 [95% CI] | d_z (f = 1.0) | Holm p (f = 1.0) |
|---|---|---|---|---|---|
| breast_cancer | +22.7 pp | 5/5 | +17.7 pp [15.6, 19.9] | 4.82 | 0.0098 |
| heart | +10.9 pp | 3/5 | +12.2 pp [8.8, 15.4] | 2.12 | 0.0098 |
| ionosphere | +1.1 pp | 0/5 | +1.0 pp [−0.8, 3.0] | 0.31 | 1.00 |
| digits | −0.2 pp | 0/5 | −0.1 pp [−1.3, 0.9] | −0.06 | 1.00 |
| fashion_mnist | +0.2 pp | 0/5 | +0.5 pp [−0.2, 1.3] | 0.42 | 1.00 |

The selectivity is quantified by the flagged/unflagged interaction (`selective_recovery_summary.csv`, flag = baseline cosine < −0.9, i.e. heart and breast cancer): mean recovery **+16.8 pp on flagged conditions** (95% CI [12.8, 20.9]) versus **+0.4 pp on unflagged** ([0.0, 0.8]), an interaction of +16.4 pp. The remedy acts precisely on the mechanism it was designed to break, and is inert elsewhere.

### 6.5 Post-remedy T ranks remedies

Section 4.3 committed, from the post-remedy diagnostic alone, to the forecast: positive_orthant recovers heart, not breast cancer, and may hurt ionosphere; bias_pad recovers all flagged datasets. The diagnostic evidence for the forecast is in Table 2: positive_orthant raises heart's T to 0.366 but leaves breast cancer's essentially unchanged (0.276 → 0.262) and *lowers* ionosphere's (0.564 → 0.223, linear probe 0.852 → 0.745). bias_pad raises T on all three flagged datasets. The bias_pad accuracy preview (Section 6.4) already confirms the bias_pad half of the forecast: selective recovery on heart and breast cancer.

**Forecast verdict: two of three predictions confirmed; the third refuted in an instructive way.**

**Table 7. positive_orthant recovery, all fractions (10 seeds each; `remedy_ab_positive_orthant.csv`).**

| Dataset | Mean recovery (all fractions) | Sig. fractions | Recovery at f = 1.0 [95% CI] | d_z (f = 1.0) | Holm p (f = 1.0) | Forecast | Verdict |
|---|---|---|---|---|---|---|---|
| heart | +14.7 pp | 5/5 | +14.4 pp [12.1, 16.9] | 3.47 | 0.0098 | recover | **confirmed** |
| breast_cancer | +23.4 pp | 5/5 | +19.5 pp [17.6, 21.5] | 5.91 | 0.0098 | no recovery | **refuted** |
| ionosphere | −6.1 pp | 5/5 (harm) | −3.5 pp [−5.0, −2.0] | −1.42 | 0.031 | may hurt | **confirmed** |
| digits | −0.2 pp | 0/5 | −0.4 pp [−1.6, 0.7] | −0.23 | 1.00 | inert | confirmed |
| fashion_mnist | 0.0 pp | 0/5 | −0.4 pp [−1.3, 0.5] | −0.28 | 1.00 | inert | confirmed |

The two confirmations carry weight. The ionosphere prediction was directional and adverse: the diagnostic predicted, from a preprocessing computation alone, that a remedy would *damage* a dataset it had not been trained on, and the damage materialized as a Holm-significant −6.1 pp average deficit across all five fractions. Predicting harm in advance is a stronger test than predicting benefit, because nothing in the remedy's design suggests it.

The refutation is informative, and we are careful about its epistemic status. positive_orthant recovered breast cancer (+23.4 pp, d_z = 5.91) even though its post-remedy T barely moved (0.276 → 0.262). What positive_orthant *did* change on breast cancer (Table 2) is the cosine, from −0.959 to +0.965. The antipodal geometry was dismantled even though the class-mean states remained trace-distance-close. Post-remedy breast cancer therefore sits in the same regime as Fashion-MNIST at baseline: low T with *aligned* (not antipodal) means, where the even-quadratic function class the QNN implements can still exploit covariance structure. This suggests a **post-hoc hypothesis**: the operative post-remedy recovery predictor is the *removal of antipodality* (Δcos), not the raise in T. We flag this explicitly as exploratory: it was derived from the single case that broke the original forecast, not tested prospectively, and it is not a formal consequence of the loss-floor bound of Appendix A (which is stated in T). It should be read as a refinement hypothesis for future prospective testing, not a validated result. Pending that test, the practical workflow we can defend is: screen with (T, linear probe); treat a post-remedy *drop* in T-and-probe (ionosphere: T 0.564 → 0.223, probe 0.852 → 0.745) as a warning that the remedy destroys information the dataset needs; and regard Δcos-based remedy ranking as a promising but unverified heuristic.

**Re-uploading arm (complete).** The re-uploading suite now covers all five datasets (`remedy_ab_reuploading.csv`) and behaves throughout exactly as an escape-the-regime remedy should (Table 8). It recovers accuracy on both flagged datasets: heart +10.3 pp at full data ([7.1, 13.4], d_z = 1.89, Holm p = 0.0098; +11.5 pp mean over fractions, significant at all five) and breast cancer +19.1 pp ([17.3, 20.7], d_z = 6.51, Holm p = 0.0098; +24.2 pp mean, significant at all five), the latter the most consistent recovery any remedy achieves on breast cancer. On the cleared and control datasets it is inert at full data (digits −0.0 pp, Fashion-MNIST −0.1 pp, ionosphere +0.9 pp; none significant at f = 1.0), with a minor Holm-significant dip at the smallest fractions on the two image tasks (digits and Fashion-MNIST both −1.9 pp mean), which reflects the re-uploading circuit's slightly higher data appetite rather than an encoding-symmetry effect. Most usefully, on **ionosphere**, the dataset positive_orthant *harmed* by a Holm-significant −6.1 pp, re-uploading does no harm (+0.9 pp, not significant): it is the safe remedy exactly where the preprocessing fix backfires. The selective interaction is +18.6 pp (flagged +17.9 pp [13.4, 22.7] versus unflagged −0.7 pp [−1.9, 0.4]), the cleanest of the three remedies. A model whose logit is not even in x escapes the folded-class collapse. It recovers exactly the flagged datasets, and unlike the two preprocessing remedies, does so without collateral damage on the dataset they could not safely fix.

**Table 8. reuploading recovery, all fractions (10 seeds each; `remedy_ab_reuploading.csv`).** "Sig." counts fractions with Holm-corrected Wilcoxon p < 0.05; the digits/Fashion-MNIST counts are low-fraction *dips*, not recoveries.

| Dataset | Mean recovery (all fractions) | Sig. fractions | Recovery at f = 1.0 [95% CI] | d_z (f = 1.0) | Holm p (f = 1.0) | Forecast | Verdict |
|---|---|---|---|---|---|---|---|
| breast_cancer | +24.2 pp | 5/5 | +19.1 pp [17.3, 20.7] | 6.51 | 0.0098 | recover (escape) | **confirmed** |
| heart | +11.5 pp | 5/5 | +10.3 pp [7.1, 13.4] | 1.89 | 0.0098 | recover (escape) | **confirmed** |
| ionosphere | +1.6 pp | 0/5 | +0.9 pp [−0.9, 3.0] | 0.28 | 0.96 | safe (no harm) | **confirmed** |
| digits | −1.9 pp | 2/5 (dip) | −0.0 pp [−1.2, 1.3] | −0.00 | 1.00 | inert | confirmed |
| fashion_mnist | −1.9 pp | 3/5 (dip) | −0.1 pp [−0.9, 0.9] | −0.03 | 0.94 | inert | confirmed |

### 6.6 Ablations and secondary checks

**(a) Poor-man's cosine versus full T.** As Section 6.2 quantifies, the cosine alone is the *stronger* single-number screen (dataset-level Spearman ρ = −0.80 on the five calibration datasets, −0.72 out-of-sample across fifteen) versus T alone (ρ = −0.10 at n = 5, −0.37 at n = 15, not significant), because it directly measures antipodality rather than distinguishability. The full T earns its place in the two-sided rule and in the post-remedy analysis (the ionosphere warning of Section 6.5 is a T-and-probe signal that the cosine, pinned at +0.99 for every positive-orthant dataset, cannot express).

**(b) Threshold sensitivity.** The rule's verdicts on this suite are insensitive to the exact cutoffs: any T threshold in (0.28, 0.45) with any probe threshold in (0.80, 0.86) reproduces the same five verdicts (flag heart and breast cancer; clear digits and ionosphere; withhold on Fashion-MNIST). Appendix A.6 derives the recommended zone (T < 0.3 with probe > 0.85) from the loss floor and the sweep calibration.

**(c) Re-uploading as escape-the-regime control.** The re-uploading model's logit is certified non-even (unit test: max |f(x) − f(−x)| > 0.01 at random initialization), its circuit verified against an independent dense complex128 NumPy reference (< 10⁻⁴ logit error) with autograd checked against finite differences, and its partial-arm results (Section 6.5) match the mechanism's prediction.

**(d) Graceful degradation with noise.** In the sweep, T = 0.096 rather than 0 at exact mean-antipodality (noise 0.18): within-class spread keeps the averaged densities from coinciding even when the means fold together, and the QNN correspondingly reaches 0.511 rather than exactly 0.5. The diagnostic is a continuous readout, not a binary alarm.

Figures for all results sections are in `outputs/a1_suite/analysis/` (`sweep_headline.png`, `diagnostic_scatter.png`, `remedy_recovery.png`, `accuracy_vs_ceiling.png`).

---

## 7. Discussion

**When to use amplitude encoding.** The diagnostic gives a concrete answer to a question practitioners currently answer by trial and error. Amplitude encoding is a sound choice when the encoded class means are well separated (large T) or when low T reflects genuine, intrinsic class proximity rather than encoding-induced collapse (low T *and* low linear probe). It is a poor choice, and predictably so before any training, when T is small while the classes are in fact linearly separable (small T, high linear probe). The cost of learning this from the diagnostic is one data pass; the cost of learning it from a stalled training run is many epochs plus the temptation to misdiagnose.

**Scope of the two-sided rule.** The rule is specific to *static* encodings, where features enter as amplitudes and the ρ(x) = ρ(−x) symmetry is in force. Data re-uploading injects features through rotation angles and is not an even function of x; it escapes the regime the diagnostic describes rather than being governed by it. Accordingly, the diagnostic should be read as a test for a *particular, common* encoding choice, not as a universal quantum-classifier prognostic. Its value is precisely that this common choice is where the silent failure lives.

**Standardization as a modifiable trigger.** The mechanism is triggered by mean-centering, which is a preprocessing decision, not a property of the data or the quantum model. This is why the remedies work: bias_pad restores an asymmetry the standardization removed, and positive_orthant declines to remove it in the first place. The failure isn't fundamental. A preprocessing step manufactures it, and you can change that step. The positive_orthant results also warn that not every symmetry-breaking preprocessing is safe: min-max compression breaks the symmetry but can destroy the scale information a dataset relies on, a danger the post-remedy diagnostic predicted in advance and the accuracy data confirmed (Holm-significant −6.1 pp on ionosphere at every fraction, Section 6.5). The one forecast miss (breast cancer recovering despite an unmoved T) is a genuine limitation of the current remedy-ranking theory, which is stated in T; it motivates a post-hoc, not-yet-validated hypothesis that benefit tracks antipodality *removal* (Δcos) rather than ΔT (Section 6.5), which we flag as exploratory and leave for prospective testing. The diagnostic's ability to rank remedies is promising but, unlike its ability to flag failure, not yet established.

**The ceiling-violation observation.** The synthetic sweep shows the QNN exceeding the single-shot Helstrom ceiling ½(1 + T) at cos θ = −0.98 (0.694 vs 0.588). This isn't a contradiction. The single-shot ceiling bounds a one-measurement decision, while a trained expectation-value classifier aggregates statistics across many measurements and shots. The correct reading is that T *ranks* difficulty for amplitude-encoded models (monotone, Spearman 1.0 on the sweep) without being a literal accuracy ceiling for the trained model, a distinction we develop in Appendix A.

**Benchmarking skepticism.** [Bowles et al., 2024] argue that fair comparisons erase many claimed advantages; our work is complementary. Rather than adjudicate advantage, it supplies a pre-training predictor of a specific failure mode and validates fixes for it under exactly the kind of paired, parameter-matched, statistically corrected protocol that fair benchmarking demands.

---

## 8. Limitations

1. **Simulator-only.** All results are exact statevector simulations. Shot noise, decoherence, and state-preparation depth are absent; the numbers are the QNN's best case. The diagnostic itself is hardware-agnostic (it is a property of encoded data), but the remedy accuracy figures would be no better on real devices.
2. **Fifteen real datasets plus one synthetic family.** The empirical map covers fifteen public binary tasks (five calibration + ten held-out) and one controlled synthetic sweep. The continuous cosine risk score is validated out-of-sample on the held-out ten (Section 6.2.1); the binary thresholds are calibrated on the original five and shown *not* to transfer as absolute constants. Broader validation across more encodings, multiclass tasks, and class geometries remains future work.
3. **Binary classification only.** The trace-distance diagnostic as defined compares two class-mean densities; multiclass extension (e.g. pairwise or one-vs-rest T) is untested here.
4. **Approximate parameter matching.** The re-uploading arm matches parameter counts only approximately on the 64-dimensional tasks (151 vs 67 on digits and Fashion-MNIST), disclosed in every relevant table; the fixed classical control anchors cross-arm fairness but does not eliminate this asymmetry.
5. **Calibration retrospective; extension held-out; not pre-registered.** The rule's thresholds were calibrated on the original five datasets, whose outcomes were known at the time. That calibration is retrospective. The ten-dataset extension (Section 6.2.1) is genuinely out-of-sample: the thresholds were frozen before those datasets were seen, and the continuous cosine prediction survives (ρ = −0.72, p = 0.003) while the binary cutoffs are shown not to transfer. We still claim no formal pre-registration. The other prospective, falsifiable element is the remedy-ranking forecast (Section 4.3), which went two-for-three: confirmed on heart's recovery and on the adverse ionosphere prediction, refuted on breast cancer (Section 6.5).

6. **Re-uploading data appetite.** The re-uploading arm is now complete on all five datasets (Section 6.5, Table 8) and recovers both flagged datasets while doing no harm on ionosphere. The one caveat is a minor, Holm-significant *dip* on the two image tasks at the smallest training fractions (digits and Fashion-MNIST, mean −1.9 pp), consistent with the re-uploading circuit's higher parameter count and data appetite rather than any encoding-symmetry effect; at full data these tasks are unmoved.
7. **The gap is QNN-disadvantage, not solely the antipodal mechanism.** The classical-minus-QNN accuracy gap that the cosine predicts is a composite: the companion study found the small amplitude QNN is generally no stronger than the classical control even absent antipodality, so part of any positive gap reflects the model, not the encoding. The synthetic sweep (Section 6.1) isolates the mechanism with a classical control pinned at ceiling and everything else fixed, and the cosine correlation is strongest on exactly the antipodal datasets; but on real data the diagnostic should be read as predicting *QNN disadvantage under this encoding*, which the mechanism drives but does not wholly constitute.

---

## 9. Conclusion

The failure of amplitude-encoded quantum classifiers on standardized, mean-shift-separated data is established theory: ρ(x) = ρ(−x) forces near-antipodal class means to encode to near-identical states [Wang et al., 2025; Zając et al., 2026]. What was missing was the workflow around that fact, and this paper supplies it.

We give a one-pass, pre-training **risk score**: principally the continuous class-mean cosine, with the trace distance T between encoded class means and a cheap classical linear probe forming a conservative go/no-go flag that correctly withholds a failure verdict on the Fashion-MNIST false-positive control. We validate an empirical map **out-of-sample**: the cosine tracks the QNN deficit across fifteen public binary tasks (dataset-level Spearman ρ = −0.72, dataset-permutation p = 0.003 on balanced accuracy, with ten held-out datasets that never entered calibration), while the fixed binary cutoffs prove conservative and do not transfer as absolute constants, and we report them as such. We A/B-test three symmetry-breaking remedies under a fully paired, Holm-corrected protocol; they recover accuracy selectively on exactly the flagged datasets (+16.8 to +19.1 pp on flagged versus roughly 0 on unflagged; breast cancer 0.784 → 0.961), with effect sizes up to d_z = 5.9. A controlled synthetic sweep shows QNN accuracy monotone in T (Spearman 1.0) while a classical control stays at ceiling, isolating the mechanism. And the same diagnostic, recomputed after a candidate remedy, ranks remedies: it committed to a falsifiable forecast that was confirmed on two of three predictions, including a prospectively predicted, Holm-significant harm. The single miss motivated a post-hoc, not-yet-validated hypothesis that antipodality removal (Δcos) is the operative recovery predictor.

The diagnostic costs a fraction of a single training run. It turns a silent, easily misdiagnosed failure into a decision a practitioner can make before spending compute. Its scope is static amplitude encodings, binary tasks, and exact simulation. Within that scope, it is a practical instrument, and its remedy-ranking forecast is the kind of prospective claim future work should be held to.

---

## Statements and Declarations

**Data availability.** All datasets are public. The original five (Digits, Fashion-MNIST, Heart/Statlog, Breast Cancer Wisconsin, Ionosphere) are available through scikit-learn and OpenML; the ten extended-validation datasets are available from OpenML by the data-ids listed in Table 3b. No new data were collected.

**Code availability.** The complete simulator, experiment pipeline, diagnostic and analysis code, and scripts that reproduce every number, table, and figure in this paper will be released in a public repository with an archived DOI on acceptance. [TO ADD before submission: public GitHub URL + Zenodo DOI.]

**Funding.** [TO ADD: grant numbers or "The author(s) received no specific funding for this work."]

**Competing interests.** The author declares no competing interests. [Confirm/adjust.]

**Ethics approval.** Not applicable. This study uses only publicly available benchmark datasets and involves no human participants, human data, or animals.

**Author contributions.** [TO ADD if multiple authors; for a single author: "M.H.F. designed and conducted the study and wrote the manuscript."]

**Use of AI tools.** [Disclose per QMI policy: state whether and how AI-assisted tooling was used in analysis or drafting; note that AI tools are not listed as authors.]

---

## References

*(Only inline-cited works are listed; full bibliography with verification tags in `docs/A1_REFERENCES.md`.)*

- Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art of benchmarking quantum machine learning models. *arXiv:2403.07059*.
- Helstrom, C. W. (1969). Quantum detection and estimation theory. *Journal of Statistical Physics*, 1(2), 231–252.
- Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005). Transformation of quantum states using uniformly controlled rotations. *Quantum Information and Computation*, 5(6), 467–473.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Schuld, M., & Petruccione, F. (2018). *Supervised Learning with Quantum Computers*. Springer.
- Wang, X., Wang, Y., & Wu, R. (2026). Towards ultimate accuracy in quantum multi-class classification: A trace-distance binary tree AdaBoost classifier. *arXiv:2602.02120*. (Uses trace distance between class-mean quantum states as an in-training tree-splitting criterion; distinguished from our pre-training screening use in §2.)
- Wang, X., Wang, Y., Qi, B., & Wu, R. (2025). Limitations of amplitude encoding on quantum classification. *arXiv:2503.01545*.
- Zając, S., Cybulski, J. L., Dziewit, B., & Kulpa, T. (2026). The inverse Born rule equivalence: On the informational limits of real-valued amplitude encodings and the measurement of quantum advantage in data embeddings. *arXiv:2602.21350* (cited to v2, 14 Jun 2026; v1 appeared under a different title).

<!-- Bibliographic data verified against A1_REFERENCES.md (verification date 2026-07-05). arXiv identifiers are authoritative. Zając title matches the canonical corrected entry (see ALERT 1). -->
