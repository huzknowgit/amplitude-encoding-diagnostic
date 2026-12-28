# A Pre-Training Diagnostic for Amplitude-Encoding Failure in Quantum Classifiers, with Evaluated Symmetry-Breaking Remedies

*Author: Muhammad Huzaifa Farooq*
*Affiliation: Independent Researcher*
*Corresponding author: huzaifa.farook@gmail.com*
*Keywords: quantum machine learning; amplitude encoding; variational quantum classifier; data re-uploading; encoding diagnostics; symmetry breaking*
*Simulator-only study.*

<!-- REVISION v2 (2026-11). Restructured in response to reader feedback (Dr. Maliha Ahmed, MIT, 2026-10-25):
     (1) separate prior work from this paper's contributions, (2) plainer language, (3) fewer, more descriptive
     sections, (4) make the story "known → missing → question → finding → significance → limits" easy to follow.
     No new results. Every number is carried over unchanged from DISSERTATION_A1.md (v1). -->

---

## Abstract

**What is known.** Amplitude encoding is a popular way to load classical data into a quantum classifier. It has a built-in blind spot: a data point x and its mirror image −x are encoded as the same quantum state. Recent theory shows that when preprocessing places the two class averages on opposite sides of the origin, which routine standardization (z-scoring) often does, the two classes become nearly indistinguishable once encoded, and the classifier fails.

**What is missing.** That theory explains *why* the failure happens. It does not give a practitioner a way to tell, *before* training, whether their own dataset will fail; it does not test fixes with rigorous statistics; and it does not say which fix to choose.

**What we did.** We propose a cheap pre-training risk score, computed in one pass over the data, and test it on fifteen public datasets, ten of which were held out from its design. We also test three fixes under a paired, multiple-comparison-corrected protocol, on the five calibration datasets only, and use a controlled synthetic experiment to isolate the cause.

**What we found.** (1) The main risk score, the cosine between the two class averages, predicts how much worse the quantum classifier does than a matched classical one across all fifteen datasets (Spearman ρ = −0.72, permutation p = 0.003). This pooled association includes the five calibration datasets; restricted to the ten held-out datasets it points the same way but is not significant at the 0.05 level (ρ = −0.64, p = 0.055). A simpler yes/no version of the rule fired only once on the ten held-out datasets, correctly, but missed seven larger failures; on held-out data the continuous score points in the same direction, though the evidence there is suggestive rather than conclusive, while the fixed cutoffs do not transfer. (2) On the five calibration datasets, all three fixes recover both flagged datasets substantially (for example, bias_pad raises breast cancer from 0.784 to 0.961; effect sizes up to d_z = 6.5), but recovery is incomplete and not free of harm: bias_pad and re-uploading still trail their classical controls on the flagged datasets at full data (95% bootstrap CIs exclude zero; Table 11), positive_orthant is consistent with parity there but significantly harms ionosphere, and re-uploading shows small-data dips on the two image datasets. No fix arm was run on the ten held-out datasets. (3) In the synthetic experiment, quantum accuracy rises in lockstep with the encoded class separation (Spearman 1.0) while the classical control stays at or above 0.994. (4) Before the breast-cancer and ionosphere positive_orthant runs, we committed a forecast for each: the breast-cancer forecast was refuted and the ionosphere forecast (hedged as "may hurt") was borne out. Results for bias_pad and for heart under positive_orthant already existed, so the forecast is exploratory rather than confirmatory; the limits of the post-hoc explanation are reported.

**Why it matters.** A failure that is usually discovered only after a long, stalled training run, and is easy to blame on the wrong cause, can instead be caught from one pass over the data before committing to quantum training, and then mitigated, though not always completely or without side effects. All results are exact simulations, verified to ~10⁻⁷.

---

## 1. Introduction

### 1.1 What is already known

**Quantum classifiers often lose fair comparisons.** Many published claims that a quantum model beats a classical one do not survive careful re-testing, in which both models receive the same inputs, parameter budgets, optimizers and preprocessing [Bowles et al., 2024]. A companion study in this repository found the same thing at small scale (~50–70 parameters). A small amplitude-encoded quantum neural network (QNN) never significantly beat a matched classical network on five public tasks, and was significantly *worse* on the two standardized tabular tasks, by 13.5–39.0 percentage points [companion dissertation, `docs/DISSERTATION.md`]. That study ruled out the usual suspect (the model being hard to train) and pointed to a structural cause instead.

**The structural cause is understood.** Amplitude encoding stores a data vector directly as the amplitudes of a quantum state. Its appeal is compactness: 2ⁿ numbers fit on n qubits. Its cost is a symmetry: x and −x produce the same state, so the model cannot tell them apart. If standardization places the two class averages near opposite poles, the two classes encode to nearly the same state, and no measurement can separate them well. [Wang et al., 2025] and [Zając et al., 2026] prove this and show it imposes a hard limit on how well the encoded classes can be distinguished. We take their theory as given and do not re-derive it.

### 1.2 What is missing

The theory says *why* the failure happens. A practitioner still lacks four things:

- **A test to run before training the quantum model.** Today the failure is usually discovered after many epochs of a loss curve that refuses to fall, and it is easily misread as a training or tuning problem.
- **Evidence the test works on real data,** including datasets the test was not designed on.
- **Fixes tested with proper statistics,** rather than single runs.
- **A way to choose between fixes** before trying each one.

### 1.3 What this paper investigates

We organize the paper around four questions. Each Results subsection answers one.

| | Question | Answered in |
|---|---|---|
| **Q1** | When everything else is held fixed, does amplitude-QNN accuracy really track the encoded class separation? | §4.1 |
| **Q2** | Does a cheap, pre-training score predict which real datasets will fail, including datasets it never saw? | §4.2 |
| **Q3** | On the calibration datasets, do symmetry-breaking fixes recover the flagged datasets, what happens elsewhere, and do they close the classical gap? | §4.3 |
| **Q4** | Can the same score, recomputed after a fix, predict *which* fix will work? | §4.4 |

### 1.4 What is prior work and what is new

To make the boundary explicit:

| Prior work (we build on it; not our contribution) | This paper (our contribution) |
|---|---|
| The x ↔ −x symmetry of amplitude encoding [Schuld and Petruccione, 2018] | A one-pass, **pre-training risk score** for that failure (§3.1) |
| Proof that opposite class averages cause failure, and that standardization triggers it [Wang et al., 2025; Zając et al., 2026] | A **two-sided decision rule** that avoids a false alarm the naive rule raises (§3.2) |
| Trace distance as a measure of how distinguishable two states are [Helstrom, 1969] | **Validation on fifteen datasets**, ten held out, with an honest account of what is supported and what is not (§4.2) |
| Trace distance used *inside* a training algorithm [Wang et al., 2026] | Use of the same quantity *before* training, as a screen decoupled from any model (§3.1) |
| Data re-uploading as an alternative circuit design [Pérez-Salinas et al., 2020] | **Paired, corrected A/B tests of three fixes**, one of them re-uploading (§3.3, §4.3) |
| Encoding-level diagnostics that give one score per encoding [Zając et al., 2026] | A **dataset-level** score that differs across datasets under the same encoding (§2.3) |
| — | A **controlled synthetic experiment** isolating the mechanism (§4.1) |
| — | A **forecast of fix outcomes** for the breast-cancer and ionosphere positive_orthant runs, committed before they ran—one refuted, one hedged and borne out (§3.4, §4.4) |

We claim no pre-registration. Results on the original five datasets are confirmatory, because their outcomes were known from the companion study; the three fixes were tested only on those five calibration datasets. The ten held-out datasets are the genuinely out-of-sample validation; the remedy forecast is exploratory, with only the breast-cancer and ionosphere positive_orthant entries committed before their runs.

---

## 2. Background

*Everything in this section is prior work. We summarize only what the rest of the paper needs. The extended review, with verified bibliography, is `docs/A1_RELATED_WORK.md` and `docs/A1_REFERENCES.md` (Appendix B).*

### 2.1 Amplitude encoding and its blind spot

Amplitude encoding stores a normalized vector x ∈ ℝ^(2ⁿ) as the n-qubit state |x⟩ = Σᵢ xᵢ|i⟩ [Schuld and Petruccione, 2018; Möttönen et al., 2005]. The corresponding density matrix is ρ(x) = |x⟩⟨x| / ‖x‖². Flipping the sign of x changes only a global phase, which is physically unobservable, so ρ(x) = ρ(−x). Any classifier that reads the state through measurements inherits this blindness: its output satisfies f(x) = f(−x).

### 2.2 Why this causes failure

[Wang et al., 2025] and [Zając et al., 2026] analyze what the symmetry means for classification. Standardization subtracts the mean from each feature. When two classes differ mainly by a shift in their averages, subtracting the overall mean tends to leave the two class averages pointing in opposite directions. Because the encoding cannot tell opposite directions apart, the averaged encoded states of the two classes, ρ̄₀ and ρ̄₁, end up nearly identical. The best achievable single-measurement accuracy is then limited by their *trace distance* T(ρ̄₀, ρ̄₁) = ½‖ρ̄₀ − ρ̄₁‖₁, a standard measure of how distinguishable two quantum states are [Helstrom, 1969]. Wang et al. identify standardization specifically as the trigger. The formal single-shot ceiling ½(1 + T), and the reason trained classifiers can exceed it, are covered in **Appendix A** (`docs/A1_APPENDIX_THEORY.md`).

Zając et al. also characterize exactly what such a model can learn (their Theorem 4.1): an amplitude-encoded circuit with a fixed measurement computes a quadratic function of the input. This matters here because it means a cheap classical model restricted to quadratic features, which we call the *even-quadratic probe*, draws from the same family of functions as the quantum circuit, and so estimates the best the circuit can do without running it. The companion study confirms the probe reproduces the QNN's accuracy ceiling to within ~3 pp.

### 2.3 Other diagnostics, and how ours differs

[Zając et al., 2026] propose *encoding diagnostics* too, so we state the difference precisely. Their phase complexity C[Φ] and mode-wise mutual information I[Φ] are properties of the **encoding alone**: once you choose amplitude encoding, each has one fixed value. Our scores are properties of the **encoding applied to a particular dataset**, so they vary from dataset to dataset. A single number per encoding cannot explain why the same model, with the same encoding, fails badly on heart disease and breast cancer data but nearly ties on Fashion-MNIST (§3.2). Answering "which of *my* datasets will this encoding sink?" needs a dataset-level quantity. The two kinds of diagnostic are complementary.

The trace distance between class-average states has also been used *inside* a training algorithm, to choose splits in a quantum boosting classifier [Wang et al., 2026]. We compute the same quantity *before* training, independently of any model, as a go/no-go screen. The novelty is the workflow, not the quantity.

### 2.4 Escaping the symmetry altogether

Data re-uploading [Pérez-Salinas et al., 2020] feeds features into the circuit as rotation angles instead of amplitudes. The resulting model is not forced to treat x and −x alike, so it is not subject to the failure at all. We use it as one of our three fixes.

---

## 3. Methods

*Everything in this section is this paper's contribution, except where a citation says otherwise.*

### 3.1 The pre-training risk score

We take the training data {(xᵢ, yᵢ)}, yᵢ ∈ {0, 1}, and apply the same preprocessing the models use. The exact order matters for the cosine.

**Exact preprocessing order.** (i) Select the two classes; drop identifier columns and one-hot encode categorical features where applicable. (ii) Make the fixed 75/25 stratified split (seed 2027; Fashion-MNIST caps each class at 1,600 before the split). (iii) Scale features: for the tabular datasets (heart, breast cancer, ionosphere, and all ten OpenML datasets), fit a StandardScaler on the full training split and apply it to train and test; for digits, divide pixel values by 16; for Fashion-MNIST, divide pixels by 255 and bilinear-resize to 8×8. The two image datasets are **not** standardized. (iv) Right-pad with zeros to the next power of two (d = 4–256 here; Tables 3 and 4 show the encoded dimensions). (v) Apply the arm-specific variant: bias_pad appends a constant 1.0 feature after scaling; positive_orthant replaces the tabular StandardScaler with a train-fit min–max map into [0.05, 1], and for the image datasets applies the same map after the fixed pixel scaling/resize above. (vi) Normalize each sample to unit L2 norm, x̃ᵢ = xᵢ / ‖xᵢ‖. All diagnostics below are computed on these normalized training vectors.

**(a) Class-mean cosine (the primary score).** With μ_c = (1/|Cᶜ|) Σ_{i ∈ Cᶜ} x̃ᵢ the average of the *amplitude-normalized* class-c training vectors, the score is

    cos = (μ₀ᵀ μ₁) / (‖μ₀‖ ‖μ₁‖).

This is the cosine between the two averaged amplitude vectors, after per-sample normalization, not between the pre-normalization feature means. For z-scored tabular data the pre-normalization class means are exactly antiparallel by construction (n₀μ₀ + n₁μ₁ = 0), so their cosine would be −1 for every dataset. Per-sample L2 normalization changes each row by a different norm before averaging, which is why the observed standardized-dataset values vary (−0.984 heart, −0.959 breast cancer, −0.843 ionosphere, and −0.996 to −0.413 on the held-out sets). The image datasets are not standardized and their pixel vectors are non-negative, so their class-mean cosines are strongly positive (+0.899 digits, +0.982 Fashion-MNIST). A value near −1 means the averages point in opposite directions: the geometry the encoding cannot see. The score needs only two averages and one dot product, and can be computed in a spreadsheet.

**(b) Trace distance T between the encoded class averages.** For each class c we average its encoded states' density matrices,

    ρ̄_c = (1/|Cᶜ|) Σ_{i ∈ Cᶜ} |x̃ᵢ⟩⟨x̃ᵢ| ,   |x̃ᵢ⟩ = x̃ᵢ / ‖x̃ᵢ‖ ,

and compute

    T = ½ ‖ρ̄₀ − ρ̄₁‖₁ = ½ Σₖ |λₖ| ,

where λₖ are the eigenvalues of ρ̄₀ − ρ̄₁. T runs from 0 (the averaged encoded classes are identical) to 1 (perfectly distinguishable).

**(c) Classical probes.** The 5-fold cross-validated accuracy of an ordinary logistic regression on the encoded features (the *linear probe*), and of a logistic regression on quadratic features x̃ x̃ᵀ (the *even-quadratic probe*, §2.2).

**Cost.** Two averaged d×d matrices and one eigendecomposition (d = 4–256 across the fifteen datasets; d ≤ 64 except Musk, padded from 166 features to 256). This takes a fraction of a second, far less than a single training epoch, and involves no circuit, no gradient and no trained model.

### 3.2 The decision rule, and why it must be two-sided

A small T can mean two different things: (i) the encoding has folded two genuinely separable classes together, or (ii) the classes were close to begin with. T alone cannot tell these apart. Table 1 shows why that matters.

**Table 1. Baseline scores on the five calibration datasets** (`outputs/final_suite/diagnostic_table.csv`). linCV = linear-probe accuracy; evenQ = even-quadratic-probe accuracy.

| Dataset | T | cos | linCV | evenQ |
|---|---|---|---|---|
| heart | 0.255 | −0.984 | 0.866 | 0.643 |
| breast_cancer | 0.276 | −0.959 | 0.967 | 0.768 |
| fashion_mnist | 0.193 | +0.982 | 0.787 | 0.799 |
| digits | 0.451 | +0.899 | 0.977 | 0.977 |
| ionosphere | 0.564 | −0.843 | 0.852 | 0.901 |

Fashion-MNIST has the **lowest** T (0.193), yet the QNN nearly ties the classical model there (companion study: within 1.3 pp, never significant). A rule of "small T means failure" would wrongly flag it. What separates Fashion-MNIST from heart and breast cancer is the linear probe. On Fashion-MNIST the probe is also low (0.787): the classes are hard to separate for any model, so the encoding is not taking anything away. On heart and breast cancer the probe is high (0.866, 0.967) while T is small: the classes *are* separable, and the encoding has folded them together. That combination is the warning sign.

> **Decision rule.** **NO-GO** for amplitude encoding if **T is small** *and* **the linear probe is high**. Small T with a *low* probe is **GO with caution** on these five calibration datasets, but held-out data show this pattern can still accompany a sizable deficit (§4.2), and no fix was tested there. In all cases, treat the cosine as a **tentative ranking** and confirm by comparing against a classical baseline before choosing or fixing an encoding.

On the five calibration datasets the rule flags heart and breast cancer, clears digits and ionosphere, and correctly declines to flag Fashion-MNIST. The cutoffs (T < 0.3, probe > 0.85) were tuned on these five, so this agreement is calibration, not validation. §4.2 tests them on ten new datasets, where the cutoffs do not transfer.

### 3.3 Three fixes

Each fix targets the same symmetry in a different way.

1. **bias_pad.** Append a constant feature equal to 1.0 after standardization. Every point now has a positive value in that coordinate, so no two encoded points can be opposites. This is the minimal fix: it discards no information. Cost: it adds one qubit when the feature count is already a power of two (digits and Fashion-MNIST: 6 → 7 qubits); on the tabular datasets the extra feature fits into existing padding.

2. **positive_orthant.** Replace standardization with min-max scaling into [0.05, 1]. All coordinates become positive, so again no two points can be opposites. This removes the trigger itself (the mean-centering identified by Wang et al.). Cost: no extra qubit, but min-max scaling compresses scale information, and Zając et al. argue that restricting to positive values impoverishes the encoding in a different way. We therefore expect it to help where opposite averages were the main problem and possibly to hurt elsewhere.

3. **reuploading.** Replace amplitude encoding with a data re-uploading circuit [Pérez-Salinas et al., 2020] that feeds features in as rotation angles, wₛ · x[idx] + bₛ, cycling through features over L = max(⌈d / 2n⌉, 3) layers (4Ln + n + 1 parameters). It escapes the symmetry rather than patching it. A unit test confirms its output is not symmetric (max |f(x) − f(−x)| ≠ 0). Its parameter count is close to the baseline on the tabular tasks (heart 53 vs 45; breast cancer 66 vs 56; ionosphere 79 vs 67) but larger on the 64-dimensional tasks (151 vs 67), which we disclose in every table.

**Scope and fairness anchor.** The three fixes are evaluated only on the five calibration datasets (two flagged); no fix arm was run on the ten held-out datasets. The classical control is the same architecture and training protocol in every arm. For bias_pad and positive_orthant it receives the same preprocessed, amplitude-normalized inputs as the QNN in that arm and is retrained on the same training subsets, so preprocessing changes affect both models together. For re-uploading, the QNN consumes the scaled, padded features as rotation angles while the classical control uses the baseline amplitude-normalized inputs, and the classical network is parameter-matched to the *baseline* amplitude QNN, not to the larger re-uploading circuit. Matching is also approximate for bias_pad on digits and Fashion-MNIST, where one appended feature pads 64 to 128 dimensions and raises the classical parameter count from 67 to 131 (QNN 78). Section 4.3 therefore reports both recovery and post-fix QNN − classical gaps.

### 3.4 Forecasting which fix will work

Because the score is computed from encoded data, it can be recomputed on *fixed* data before training anything (Table 2).

**Table 2. Scores before and after each fix.** Source files: `diagnostic_table_bias_pad.csv` and `diagnostic_table_positive_orthant.csv`.

| Dataset | T baseline | T bias_pad | T positive_orthant | cos baseline | cos bias_pad | cos positive_orthant |
|---|---|---|---|---|---|---|
| heart | 0.255 | 0.393 | 0.366 | −0.984 | −0.226 | +0.918 |
| breast_cancer | 0.276 | 0.427 | 0.262 | −0.959 | −0.668 | +0.965 |
| ionosphere | 0.564 | 0.622 | 0.223 | −0.843 | −0.214 | +0.992 |
| digits | 0.451 | 0.437 | 0.396 | +0.899 | +0.906 | +0.927 |
| fashion_mnist | 0.193 | 0.189 | 0.180 | +0.982 | +0.983 | +0.984 |

bias_pad raises T on the three datasets with negative cosines and leaves the image datasets unchanged. positive_orthant is uneven: it raises heart's T to 0.366, barely moves breast cancer's (0.276 → 0.262), and *lowers* ionosphere's (0.564 → 0.223), with ionosphere's linear probe also falling (0.852 → 0.745; breast cancer's falls 0.967 → 0.854). In that draft, the forecast read:

> **Forecast.** positive_orthant will recover heart, will *not* recover breast cancer, and may *hurt* ionosphere. bias_pad will recover all flagged datasets.

The forecast was committed in the public repository ([github.com/huzknowgit/amplitude-encoding-diagnostic](https://github.com/huzknowgit/amplitude-encoding-diagnostic)) as [`9f53b94`](https://github.com/huzknowgit/amplitude-encoding-diagnostic/commit/9f53b946ac0e6cfc2295a91debffd9c744b5060e) (5 July 2026, 00:47 −04:00); that commit contains only `docs/DISSERTATION_A1.md`, where the positive_orthant accuracy tables were still marked `RESULTS-PENDING`. The remedy-arm artifacts were committed in [`7410307`](https://github.com/huzknowgit/amplitude-encoding-diagnostic/commit/7410307096110e1a9dcd72b52db755954c690756) (6 July 2026). The timing matters. The run logs committed in `7410307` (local timestamps consistent with the commit's −04:00 offset) show that the bias_pad runs for all five datasets and the positive_orthant runs for heart and digits had finished before the commit; the committed draft already included a bias_pad accuracy preview and stated that it confirmed that half of the forecast. The positive_orthant runs for breast cancer (5 July 01:02–01:05) and ionosphere (01:05–01:08) began after the commit. The positive_orthant run on Fashion-MNIST was already in progress at commit time, but no separate forecast was made for it. Thus only the breast cancer and ionosphere positive_orthant forecasts were genuinely prospective: the first was refuted and the second (hedged as "may hurt") was borne out. Results for bias_pad and for heart under positive_orthant already existed. Section 4.4 reports the details.

### 3.5 Experimental setup

**Calibration datasets (5).** We reuse the companion study's datasets and pipeline unchanged, so baseline numbers are directly comparable.

**Table 3. Calibration datasets.**

| Dataset | Classes | Raw features | Encoded dim | Qubits (baseline) | Qubits (bias_pad) |
|---|---|---|---|---|---|
| Digits 3-vs-8 | 3 / 8 | 64 | 64 | 6 | 7 |
| Fashion-MNIST | Pullover / Coat | 784 → 64 | 64 | 6 | 7 |
| Heart (Statlog) | absent / present | 13 | 16 | 4 | 4 |
| Breast Cancer Wisconsin | malignant / benign | 30 | 32 | 5 | 5 |
| Ionosphere | bad / good | 34 | 64 | 6 | 6 |

75/25 stratified split, seed 2027; Fashion-MNIST capped at 1,600 per class.

**Held-out datasets (10).** Ten further public binary datasets from OpenML, processed through the identical pipeline (categorical features one-hot encoded, identifier columns dropped). None of them influenced the design of the score or its cutoffs.

**Table 4. Held-out datasets.**

| Dataset | OpenML id | Raw → encoded features | Qubits | Class balance |
|---|---|---|---|---|
| Sonar (mines/rocks) | 40 | 60 → 64 | 6 | 111/97 |
| Pima diabetes | 37 | 8 → 8 | 3 | 500/268 |
| Banknote authentication | 1462 | 4 → 4 | 2 | 762/610 |
| QSAR biodegradation | 1494 | 41 → 64 | 6 | 699/356 |
| Blood transfusion | 1464 | 4 → 4 | 2 | 570/178 |
| Climate-model crashes | 40994 | 18 → 32 | 5 | 46/494 |
| Spambase | 44 | 57 → 64 | 6 | 2788/1813 |
| German credit (Statlog) | 31 | 20 → 61 (1-hot) → 64 | 6 | 300/700 |
| Musk (v2) | 1116 | 166 → 256 | 8 | 1017/5581 |
| Parkinsons | 1488 | 22 → 32 | 5 | 48/147 |

Several are imbalanced, so for these we report **balanced accuracy** (the average of the per-class accuracies).

**Simulation and fairness.** All QNN runs use an exact statevector simulator, cross-checked against an independent NumPy implementation to ~10⁻⁷ (companion study, Appendix C); the re-uploading circuit is checked the same way. Both models use the same training subsets (fixed by fraction and seed), the same optimizer (Adam, learning rate 0.03, batch 16, 80 epochs) and the same seeds. In the baseline, bias_pad and positive_orthant arms both models receive the same preprocessed, amplitude-normalized inputs; in the re-uploading arm the QNN receives the scaled, padded pre-normalization vectors as rotation angles while the classical control retains the baseline amplitude-normalized inputs. The classical architecture is identical across arms and parameter-matched to the baseline amplitude QNN; matching to the larger re-uploading circuit (and to bias_pad on the image datasets, where padding doubles the input dimension) is approximate.

**Runs.** Each dataset is trained at five training-set sizes ("fractions") × 10 seeds. The baseline arm is the companion study's 500-run suite (`outputs/final_suite`). The three fix arms are run only on the five calibration datasets. Each fix reruns both models under the same protocol: for bias_pad and positive_orthant the classical control is retrained on that arm's preprocessed inputs; for re-uploading it is the unchanged baseline control, because its inputs are unchanged.

**Statistics.** For each (dataset, fraction) we compare paired runs with a paired t-test and a Wilcoxon signed-rank test, correct for testing five fractions per dataset with the Holm method, and report 10,000-sample bootstrap 95% confidence intervals and the effect size Cohen's d_z. Runs can be paired across arms because each training subset is fixed by (seed, fraction). Correlations between the score and the outcome are tested by permuting whole datasets, because the score has one value per dataset; treating the five fractions of a dataset as independent points would overstate the evidence. Before settling on the two-sided rule we examined three candidate screens (T alone, the cosine, and the even-quadratic probe), which we disclose so the reported correlations can be read in that light.

---

## 4. Results

### 4.1 Q1: In isolation, does QNN accuracy track encoded class separation?

**Answer: yes, exactly.** We generated two synthetic classes in 16 dimensions (4 qubits) with a controlled angle between their averages, within-class noise 0.18, and **no standardization**. Only the angle, and therefore T, changes. We trained the QNN and the classical control for 10 seeds × 80 epochs at each angle.

**Table 5. Synthetic experiment, mean test accuracy over 10 seeds.**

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

The classical model stays at or above 0.994 throughout: the task is easy, and it is unaffected by the symmetry. The QNN rises steadily from 0.511 at opposite averages to 1.000 at right angles; its ranking matches T perfectly (Spearman 1.0). Two details:

- T is 0.096, not 0, at exactly opposite averages, because within-class noise keeps the averaged states from coinciding. The score degrades smoothly rather than switching off.
- At cos θ = −0.98 the QNN (0.694) beats the single-shot ceiling ½(1 + T) = 0.588. This is expected: a trained classifier averages over many measurements and is not bound by a one-measurement limit (Appendix A). T *ranks* difficulty; it is not a literal accuracy cap.

![Figure 1](../outputs/a1_suite/analysis/sweep_headline.png)

*Figure 1. Synthetic class-alignment experiment (Table 5). Left axis: mean held-out test accuracy over 10 seeds for the classical control (blue) and the amplitude QNN (red), and the single-shot bound ½(1 + T) (purple; an accuracy, plotted on the accuracy axis); shaded bands are ±1 standard deviation over seeds. Right axis: the class-mean trace distance T (green, dashed). The classical model stays at or above 0.994 throughout, while the QNN rises with T.*

### 4.2 Q2: Does the score predict failure on real data, including data it never saw?

**Answer: Suggestively: the direction holds on held-out data, but the evidence is not conclusive; the fixed yes/no cutoffs do not transfer.**

**Calibration datasets.** On the five original datasets the decision rule's verdicts match what the companion study measured. On the two flagged datasets the QNN was significantly worse at every training size (heart −13.5 to −22.6 pp; breast cancer −20.9 to −39.0 pp; all Holm-corrected p ≤ 0.01, |d_z| ≥ 1.4). On the cleared datasets and on Fashion-MNIST, nothing significantly favoured the classical model, and on ionosphere the QNN had the higher ROC AUC (0.932 vs 0.886). The cosine ranks the five datasets' gaps in the predicted direction (Spearman ρ = −0.80), and the permutation test gives p = 0.13 (the smallest attainable two-sided p at n = 5 is 1/60 ≈ 0.017). We treat this as consistent with the mechanism, not as proof, which is why we added held-out data. T alone does not track the gap even directionally (ρ = −0.10), because Fashion-MNIST breaks the ranking; this is the reason the rule is two-sided.

**All fifteen datasets.** Across the five calibration and ten held-out datasets, the cosine predicts the classical-minus-QNN gap (positive when the QNN is worse) at ρ = −0.64 (permutation p = 0.013) on raw accuracy, and at **ρ = −0.72 (p = 0.0034)** on balanced accuracy (`balanced_accuracy_correlation.json`). That pooled correlation includes the five calibration datasets from the companion study and is an overall fit, not by itself an out-of-sample test. **Restricted to the ten held-out datasets**, the balanced-accuracy association is ρ = −0.64 (permutation p = 0.055, n = 10; stored as `held_out_10` in the same JSON): same direction, but not significant at the 0.05 level. The most opposite-average datasets (climate-model crashes cos = −0.99, heart −0.98, breast cancer −0.96, diabetes −0.94) tend to carry the largest QNN deficits; the aligned-average datasets (Fashion-MNIST +0.98, digits +0.90) show none. On balanced accuracy the relation is not monotone: banknote (cos = −0.87, +27.2 pp) exceeds both breast cancer (+23.0 pp) and heart (+14.8 pp), while musk (cos = −0.93, +10.0 pp) has a smaller deficit than blood transfusion (cos = −0.41, +14.6 pp). On the same fifteen datasets T alone is weaker than the cosine: ρ = −0.54 (p = 0.041) for the balanced-accuracy gap and ρ = −0.37 (p = 0.17) for raw accuracy; on the ten held-out datasets alone, T gives ρ = −0.59 (p = 0.079) on balanced accuracy. Excluding the two unstandardized image datasets (digits and Fashion-MNIST) leaves the pooled cosine association essentially unchanged: ρ = −0.66 (permutation p = 0.017, n = 13; `excluding_images_13` in the JSON), so it is not driven by them. Two probe-based alternatives do not reproduce this ranking on the ten held-out datasets: the even-quadratic probe (§2.2), whose function family matches the amplitude circuit, has ρ = −0.05 (permutation p = 0.89), and the linear-minus-even-quadratic probe difference has ρ = +0.02 (p = 0.97; both stored under `held_out_10` in the JSON). Among these candidate predictors, the cosine has the only non-negligible held-out association, although at n = 10 it remains suggestive. Figure 2 plots the cosine relationship.

![Figure 2](../outputs/a1_expanded/extended_validation_scatter.png)

*Figure 2. The class-mean cosine against the classical-minus-QNN balanced-accuracy gap at full data, for the five calibration datasets (circles) and the ten held-out datasets (squares). Dataset-level Spearman ρ = −0.72, dataset-permutation p = 0.003 (n = 15, calibration plus held-out); restricted to the ten held-out datasets, ρ = −0.64, p = 0.055. Reproduced by `scripts/plot_extended_validation.py`.*

**The fixed cutoffs on held-out data.** Applying the unchanged cutoffs (NO-GO if T < 0.3 and probe > 0.85) to the ten held-out datasets gives one NO-GO (banknote), which is correct (+27.2 pp balanced-accuracy gap). On the other nine datasets the rule returns GO; seven of those have deficits above 5 pp and fail for two different reasons:

- **Four miss the T cutoff** (climate crashes, musk, spambase, QSAR). The cutoff does not transfer simply because T's distribution depends on dataset geometry, class balance and dimensionality. Dimension alone is not the explanation: climate crashes (18 features padded to 32) and breast cancer (30 features padded to 32) have the same encoded dimension, yet breast cancer has T = 0.276 and is flagged while climate crashes has T = 0.338 and is missed. Musk is padded to 256 dimensions, a regime absent from the five calibration datasets.
- **Three miss the probe cutoff** (diabetes, blood transfusion, German credit). Their probes (0.76, 0.78, 0.74) fall below 0.85, so the rule reads them as hard data rather than encoding failure, even though a deficit is present.

The continuous cosine is negative for all nine silent datasets (range −0.99 to −0.41) and is directionally associated with the gap across the held-out set, but it does not cleanly separate the seven larger-deficit misses: three are close to −1 (climate crashes −0.99, diabetes −0.94, musk −0.93), while the other four are more moderate (blood transfusion −0.41, QSAR −0.59, spambase −0.68, German credit −0.79). The practical recommendation is therefore to **use the cosine as a tentative ranking** (more negative suggests a larger expected deficit), then **confirm it by comparing against a classical baseline** on the target task before choosing or fixing an encoding. The yes/no rule produced one correct NO-GO on held-out data (banknote); one firing is too little to estimate its precision, and any cutoff must be recalibrated for each setting. Sonar (+2.8 pp) and Parkinsons (+0.7 pp) also receive GO, missing both the T cutoff and the probe cutoff; their deficits are small.

**Table 6. Held-out results** (balanced-accuracy gap at full data; Δbal > 0 means the QNN is worse). Reproduced by `scripts/balanced_accuracy_validation.py`.

| Dataset | cos | T | linP | Δbal (pp) | Fixed-cutoff rule |
|---|---|---|---|---|---|
| climate_crashes | −0.99 | 0.34 | 0.92 | +32.2 | GO (T above cutoff) |
| banknote | −0.87 | 0.29 | 0.97 | +27.2 | **NO-GO** ✓ |
| diabetes | −0.94 | 0.17 | 0.76 | +21.2 | GO (low probe) |
| blood_transfusion | −0.41 | 0.08 | 0.78 | +14.6 | GO (low probe) |
| musk | −0.93 | 0.39 | 0.93 | +10.0 | GO (T above cutoff) |
| credit_g | −0.79 | 0.28 | 0.74 | +9.9 | GO (low probe) |
| spambase | −0.68 | 0.53 | 0.93 | +8.1 | GO (T above cutoff) |
| qsar_biodeg | −0.59 | 0.43 | 0.86 | +5.3 | GO (T above cutoff) |
| sonar | −0.72 | 0.44 | 0.76 | +2.8 | GO (T above cutoff; low probe) |
| parkinsons | −0.60 | 0.34 | 0.83 | +0.7 | GO (T above cutoff; low probe) |

### 4.3 Q3: Do the fixes recover the flagged datasets, what happens elsewhere, and do they close the gap?

**Answer: on the five calibration datasets, all three fixes recover both flagged datasets, but not cleanly and not always to parity.** positive_orthant significantly harms ionosphere, re-uploading has small-data dips on the two image datasets, and bias_pad and re-uploading still trail their classical controls on the flagged datasets at full data (95% bootstrap CIs exclude zero; Table 11), while positive_orthant's flagged gaps are consistent with parity (point estimates +0.2 and −0.8 pp). No fix arm was run on the ten held-out datasets. Recovery is the paired difference (fixed QNN − baseline QNN) in raw test accuracy per (dataset, fraction, seed). Table 7 summarizes all three fixes, Figure 3 shows them side by side, Table 11 reports the post-fix gaps, and the full per-fix tables follow.

![Figure 3](../outputs/a1_suite/analysis/remedy_recovery.png)

*Figure 3. Recovery (fixed QNN − baseline QNN, raw accuracy, percentage points) for each fix and dataset, averaged over the five training fractions; the bars are the "Mean recovery" columns of Tables 8–10. Whiskers are percentile bootstrap 95% intervals for the fraction-averaged mean itself, computed by resampling seeds within each fraction (10,000 replicates) and averaging the resampled fraction means; they are not averages of per-fraction interval endpoints. Hatched bars mark the datasets the score flags (breast cancer, heart). All three fixes recover both flagged datasets on the five calibration datasets; positive_orthant harms ionosphere and re-uploading dips on the image datasets at small data.*

**Table 7. Summary of recovery at full data (fraction 1.0), percentage points of raw accuracy.**

| Dataset | Flagged? | bias_pad | positive_orthant | reuploading |
|---|---|---|---|---|
| breast_cancer | yes | **+17.7** | **+19.5** | **+19.1** |
| heart | yes | **+12.2** | **+14.4** | **+10.3** |
| ionosphere | no | +1.0 | **−3.5** (harm) | +0.9 |
| digits | no | −0.1 | −0.4 | −0.0 |
| fashion_mnist | no (control) | +0.5 | −0.4 | −0.1 |

Bold = Holm-corrected p < 0.05.

**Recovery is not catch-up.** Table 11 reports the full-data quantum-minus-classical balanced-accuracy gap for the baseline and each fix (negative means the QNN is still worse), with percentile bootstrap 95% CIs across the ten seeds on the single fixed test split. The baseline gaps on breast cancer and heart are −23.0 pp [−24.6, −21.5] and −14.8 pp [−16.6, −12.8]. bias_pad shrinks them to −2.9 pp [−4.3, −1.6] and −4.5 pp [−8.1, −1.1]; re-uploading to −1.9 pp [−2.9, −1.1] and −5.5 pp [−8.5, −2.5]. Those intervals exclude zero on both flagged datasets, so large recovery does not mean parity. positive_orthant's gaps are +0.2 pp [−0.7, +1.0] (breast cancer) and −0.8 pp [−2.5, +0.8] (heart), consistent with parity. These intervals reflect seed variation on one fixed test split, not resampling of test examples; an interval including zero is consistent with parity but does not establish equivalence. Its ionosphere gap also drops to −5.6 pp [−7.4, −3.9] from +0.6 pp [−0.6, +1.7]. The gap values and CIs are in `postfix_gaps.csv`, produced by `scripts/postfix_gaps.py` from the committed per-sample logits.

**bias_pad.** Breast cancer rises from 0.784 to 0.961 and heart from 0.607 to 0.729; ionosphere (0.910 → 0.920), digits (0.990 → 0.989) and Fashion-MNIST (0.800 → 0.805) are unmoved. Averaged over conditions, recovery is **+16.8 pp on flagged datasets** (95% CI [12.8, 20.9]) versus **+0.4 pp on unflagged** ([0.0, 0.8]), a difference of +16.4 pp (`selective_recovery_summary.csv`; flagged = baseline cosine < −0.9).

**Table 8. bias_pad, all fractions** (`remedy_ab_bias_pad.csv`). "Sig." = fractions with Holm-corrected Wilcoxon p < 0.05.

| Dataset | Mean recovery (all fractions) | Sig. | Recovery at f = 1.0 [95% CI] | d_z | Holm p |
|---|---|---|---|---|---|
| breast_cancer | +22.7 pp | 5/5 | +17.7 pp [15.6, 19.9] | 4.82 | 0.0098 |
| heart | +10.9 pp | 3/5 | +12.2 pp [8.8, 15.4] | 2.12 | 0.0098 |
| ionosphere | +1.1 pp | 0/5 | +1.0 pp [−0.8, 3.0] | 0.31 | 1.00 |
| digits | −0.2 pp | 0/5 | −0.1 pp [−1.3, 0.9] | −0.06 | 1.00 |
| fashion_mnist | +0.2 pp | 0/5 | +0.5 pp [−0.2, 1.3] | 0.42 | 1.00 |

**positive_orthant.** It recovers both flagged datasets strongly but significantly **harms ionosphere** at every training size (−6.1 pp on average). Removing standardization breaks the symmetry but also discards scale information ionosphere relies on.

**Table 9. positive_orthant, all fractions** (`remedy_ab_positive_orthant.csv`).

| Dataset | Mean recovery (all fractions) | Sig. | Recovery at f = 1.0 [95% CI] | d_z | Holm p |
|---|---|---|---|---|---|
| heart | +14.7 pp | 5/5 | +14.4 pp [12.1, 16.9] | 3.47 | 0.0098 |
| breast_cancer | +23.4 pp | 5/5 | +19.5 pp [17.6, 21.5] | 5.91 | 0.0098 |
| ionosphere | −6.1 pp | 5/5 (harm) | −3.5 pp [−5.0, −2.0] | −1.42 | 0.031 |
| digits | −0.2 pp | 0/5 | −0.4 pp [−1.6, 0.7] | −0.23 | 1.00 |
| fashion_mnist | 0.0 pp | 0/5 | −0.4 pp [−1.3, 0.5] | −0.28 | 1.00 |

**reuploading.** It recovers both flagged datasets, with the largest breast-cancer effect size of any fix (d_z = 6.51), and does no harm on ionosphere, the dataset positive_orthant damaged. Flagged recovery is +17.9 pp ([13.4, 22.7]) versus −0.7 pp unflagged ([−1.9, 0.4]), a difference of +18.6 pp. A significant blemish is a small dip on the two image datasets at the smallest training sizes (−1.9 pp on average), consistent with the larger re-uploading circuit needing more data; at full data these datasets are unmoved. At full data the residual gaps on the flagged datasets are nevertheless −1.9 pp [−2.9, −1.1] (breast cancer) and −5.5 pp [−8.5, −2.5] (heart), so it too recovers without reaching parity.

**Table 10. reuploading, all fractions** (`remedy_ab_reuploading.csv`). For digits and Fashion-MNIST the significant fractions are small-data *dips*, not recoveries.

| Dataset | Mean recovery (all fractions) | Sig. | Recovery at f = 1.0 [95% CI] | d_z | Holm p |
|---|---|---|---|---|---|
| breast_cancer | +24.2 pp | 5/5 | +19.1 pp [17.3, 20.7] | 6.51 | 0.0098 |
| heart | +11.5 pp | 5/5 | +10.3 pp [7.1, 13.4] | 1.89 | 0.0098 |
| ionosphere | +1.6 pp | 0/5 | +0.9 pp [−0.9, 3.0] | 0.28 | 0.96 |
| digits | −1.9 pp | 2/5 (dip) | −0.0 pp [−1.2, 1.3] | −0.00 | 1.00 |
| fashion_mnist | −1.9 pp | 3/5 (dip) | −0.1 pp [−0.9, 0.9] | −0.03 | 0.94 |

**Table 11. Post-fix gap at full data (fraction 1.0): QNN minus classical, balanced accuracy, percentage points** (negative means the QNN is still worse; brackets are percentile bootstrap 95% CIs across the ten seeds on one fixed test split; computed from the committed `predictions.csv` per-sample logits by `scripts/postfix_gaps.py`; source `postfix_gaps.csv`).

| Dataset | Arm | Gap (pp) | 95% CI (pp) |
|---|---|---|---|
| breast_cancer | baseline | −23.0 | [−24.6, −21.5] |
| breast_cancer | bias_pad | −2.9 | [−4.3, −1.6] |
| breast_cancer | positive_orthant | +0.2 | [−0.7, +1.0] |
| breast_cancer | reuploading | −1.9 | [−2.9, −1.1] |
| heart | baseline | −14.8 | [−16.6, −12.8] |
| heart | bias_pad | −4.5 | [−8.1, −1.1] |
| heart | positive_orthant | −0.8 | [−2.5, +0.8] |
| heart | reuploading | −5.5 | [−8.5, −2.5] |
| ionosphere | baseline | +0.6 | [−0.6, +1.7] |
| ionosphere | bias_pad | +1.6 | [−0.2, +3.5] |
| ionosphere | positive_orthant | −5.6 | [−7.4, −3.9] |
| ionosphere | reuploading | +1.5 | [+0.1, +2.9] |
| digits | baseline | +0.1 | [−0.9, +1.0] |
| digits | bias_pad | −0.0 | [−0.9, +0.7] |
| digits | positive_orthant | −0.3 | [−1.3, +0.5] |
| digits | reuploading | +0.1 | [−0.9, +0.9] |
| fashion_mnist | baseline | −0.0 | [−0.9, +0.8] |
| fashion_mnist | bias_pad | −0.1 | [−1.0, +1.0] |
| fashion_mnist | positive_orthant | −0.5 | [−1.2, +0.2] |
| fashion_mnist | reuploading | −0.1 | [−0.8, +0.8] |

An interval excluding zero is read as a remaining gap (or benefit); an interval including zero is consistent with parity, not evidence of equivalence. No fix was evaluated on the ten held-out datasets; these gaps therefore describe the five calibration tasks only.

### 4.4 Q4: Can the score predict which fix will work?

**Answer: exploratory. Only two forecast entries were prospective: the breast-cancer forecast was refuted and the hedged ionosphere forecast was borne out. Results for bias_pad and for heart under positive_orthant already existed.**

Table 12 compares the §3.4 forecast (committed in the public repository as [`9f53b94`](https://github.com/huzknowgit/amplitude-encoding-diagnostic/commit/9f53b946ac0e6cfc2295a91debffd9c744b5060e), 5 July 2026) with the observed outcomes and the timing of the corresponding runs.

**Table 12. Forecast (§3.4) versus observed outcome.**

| Forecast (§3.4) | Timing | Outcome | Verdict |
|---|---|---|---|
| bias_pad recovers all flagged datasets | result existed before commit | heart +12.2 pp, breast cancer +17.7 pp | confirmed (not prospective) |
| positive_orthant recovers heart | result existed before commit | +14.4 pp | confirmed (not prospective) |
| positive_orthant may hurt ionosphere | committed before run | −6.1 pp on average, significant at all five sizes | **borne out** (prospective, hedged) |
| positive_orthant does *not* recover breast cancer | committed before run | +19.5 pp | **refuted** (prospective) |

Only the breast-cancer and ionosphere entries were written before their runs; the other two were committed after those results already existed.

**The ionosphere harm was the one prospective success, but it was hedged.** Predicting that a fix will *damage* a dataset from a preprocessing calculation alone is a harder test than predicting benefit, and the ionosphere forecast was committed before its run; however, it said "may hurt", and one such success does not validate the rule. The damage appeared as forecast.

**The miss is informative, but it does not validate a cosine rule.** positive_orthant recovered breast cancer even though its T barely changed (0.276 → 0.262). What *did* change was the cosine, from −0.959 to +0.965: the opposite-average geometry was removed even though the encoded classes stayed close. It is tempting to infer that the change in cosine, not the change in T, predicts whether a fix will help. We do not draw that conclusion: the idea was formed after seeing the one case that broke the forecast, and the arm data contradict a simple cosine rule. positive_orthant makes the cosine strongly positive on every dataset (+0.918 to +0.992; Table 2), including ionosphere (+0.992), where it significantly harms accuracy. The cosine therefore cannot distinguish the breast-cancer recovery from the ionosphere harm. On ionosphere, positive_orthant also lowered both T (0.564 → 0.223) and the linear probe (0.852 → 0.745); we record this as a single observation, not a rule, because the same fix lowered both on breast cancer (T 0.276 → 0.262, probe 0.967 → 0.854) yet recovered it by +19.5 pp. The post-hoc cosine hypothesis remains unvalidated; the prospective record here consists of one refuted forecast and one hedged forecast that was borne out.

### 4.5 Robustness checks

- **Cosine versus T.** The cosine is the stronger single score on every set examined: ρ = −0.80 on the five calibration datasets, −0.72 pooled across fifteen, and −0.64 on the ten held-out datasets (p = 0.055). T is weaker in each comparison: ρ = −0.10 on five; pooled across fifteen, −0.54 on balanced accuracy (p = 0.041) but −0.37 on raw accuracy (p = 0.17); and −0.59 on the ten held-out datasets (p = 0.079). The cosine measures the opposite-average geometry directly. T and the linear probe remain complementary: on ionosphere both fell under positive_orthant (T 0.564 → 0.223, probe 0.852 → 0.745) while the cosine rose to +0.992, but this is a single observation, not a rule (§4.4).
- **Cutoff sensitivity.** On the five calibration datasets, any T cutoff in (0.28, 0.45) combined with any probe cutoff in (0.80, 0.86) gives the same five verdicts. Appendix A.6 derives the recommended zone.
- **Re-uploading checks.** Its output is confirmed non-symmetric (max |f(x) − f(−x)| > 0.01 at initialization), its circuit matches an independent NumPy reference to < 10⁻⁴, and its gradients match finite differences.

Two supplementary plots, T against the gap and QNN accuracy against the single-shot bound, are in `outputs/a1_suite/analysis/` (`diagnostic_scatter.png`, `accuracy_vs_ceiling.png`). Both plot one point per (dataset, fraction), so their annotated statistics are condition-level, not the dataset-level tests reported above.

---

## 5. Discussion: why this matters

**A data-only screen before quantum training, not a diagnosis after it.** Without the score, a practitioner learns that amplitude encoding is wrong for their data by watching a training run stall, and may well blame the optimizer or the circuit depth. With it, they get a directional warning from one pass over the data before committing to quantum training. Practical guidance:

- **Cosine near −1 and classes separable classically:** treat this as a tentative warning that amplitude encoding will fail; confirm by comparing against a classical baseline before choosing or fixing an encoding.
- **Low T but the classes are also hard classically:** do not conclude that changing the encoding cannot help. On held-out data this pattern accompanied sizable deficits (diabetes +21.2 pp, blood transfusion +14.6 pp; §4.2), and no fix was tested there. Confirm against a classical baseline.
- **Large T or aligned averages:** not a safe all-clear. Four held-out datasets with T above the cutoff still had deficits above 5 pp (climate crashes +32.2 pp at T = 0.34, musk +10.0 pp at T = 0.39, spambase +8.1 pp at T = 0.53, QSAR +5.3 pp at T = 0.43; Table 6), and aligned averages were harmless only on the two calibration image datasets. Confirm against a classical baseline.

**The failure is caused by a preprocessing choice, so it can be mitigated.** Standardization creates the opposite-average geometry; it is not a property of the data or of quantum models in general. That is why the fixes help. But not every fix is safe, and even positive_orthant, whose flagged gaps are consistent with parity, damaged ionosphere; the forecast committed before the ionosphere run had named it as a possible harm ("may hurt"), while re-uploading dipped at small data on the two image tasks. All fix conclusions are limited to the five calibration datasets on which they were tested.

**Which fix to use.** On these five datasets, no single fix dominates. bias_pad is the cheapest and safest preprocessing option: at full data it helped both flagged datasets without significant harm anywhere, and both flagged gaps remain negative with CIs excluding zero. Its fraction-averaged recovery is the smallest of the three (16.8 pp averaged over the flagged datasets), although at full data it beats re-uploading on heart (+12.2 vs +10.3 pp) while trailing it on breast cancer (+17.7 vs +19.1 pp). positive_orthant gives the largest full-data and fraction-averaged recovery on the flagged datasets (breast cancer +19.5 pp, heart +14.4 pp; 19.1 pp averaged over fractions), but it is the only fix with significant harm at full data (ionosphere), and it should be validated against a classical baseline on the target task rather than screened by post-fix diagnostics alone. Re-uploading matches positive_orthant on breast cancer (largest d_z, 6.51), avoids harm on ionosphere, but is weakest on heart (+10.3 pp, lowest d_z 1.89), needs a larger circuit, and has significant small-data dips on the two image datasets.

**Relation to benchmarking concerns.** [Bowles et al., 2024] show that fair comparisons erase many claimed quantum advantages. This work is complementary: rather than arguing about advantage, it predicts one specific, common failure before it happens and evaluates fixes under the kind of fair, paired protocol those authors call for.

**Scope.** The score applies to *static* amplitude encodings, where the x ↔ −x symmetry holds. It is a test for one common design choice, not a general forecast of quantum-classifier performance. Its value is that this common choice is where a silent failure lives.

---

## 6. Limitations

1. **Simulation only.** All results are exact simulations, without hardware noise; they are the QNN's best case. The score itself is a property of the data and does not depend on hardware.
2. **Fifteen datasets and one synthetic family.** The continuous score is tested on ten held-out datasets, where the balanced-accuracy association is ρ = −0.64 (permutation p = 0.055) and therefore suggestive rather than significant at the 0.05 level; the pooled fifteen-dataset correlation includes the five calibration datasets. The yes/no cutoffs were tuned on five and do not transfer as fixed constants. More encodings, task types and geometries remain untested.
3. **Two-class tasks only.** Extending T to more than two classes (for example, pairwise) is untested.
4. **Approximate parameter matching.** The re-uploading QNN has more parameters than the classical control on the 64-dimensional datasets (151 vs 67); bias_pad on digits and Fashion-MNIST pads 64 to 128 dimensions, giving the classical control 131 parameters versus 78 for the QNN. Both are disclosed in §3.3 and §3.5.
5. **Calibration was retrospective; there was no pre-registration.** The cutoffs were tuned on datasets whose outcomes were known. The ten held-out datasets are the out-of-sample validation. The remedy forecast is exploratory: only the breast-cancer and ionosphere positive_orthant entries were committed before their runs; one was refuted and the other was hedged ("may hurt") and borne out. Results for bias_pad and for heart under positive_orthant already existed at commit time.
6. **Fixes were tested on the five calibration datasets only.** No fix arm was run on the ten held-out datasets, so the recovery and residual-gap results in §4.3 do not establish how the fixes transfer elsewhere.
7. **Re-uploading's data needs.** A small, significant dip on the image datasets at the smallest training sizes (−1.9 pp), absent at full data.
8. **Recovery is incomplete and the gap is not only the symmetry.** At full data, bias_pad and re-uploading still trail the classical control on both flagged datasets (95% CIs exclude zero), while positive_orthant's flagged gaps are consistent with parity (Table 11). The classical-minus-QNN gap the cosine predicts includes general QNN weakness: the companion study found the small QNN no stronger than the classical model even without opposite averages. The synthetic experiment isolates the mechanism, but on real data the score predicts *QNN disadvantage under this encoding*, which the mechanism drives but does not wholly explain.

---

## 7. Conclusion

It is established theory that amplitude-encoded classifiers fail when standardization places the class averages opposite each other [Wang et al., 2025; Zając et al., 2026]. This paper supplies the practical workflow around that fact. A one-pass score, chiefly the class-mean cosine, predicts the QNN's deficit across fifteen datasets (ρ = −0.72, p = 0.003); restricted to the ten held-out datasets the association is in the same direction but not significant at 0.05 (ρ = −0.64, p = 0.055), while the fixed yes/no cutoffs do not transfer and are reported as such. On the five calibration datasets, all three fixes recover both flagged datasets (breast cancer 0.784 → 0.961; effect sizes up to d_z = 6.5), but recovery is incomplete: bias_pad and re-uploading still trail the classical control on the flagged datasets at full data, positive_orthant harms ionosphere, re-uploading dips at small data on the image tasks, and no fix was tested on the held-out datasets. A controlled experiment isolates the mechanism. A forecast from the recomputed diagnostics was committed before two of the positive_orthant runs: it was refuted for breast cancer and, though hedged as "may hurt", borne out for ionosphere. Results for bias_pad and for heart under positive_orthant already existed. The miss does not establish the post-hoc cosine hypothesis, and one hedged prospective success makes the forecast exploratory rather than confirmatory.

The score costs a fraction of one training run and turns a silent, easily misdiagnosed failure into a data-only screen before quantum training. Its scope is static amplitude encodings, two-class tasks and exact simulation.

---

## Statements and Declarations

**Data availability.** All datasets are public. The five calibration datasets are available through scikit-learn and OpenML; the ten held-out datasets are on OpenML under the ids in Table 4. No new data were collected.

**Code availability.** The v1.0.0 archive at DOI [10.5281/zenodo.22323357](https://doi.org/10.5281/zenodo.22323357) contains an earlier snapshot of the code, tables and figures; it predates `scripts/postfix_gaps.py` and the updated correlation JSON. The current code and all cited artifacts, including `scripts/postfix_gaps.py`, `outputs/a1_suite/analysis/postfix_gaps.csv`, and `outputs/a1_expanded/balanced_accuracy_correlation.json`, together with the full Git history (including the forecast commit `9f53b94` and the remedy artifacts in `7410307`) are publicly available at [github.com/huzknowgit/amplitude-encoding-diagnostic](https://github.com/huzknowgit/amplitude-encoding-diagnostic).

**Funding.** The author received no specific funding for this work.

**Competing interests.** The author declares no competing interests.

**Ethics approval.** Not applicable. Only public benchmark datasets are used; no human participants, human data or animals.

**Author contributions.** M.H.F. designed and conducted the study and wrote the manuscript.

**Acknowledgements.** The author thanks Dr. Maliha Ahmed (MIT) for feedback on the presentation of an earlier draft.

**Use of AI tools.** Drafting, editing, and coding assistance was provided by Claude Code (Anthropic). All experiments, statistics, and claims were verified against committed artifacts by the author, who takes full responsibility. AI tools are not listed as authors.

---

## References

*(Only works cited in the text; full bibliography with verification notes in `docs/A1_REFERENCES.md`.)*

- Bowles, J., Ahmed, S., & Schuld, M. (2024). Better than classical? The subtle art of benchmarking quantum machine learning models. *arXiv:2403.07059*.
- Helstrom, C. W. (1969). Quantum detection and estimation theory. *Journal of Statistical Physics*, 1(2), 231–252.
- Möttönen, M., Vartiainen, J. J., Bergholm, V., & Salomaa, M. M. (2005). Transformation of quantum states using uniformly controlled rotations. *Quantum Information and Computation*, 5(6), 467–473.
- Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Schuld, M., & Petruccione, F. (2018). *Supervised Learning with Quantum Computers*. Springer.
- Wang, X., Wang, Y., & Wu, R. (2026). Towards ultimate accuracy in quantum multi-class classification: A trace-distance binary tree AdaBoost classifier. *arXiv:2602.02120*.
- Wang, X., Wang, Y., Qi, B., & Wu, R. (2025). Limitations of amplitude encoding on quantum classification. *arXiv:2503.01545*.
- Zając, S., Cybulski, J. L., Dziewit, B., & Kulpa, T. (2026). The inverse Born rule equivalence: On the informational limits of real-valued amplitude encodings and the measurement of quantum advantage in data embeddings. *arXiv:2602.21350* (cited to v2, 14 Jun 2026).
