# The encoding is the hypothesis class: a group-indexed diagnostic that predicts which datasets fail under which quantum data embedding

*A2 manuscript draft, targeting npj Quantum Information. Results section rewritten
2026-08-15 against the completed Phase 4 runs. Every quantitative claim is traceable to a
committed artifact under `outputs/`; references resolve against `A2_REFERENCES.md`.*

**Draft status.** All sections are written from measured results, including a four-cell hardware
run at n = 30 for the simulated arms (§5.5). Two conclusions drawn at n = 12 were overturned by
the scale test and are withdrawn in §5.2; one pre-registered prediction failed and is reported
in §5.3.

---

## Abstract

How classical data enters a quantum model fixes the model's hypothesis class, yet the
practitioner is given no way to tell, dataset in hand, whether a chosen embedding has
already discarded the structure a task needs. We formalize a data embedding as a choice
of invariance group: an encoding `E` sends inputs to states `rho_E(x)`, and every
operation downstream of state preparation is a function of `rho_E` alone, so whatever
group `G_E` leaves `rho_E` invariant caps the achievable accuracy at the best
`G_E`-invariant classifier — a ceiling no ansatz, equivariant or otherwise, can exceed.
We make this operational with a single pre-training instrument, the trace distance
between the class-mean encoded states, `T_E = (1/2) || rho_0(E) - rho_1(E) ||_1`, and a
matching ceiling probe. For amplitude encoding the instrument reduces *exactly* to the
companion study's diagnostic (`G = Z_2`), so its fifteen-dataset evidence is recovered
as a special case. The framework's content is that it is falsifiable by *reversal*: it
predicts which encoding wins on which dataset, not a uniform ranking. We confirm this
three ways on a suite of 30 datasets. First, a cross-encoding dissociation: the
diagnostic predicts the amplitude-encoding gap (ρ = −0.71) but not the re-uploading gap
(ρ = −0.35, n.s.). Second, a ceiling-difference instrument computed with no training
predicts the encoding-attributable gap (ρ = +0.786, p < 0.0001) and predicts the amplitude
gap significantly more strongly than the angle gap (difference +1.148, bootstrap
p < 1e-4) — though a pre-registered prediction that the angle correlation would be null
failed (ρ = −0.363, p = 0.049), which we report. Third, a pre-registered synthetic test in
which four of five predictions hold, including a built-in reversal where amplitude
encoding *wins*. The results survive finite shots and depolarizing noise and extend to
multiclass. One central negative result tempers the prescription: swapping encoding helps
on only 15 of 30 datasets, which is precisely why a *predictive* instrument, rather than a
blanket recommendation, is the useful contribution.

---

## 1. Introduction

A supervised quantum model that measures a fixed observable on a data-encoded state is a
kernel method, with the encoding fixing the feature map and hence the reproducing-kernel
Hilbert space [Schuld, 2021; Havlíček et al., 2019]. The encoding is therefore the
model's inductive bias, and a poor encoding cannot be repaired downstream. This is
widely acknowledged in the abstract. What is missing is anything a practitioner can run
*before training* to decide whether a specific embedding has collapsed a specific
dataset.

The companion study (A1) [Farooq, 2026] supplies exactly such a decision procedure, but
for one encoding only: real amplitude encoding obeys `rho(x) = rho(-x)`, so z-scored data with
antipodal class means collapse onto near-identical states and become unlearnable, and a
class-mean trace distance `T` (with a cheap cosine surrogate) flags it. Its quantities
are written in input-space terms and do not transfer to other encodings.

This paper's thesis is that A1's result is the `G = Z_2` instance of a general
principle: **an encoding is a choice of hypothesis class, characterized by the invariance
group it imposes, and the binding constraint on a quantum classifier lives at the
encoding layer.** The contribution is three-fold and, we stress, primarily empirical:

1. **A group-indexed instrument** (§3), defined on the encoded states so it transfers
   across encodings, whose invariance group is *recovered from data* rather than
   assumed, and which reduces to A1's diagnostic exactly for amplitude encoding.
2. **A per-encoding ceiling and a no-go** (§3.4): the achievable accuracy is bounded by
   the best `G_E`-invariant classifier, and ansatz-level equivariance — the subject of
   geometric QML [Larocca et al., 2022; Meyer et al., 2023; Nguyen et al., 2024] —
   cannot exceed it.
3. **Evidence that the instrument predicts which dataset fails under which encoding**
   (§5), both retrospectively on real data and in a pre-registered prospective test with
   a built-in reversal.

We are deliberate about what is *not* claimed. We do not claim quantum advantage; the
achievable class for amplitude encoding is classically simulable [Zając et al., 2026].
We do not claim a new trainability result; the failure we diagnose is a loss barrier,
not a barren plateau. The claim is narrower and, we think, more useful: a cheap,
falsifiable, pre-training test of encoding–dataset fit.

---

## 2. Background and related work

*(Condensed from `A2_RELATED_WORK.md`; see there for the full treatment.)*

**Encoding fixes the hypothesis class — known, not our claim.** For angle encoding the
accessible class is a truncated Fourier series set by the encoding Hamiltonian's spectrum
[Schuld, Sweke & Meyer, 2021]; for real amplitude encoding with a data-independent
unitary it collapses to classical quadratic forms [Zając et al., 2026, Thm 4.1]. These
characterize an encoding *in isolation*; neither says which datasets a given encoding
fails on, which is our object.

**Geometric and equivariant QML — same word, different layer.** That literature builds a
*known label symmetry* into the *ansatz* as a deliberate resource [Larocca et al., 2022;
Meyer et al., 2023; Nguyen et al., 2024]. We invert the framing: the encoding already
carries an invariance the practitioner did not choose and typically does not know is
there, and it *hurts* whenever it collides with the labels. §3.4 shows ansatz-level
equivariance cannot recover what the encoding discarded.

**Encoding-intrinsic diagnostics.** The closest instruments (phase complexity, mode-wise
mutual information [Zając et al., 2026]) are functions of the encoding alone and so
cannot be dataset-conditional; the observed failures are.

**Benchmarking skepticism.** Systematic studies find classical models generally win at
these scales and that removing entanglement often changes nothing [Bowles et al., 2024;
Gil-Fuster et al., 2024]. That work motivates *attribution* of failures without providing
it; our falsifiable signature (a failure must vanish when the group stops colliding, and
persist under ansatz changes that preserve the group) is one.

---

## 3. The group-indexed framework

*(Full detail and verification in `A2_PHASE3_FRAMEWORK.md`; code
`src/qnn_vs_classical/group_diagnostics.py`, tests `tests/test_group_diagnostics.py`.)*

### 3.1 The instrument

For an encoding `E : x -> rho_E(x)` and class-conditional distributions `P_0, P_1`,
define the class-mean states `rho_c(E) = E_{x~P_c}[rho_E(x)]` and

    T_E = (1/2) || rho_0(E) - rho_1(E) ||_1 .

### 3.2 Reduction to A1 (verified exact)

For amplitude encoding `rho_E(x) = psi psi^T` with `psi = x/||x||`, `rho_c` is the class
second-moment matrix and `T_E` *is* A1's `T`. Measured across all 30 datasets the two
agree to bitwise zero (`reduction_max_abs_error = 0.0`), so A1's fifteen-dataset evidence is
the `G = Z_2` case of this instrument, cited as such rather than repeated.

### 3.3 The group is recovered, not assumed

`T_E` is a functional of `rho_E` alone, so it is automatically invariant under any `g`
with `rho_E(g·x) = rho_E(x)`. Measured response of `T_E` to two group actions (max over
30 datasets): each encoding is invariant under its own group to ~1e-16, while the sign flip
`x -> -x` moves `T_angle` (max 0.419, median 0.166) but leaves `T_amplitude` *exactly*
unchanged — 0.0 on every dataset.
`G_amplitude = {+1,-1}`; `G_angle = (2π Z)^d` contains no reflection through the origin.
This is the behavioural dissociation of §5.1 shown structurally, with no training.

### 3.4 Per-encoding ceiling and the no-go

A model reading per-qubit `Z` expectations computes `<Z_q> = psi^T A_q psi`, linear in
`rho_E(x)`; the achievable class is the RKHS of `k(x,x') = <psi,psi'>^2` — for amplitude,
exactly Zając's Theorem 4.1 class. We fit that class (a quadratic-kernel SVM, `C` chosen
by CV on the training split, since a ceiling must be the *best* member of the class) and
find trained QNNs sit at or below their own encoding's ceiling across all 60 cells: 9 exceed
it by more than one accuracy point and the largest excess anywhere is 2.9 pp, consistent
with CV-versus-test noise rather than a structural breach. The multiclass extension (§5.5)
shows no exceedances at all.

**No-go (group-indexed decoder impossibility).** Everything downstream of state
preparation is a function of `rho_E(x)`. If `rho_E(g·x) = rho_E(x)` for `g in G_E`, then
any channel, POVM, multi-copy or adaptive protocol, plus classical post-processing,
satisfies `D(g·x) = D(x)`. Achievable accuracy is ceilinged by the best `G_E`-invariant
classifier; no ansatz — equivariant or otherwise — moves that ceiling. The practical
content is a prescription geometric QML does not supply: check the encoding's group
against the task *before* designing the ansatz.

---

## 4. Methods

**Encodings.** Amplitude (`log2 d` qubits, zero-padded and unit-normalized); angle
(`RY(x_j)` per feature, one qubit per feature); data re-uploading (features re-entered
between trainable layers, logit certified non-even by unit test). All share the same
RY/RZ-per-qubit + CNOT-ring variational ansatz where an encoding contrast is intended;
the re-uploading arm necessarily differs in ansatz and is labelled as such.

**Dimensionality.** Where a shared feature matrix is needed across encodings, features
are reduced by **uncentered** truncated SVD to 8 components. Uncentered is mandatory:
PCA's centering forces `n_0 μ_0 + n_1 μ_1 = 0`, making class means antipodal *by
construction* — A1's own mechanism reappearing as an artifact (cosine sd collapses
0.63 → 0.07). Uncentered SVD preserves the cosine (digits +0.899 → +0.900).

**Protocol.** Fully paired: same datasets, same fixed train/test split, 10 seeds, 80
epochs, Adam at 0.03, batch 16, 5 layers, a parameter-matched `ClassicalTinyNN` control
fitted separately per arm. Balanced accuracy is the primary outcome (A1 found raw
accuracy attenuates the signal on imbalanced sets). All correlations are **dataset-level**
Spearman with dataset-permutation p-values — never pooled over seeds, the
pseudo-replication trap A1 caught.

**Diagnostics.** `T_E`, the class-mean cosine (`G = Z_2` surrogate), and the ceiling
probe, all computed on the training split before any training.

**The suite.** Table 1 (`docs/tables/table1_datasets.md`, generated from
`outputs/a2_phase4/dissociation_merged.csv` by `scripts/make_figures.py`) lists all 30
datasets with their size, class-mean cosine, `probe_advantage`, and the gap under each
encoding. Every per-dataset number quoted in §5 can be read off it.

---

## 5. Results

All arms below use the shared SVD-8 feature matrix and the paired protocol of §4. The
dataset-level sample is n = 30 except where noted (§5.1 is n = 14; see the caveat there).

### 5.1 The diagnostic is encoding-specific (cross-encoding dissociation)

*(`A2_PHASE2_CROSSENCODING.md`; `outputs/a1_expanded/crossencoding_dissociation.*`, n = 14.)*

Against data re-uploading — an encoding not bound by `rho(x) = rho(-x)` — the class-mean
cosine tracks the amplitude-encoding gap at ρ = −0.710 (p = 0.006), the re-uploading gap at
only ρ = −0.354 (p = 0.218, n.s.), and the recovery at ρ = −0.666 (p = 0.012). The
significant / not-significant / significant pattern is a genuine dissociation here because
the cosine is an *amplitude-specific* quantity: it states that `G = Z_2` collides with the
labels, and it stops predicting when that collision is removed.

**Caveats, including one the scale test sharpened.** The recovery test is not independent of
the first; the load-bearing result is the re-uploading null. Re-uploading differs in ansatz as
well as encoding. `musk` is excluded for tractability. Most importantly, **this null rests on
n = 14, and a null at that size is consistent with a substantial true correlation** — the same
criticism the n = 30 angle arm below vindicates, where a comparable "null" at n = 12 turned
significant once more data arrived. The re-uploading arm could not be scaled (its per-sample
dense unitaries cost O(4^n) and were already intractable at 8 qubits), so this limitation
stands rather than being resolved.

### 5.2 Ansatz-controlled arm at scale: the encoding swap is not uniformly beneficial

*(`outputs/a2_angle/angle_vs_amplitude_svd8.csv`, n = 30.)* The angle arm shares the amplitude
ansatz exactly, so it isolates the data-loading step. Scaling it from 12 to 30 datasets
overturned two conclusions drawn at the smaller size. Both are reported here rather than
quietly carried over.

**The cosine does not fail at SVD-8; it was underpowered.** At n = 12 the cosine tracked the
amplitude gap at ρ = −0.364 (p = 0.245), and we described the instrument as broken by rank
truncation. At n = 30 it gives **ρ = −0.481 (p = 0.007)** against the amplitude gap, +0.425
(p = 0.019) against the angle gap, and −0.568 (p = 0.001) against recovery. The earlier
reading was a small-sample artifact and is withdrawn.

**The paired recovery claim weakens substantially.** At n = 12 the swap to angle encoding
looked like a reliable remedy (paired Wilcoxon p = 0.016, 9/12 datasets recovering). At n = 30
the mean gap still differs in the expected direction (amplitude 0.094 vs angle 0.056), but the
paired test is **not significant (Wilcoxon p = 0.164) and only 15/30 datasets recover**.
Changing the encoding is therefore *not* a general-purpose fix: on half the suite it helps, on
the other half it does not, and on some datasets — `madelon`, maximally antipodal at
cos = −0.991, is the sharpest case — the angle arm is markedly *worse*.

![Figure 2](figures/fig2_recovery.png)

**Figure 2.** Paired gaps under the two encodings, one row per dataset, sorted by the
amplitude gap. Each row's segment runs from the amplitude result (blue) to the angle result
(orange); a leftward move is a recovery. Fifteen of thirty rows recover, and `madelon`,
`steel_plates_fault`, and `hill_valley` move substantially the wrong way. Per-dataset values
are in Table 1.

We regard this as the most useful negative result in the paper. A blanket prescription
("prefer angle encoding") is not supported by 30 datasets. What is supported is a *conditional*
one, which is exactly what an instrument predicting the encoding-attributable gap provides.

### 5.3 The group-indexed ceiling predicts the encoding-attributable gap

*(`outputs/a2_phase3/`, `outputs/a2_phase4/dissociation_*`, n = 30;
`scripts/analyze_phase4_dissociation.py`, `scripts/correlation_difference_test.py`.)*

`probe_advantage = probe_cv_angle − probe_cv_amplitude` is computed from the training split
with no QNN training and no access to the held-out data. Against the trained outcomes at
n = 30:

| relation | ρ | p |
|---|---|---|
| vs **amplitude** gap | **+0.786** | < 0.0001 |
| vs **angle** gap | −0.363 | 0.0487 |
| vs **recovery** | **+0.680** | < 0.0001 |

![Figure 1](figures/fig1_probe_advantage.png)

**Figure 1.** `probe_advantage`, computed on the training split with no QNN training, against
the trained balanced-accuracy gap under each encoding. The two panels share both axes, so the
comparison between them is the figure's point: the amplitude relation is strong and positive,
the angle relation weak and negative. No fit line is drawn — the reported statistic is a rank
correlation. Three datasets are labelled for orientation; the rest are in Table 1.

**A pre-registered prediction failed, and we report it as such.** At n = 12 the three legs read
+0.816 / −0.203 (n.s.) / +0.641, and we registered the expectation that the angle leg would
remain non-significant at scale. It did not: at n = 30 it reaches p = 0.0487. Under the noise
conditions of §5.5 the same leg sits at p = 0.082 / 0.075 / 0.053. It is marginal in every cut
of the data, and the "significant / not-significant / significant" reading of *this* instrument
does not survive.

**The correctly specified test is decisive.** Whether an instrument is encoding-specific is a
question about which of two correlations is larger, not about whether one is exactly zero — and
two dependent correlations sharing `probe_advantage` require a joint test, not two separate
p-values. Bootstrapping over datasets (10,000 resamples of the 30) gives a difference of
**+1.148, 95% CI [+0.661, +1.501]**, excluding zero, two-sided p < 1e-4; the Hotelling–Williams
cross-check gives t(27) = 6.243, p = 1e-6. The instrument predicts the amplitude gap
**significantly more strongly** than the angle gap.

This does not rescue the failed prediction; it establishes a different, better-specified claim.
One further observation belongs here and is **post-hoc**, derived after seeing the result:
`probe_advantage` is *defined* as a difference of two ceilings and therefore contains a term
measuring the angle ceiling, so expecting a clean null against the angle gap was a
specification error on our part — and the negative sign (a higher angle ceiling predicting a
*smaller* angle gap) is directionally consistent with the framework rather than against it. We
flag this as retrospective reasoning and do not count it as evidence.

**Instrument ranking at n = 30.** Against the amplitude gap: `probe_advantage` +0.786
(p < 0.0001); `collision_z2` = max(0, −cos) +0.499 (p = 0.005); raw cosine −0.481 (p = 0.007);
and the class-mean trace distance `T_amplitude` **−0.018 (p = 0.93)**. Raw `T` has no
predictive value at this scale. That is the dimension-dependence the companion study already
concedes, and the same weakness that sank prediction P5 in §5.4. It is the empirical reason the
ceiling probe — an accuracy, and so dimension-comparable by construction — is the reported
instrument rather than `T`.

### 5.4 Pre-registered prospective test (four of five predictions hold)

*(`A2_PHASE3C_PREREGISTRATION.md`, registered at commit 9096da8 before any run; results
`A2_PHASE3C_RESULTS.md`, `outputs/a2_phase3c/`, 10 seeds per family.)*

| family | construction | amplitude QNN | angle QNN | predicted |
|---|---|---|---|---|
| `antipodal` | class 1 = −class 0 | 0.514 | **0.999** | angle wins ✓ |
| `shifted_2pi` | class 1 = class 0 + 2π | **0.937** | 0.492 | *amplitude* wins ✓ |
| `generic` | orthogonal shift | 0.998 | 0.999 | no difference ✓ |

![Figure 4](figures/fig4_prereg.png)

**Figure 4.** Every seed drawn individually and paired, rather than pooled into the family
means of the table above. The `antipodal` and `shifted_2π` panels reverse each other — the
same two encodings trade places because the collision was moved from one group to the other —
and the separation exceeds the seed spread in both. The `generic` panel shows the control's
weakness plainly: both encodings sit at ceiling, so it discriminates little. `probe_advantage`
is the mean over seeds and has the registered sign in all three families (P4). P5, which
failed as registered, concerns thresholds on `T_E` and is not depicted here.

**P1, P2, P3 pass** (paired Wilcoxon p = 0.002 for both reversals). P2 is load-bearing: the
framework predicted in advance that amplitude encoding — which loses on most of the real-data
suite — would *win* on a family built so the collision sits in the angle encoding's group.
**P4 passes**: `probe_advantage` has the correct sign in all three families with no training.
**P5 fails as registered**: absolute thresholds on `T_E` ignored its positive finite-sample
floor, which grows with Hilbert-space dimension (3 vs 8 qubits here). Floor-relative the
structural claim holds exactly, but that analysis is post-hoc and labelled so.

**Registered limitations, restated.** The families are constructed to exhibit the mechanism, so
P1/P2 show the principle has directional content — not that the mechanism is common in nature.
The real-data evidence is §5.1–5.3 and is separate. The `generic` control is obtained at
ceiling (0.998 vs 0.999) and so discriminates weakly; a harder control would be a stronger test.

### 5.5 Scale, noise, and multiclass

**Scale.** The suite was extended from 15 to 33 registered datasets (30 usable at SVD-8, after
excluding `musk` for tractability and two datasets narrower than 8 features). Each candidate
was validated mechanically — fetched by ID and checked for a binary target, no missing values
after encoding, adequate size and class balance — with six candidates rejected and recorded
rather than silently dropped. All n = 30 results above are on this expanded suite.

**Finite shots and depolarizing noise** (`outputs/a2_phase4/shot_noise_svd8.csv`, 60 cells).
Every other result uses exact expectation values. Re-running both encodings at 8192 shots, and
at 1024 shots with 2% global depolarizing noise, leaves the picture intact:

| condition | mean amplitude gap | mean angle gap | mean Δ vs exact | Wilcoxon vs exact |
|---|---|---|---|---|
| exact | +0.096 | +0.055 | — | — |
| 8192 shots | +0.097 | +0.053 | +0.0008 | p = 0.85 |
| 1024 shots + 2% depol | +0.096 | +0.060 | −0.0026 | p = 0.36 |

![Figure 3](figures/fig3_shot_noise.png)

**Figure 3.** Each of the 60 cells plotted against its own exact-expectation value, with the
identity line drawn. Points sit on the line under both noise models; the 1024-shot panel
scatters more widely, as expected, without displacing the pattern.

The largest per-cell deviation is 0.066 balanced-accuracy points. Critically, the diagnostic
calibrated on *exact* numbers predicts the *noisy* gaps essentially as well: amplitude
ρ = +0.758 / +0.749 / +0.758 and recovery +0.669 / +0.718 / +0.711 across the three conditions,
all p < 0.001. *Disclosed:* training uses a straight-through gradient estimator, so gradient
estimates are noise-free while forward values are not — optimistic relative to hardware
parameter-shift. The supported claim is that the ceiling and the diagnostic survive a noisy
readout, not a full hardware emulation.

**Multiclass** (`outputs/a2_phase4/multiclass_arm.csv`). The suite is otherwise binary. Adding a
`K`-way readout — the only change, leaving state preparation and ansatz untouched — tests the
ceiling claim at `K = 3` and `K = 10` on digits and Fashion-MNIST. Across all eight
task × encoding cells **no trained model exceeds its own encoding's ceiling** (the largest value
of QNN minus probe is −0.024; every model sits strictly below). Note also that the ceiling
probe is multiclass-native and needed no modification, whereas `T_E` is a two-state trace
distance that does not generalize without an arbitrary choice — a further reason the probe is
the reported instrument.

**Hardware** (`outputs/a2_hardware/`, `scripts/run_hardware_arm.py`). Circuits built from the
trained models are verified against the project simulator to ~1e-6 by an independent Qiskit
implementation (`src/qnn_vs_classical/hardware_export.py`; see also `tests/test_hardware_run.py`,
which pins the counts-to-logit reconstruction against the simulator per basis state before any
submission). Four cells — two datasets chosen for opposite-sign `probe_advantage`
(`breast_cancer` +0.230, `churn` −0.027) crossed with both encodings — were run on `ibm_marrakesh`
(156 qubits) via Qiskit Runtime SamplerV2, 1024 shots, one seed. **Scope, stated plainly:**
training stays in simulation and only inference runs on the device; the test split is a
stratified subsample (143/143 for `breast_cancer`, whose test split is smaller than the 150-sample
cap; 149/552 for `churn`); one seed carries no seed variance and is not comparable to the 5- and
10-seed means elsewhere in this section. The classical control is re-scored on the *same*
subsample, which is the only fair comparison below.

| dataset | encoding | 2q gates (routed) | classical | sim (subsample) | hardware | sign agreement |
|---|---|---:|---:|---:|---:|---:|
| `breast_cancer` | amplitude | 41 | 0.989 | 0.681 | 0.564 | 0.818 |
| `breast_cancer` | angle | 102 | 0.985 | 1.000 | 0.923 | 0.937 |
| `churn` | amplitude | 41 | 0.793 | 0.741 | 0.699 | 0.940 |
| `churn` | angle | 101 | 0.829 | 0.726 | 0.563 | 0.846 |

![Figure 5](figures/fig5_hardware.png)

**Figure 5.** Left and centre: the classical-minus-QNN gap under each encoding, open marker for
the simulator and filled for the device, on the same stratified subsample. The encoding with the
smaller gap is the same one before and after the move to hardware in both datasets — angle for
`breast_cancer`, amplitude for `churn` — which is the claim this run supports. Right: per-cell
sign agreement against routed two-qubit gate count. If depth alone drove degradation the points
would fall on a downward trend; they do not. At ~41 gates agreement is both 0.940 and 0.818, and
at ~101 gates both 0.937 and 0.846.

Every cell degrades from simulation to hardware, as expected. **The degradation does not track
circuit depth cleanly and is reported as measured rather than fitted to that story:** the 41-gate
`breast_cancer`/amplitude circuit loses more sign agreement (0.818) than the 102-gate
`breast_cancer`/angle circuit (0.937), the opposite of what a depth-only account predicts; `churn`
shows the expected direction. **What does replicate in both cells:** the encoding *ranking*
established in simulation survives hardware noise. On `breast_cancer`, angle beats amplitude by a
wide margin in simulation (gap −0.015 vs +0.308) and still does on hardware (gap +0.062 vs
+0.425) despite the angle circuit being more than twice as deep. On `churn`, amplitude is the
smaller-gap encoding in both simulation (+0.041 vs +0.117) and on hardware (+0.094 vs +0.266).
Two datasets is not evidence this holds generally, and is reported as a single data point, not a
trend.

Logit magnitudes deserve a note before they are misread as instability: `breast_cancer`/angle's
mean absolute logit deviation from simulation is 3.94, an order of magnitude above the other
three cells (0.45–0.77). The model is maximally confident on this cell (simulated accuracy 1.000)
and its trained readout weights are correspondingly large, so small per-qubit noise in the
measured Z expectations is amplified through the linear readout into a large logit swing without
moving the *sign* — sign agreement on this cell is in fact the highest of the four (0.937).
Balanced accuracy and sign agreement are therefore the reported quantities; the logit deviation
is diagnostic only.

**Verification before and after submission.** Before touching a device, the counts-to-logit path
was pinned against the simulator's own per-qubit Z convention at every basis state (`tests/
test_hardware_run.py`), and a calibration submission (16 circuits) was run first to confirm both
the API surface and the measured per-circuit QPU cost. After the run, every cell's reported
balanced accuracy was independently re-derived from the raw committed counts
(`outputs/a2_hardware/counts_*.json`) with a freshly retrained model and matched to 1e-9 against
the CSV; all four matched exactly. Total reported QPU time across calibration and the four cells
was under 180 seconds against a 600-second budget.

## 6. Discussion

**What the evidence supports.** A pre-training instrument, computed from the training split
in seconds and requiring no QNN training, predicts the encoding-attributable performance gap
across 30 datasets (ρ = +0.786, p < 0.0001), and predicts it significantly more strongly for
the encoding whose invariance group collides with the task than for the one whose does not
(difference +1.148, bootstrap p < 1e-4). The mechanism behind it is structural rather than
fitted: each encoding's invariance group is recovered from the encoded states with no
training (§3.3), the ceiling that group implies is measurable per encoding, and trained
models sit at or below it in all 60 binary cells and all 8 multiclass cells (§3.4, §5.5).
The framework is falsifiable by reversal, and survives that test prospectively (§5.4). The
results are not artifacts of noiseless simulation (§5.5).

**What the scale test cost us, stated plainly.** Going from 12 to 30 datasets overturned two
claims we previously made and falsified one pre-registered prediction:

- **Swapping encoding is not a general remedy.** At n = 12 the angle arm looked like a
  reliable fix (paired Wilcoxon p = 0.016, 9/12 recovering); at n = 30 the paired test is not
  significant (p = 0.164) and only 15/30 datasets recover. Any blanket prescription to prefer
  one encoding is unsupported. We regard this as the paper's most useful negative result,
  because a conditional, per-dataset instrument is exactly what remains valuable when the
  unconditional advice fails.
- **The cosine did not "fail at SVD-8"; it was underpowered.** That earlier claim is
  withdrawn (§5.2): at n = 30 the cosine predicts the amplitude gap at ρ = −0.481, p = 0.007.
  The ceiling probe is preferred because it is *stronger* (+0.786) and dimension-comparable,
  not because the cosine broke.
- **A pre-registered prediction failed.** The expectation that `probe_advantage` would be
  uncorrelated with the angle gap did not hold at scale (ρ = −0.363, p = 0.049), and the leg
  is marginal in every cut of the data. The correlation-difference test establishes a
  different, better-specified claim; it does not rescue the prediction.

**Remaining limitations.**
- §5.1–5.3 are retrospective on existing arms; only §5.4 is prospective, and its `generic`
  control is obtained at ceiling and so discriminates weakly.
- §5.1's re-uploading null rests on n = 14 and inherits exactly the power criticism that the
  n = 30 angle arm vindicates elsewhere; the re-uploading arm is O(4^n) per sample and could
  not be scaled to check it.
- The re-uploading arm changes ansatz as well as encoding; the angle arm removes that
  confound but only after rank-8 truncation.
- Raw `T_E` has no predictive value at n = 30 (ρ = −0.018) and P5's `T`-based prediction
  failed; the reported instrument is the ceiling probe, and `T`'s role is structural (the
  exact reduction to A1, and group recovery) rather than predictive.
- **The hardware run is small: two datasets, one seed, inference only** (§5.5). It shows the
  simulator-predicted encoding ranking surviving real noise in both cells tested, which is a
  single data point in the ranking's favor, not evidence the pattern holds broadly. A larger,
  multi-seed hardware arm remains the most valuable missing evidence.
- No quantum advantage is claimed; the achievable class under amplitude encoding is
  classically simulable, and the contribution is diagnostic rather than performative.

**Positioning.** Encoding-expressivity theory characterizes encodings in isolation; geometric
QML reasons about symmetry at the ansatz, where it is a chosen resource rather than an
inherited constraint; benchmarking skepticism motivates attribution without supplying it; and
the companion study solves the `G = Z_2` case in input-space terms. The missing layer is a
group-indexed, dataset-conditional instrument with a per-encoding ceiling — which this paper
supplies, tests at scale, and reports honestly where it fails.

---

## 7. Conclusion

An encoding is a choice of hypothesis class, and the invariance group it imposes is the
binding constraint on a quantum classifier. Measuring that constraint before training —
via the class-mean trace distance and its ceiling probe — predicts, per dataset and per
encoding, whether the embedding has already discarded what the task needs. The prediction
is falsifiable by reversal, and survives that test.

---

## Statements and Declarations

**Data availability.** All datasets are public. The 30 binary benchmarks are on OpenML or ship with scikit-learn; their OpenML ids are recorded in `src/qnn_vs_classical/datasets/openml_tabular.py`. The multiclass tasks use scikit-learn's digits and torchvision's Fashion-MNIST. The raw measurement counts from the IBM Quantum hardware run (Section 5.5) are included in the code archive. No new data were collected.

**Code availability.** The simulator, the experiment arms, the diagnostic and analysis code, and scripts that re-derive every number, table and figure in this paper are archived on Zenodo under the concept DOI [10.5281/zenodo.22323357](https://doi.org/10.5281/zenodo.22323357) (release 2.0.0 onward), shared with the companion study.

**Funding.** The author received no specific funding for this work.

**Competing interests.** The author declares no competing interests.

**Ethics approval.** Not applicable. Only public benchmark datasets are used; no human
participants, human data or animals.

**Author contributions.** M.H.F. designed and conducted the study and wrote the manuscript.

**Acknowledgements.** We acknowledge the use of IBM Quantum services for this work. The views expressed are those of the author, and do not reflect the official policy or position of IBM or the IBM Quantum team.

**Use of AI tools.** Drafting, editing, and coding assistance was provided by Claude Code (Anthropic). All experiments, statistics, and claims were verified against committed artifacts by the author, who takes full responsibility. AI tools are not listed as authors.

---

## References

See `A2_REFERENCES.md` (four geometric-QML keys verified 2026-08-12; remaining entries
inherited from `A1_REFERENCES.md`), plus the companion study A1, cited as its Zenodo
preprint (DOI 10.5281/zenodo.22323357).
