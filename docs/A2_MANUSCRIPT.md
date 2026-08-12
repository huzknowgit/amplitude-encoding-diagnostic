# The encoding is the hypothesis class: a group-indexed diagnostic that predicts which datasets fail under which quantum data embedding

*A2 manuscript draft, targeting npj Quantum Information. Assembled 2026-08-12 from
the phase documents (`A2_PHASE2_CROSSENCODING`, `A2_PHASE3_FRAMEWORK`,
`A2_PHASE3C_RESULTS`, `A2_RELATED_WORK`). Every quantitative claim is traceable to a
committed artifact under `outputs/`; references resolve against `A2_REFERENCES.md`.
Sections tagged **[PENDING PHASE 4]** await the running Kaggle jobs and must not be
filled with predicted numbers.*

**Draft status.** Sections 1–4 and 5.1–5.4 are written from measured results. Section
5.5 and the hardware paragraph are placeholders. The abstract's Phase-4 sentence is
bracketed until those land.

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
three ways — a cross-encoding dissociation on real data (the diagnostic predicts the
amplitude-encoding gap, ρ = −0.71, but not the re-uploading gap, ρ = −0.35, n.s.); a
ceiling-difference instrument that predicts the encoding-attributable gap with no
training (ρ = +0.82); and a pre-registered synthetic test in which four of five
predictions hold, including a built-in reversal where amplitude encoding *wins*.
[PENDING PHASE 4: scale to 33 datasets, finite-shot and depolarizing robustness,
multiclass, and a hardware run.]

---

## 1. Introduction

A supervised quantum model that measures a fixed observable on a data-encoded state is a
kernel method, with the encoding fixing the feature map and hence the reproducing-kernel
Hilbert space [Schuld, 2021; Havlíček et al., 2019]. The encoding is therefore the
model's inductive bias, and a poor encoding cannot be repaired downstream. This is
widely acknowledged in the abstract. What is missing is anything a practitioner can run
*before training* to decide whether a specific embedding has collapsed a specific
dataset.

The companion study (A1) supplies exactly such a decision procedure, but for one
encoding only: real amplitude encoding obeys `rho(x) = rho(-x)`, so z-scored data with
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
second-moment matrix and `T_E` *is* A1's `T`. Measured across 12 datasets the two agree
to bitwise zero (`reduction_max_abs_error = 0.0`), so A1's fifteen-dataset evidence is
the `G = Z_2` case of this instrument, cited as such rather than repeated.

### 3.3 The group is recovered, not assumed

`T_E` is a functional of `rho_E` alone, so it is automatically invariant under any `g`
with `rho_E(g·x) = rho_E(x)`. Measured response of `T_E` to two group actions (max over
12 datasets): each encoding is invariant under its own group to ~1e-16, while the sign
flip `x -> -x` moves `T_angle` (max 0.397) but leaves `T_amplitude` *exactly* unchanged.
`G_amplitude = {+1,-1}`; `G_angle = (2π Z)^d` contains no reflection through the origin.
This is the behavioural dissociation of §5.1 shown structurally, with no training.

### 3.4 Per-encoding ceiling and the no-go

A model reading per-qubit `Z` expectations computes `<Z_q> = psi^T A_q psi`, linear in
`rho_E(x)`; the achievable class is the RKHS of `k(x,x') = <psi,psi'>^2` — for amplitude,
exactly Zając's Theorem 4.1 class. We fit that class (a quadratic-kernel SVM, `C` chosen
by CV on the training split, since a ceiling must be the *best* member of the class) and
find trained QNNs sit at or below their own encoding's ceiling (4/24 exceedances, all
≤ 2.9 pp).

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

---

## 5. Results

### 5.1 The diagnostic is encoding-specific (cross-encoding dissociation)

*(`A2_PHASE2_CROSSENCODING.md`; `outputs/a1_expanded/crossencoding_dissociation.*`, n = 14.)*

The cosine tracks the amplitude-encoding gap at ρ = −0.71 (p = 0.006) but the
re-uploading gap at only ρ = −0.35 (p = 0.22, n.s.), while predicting the recovery
(amplitude − re-uploading gap) at ρ = −0.67 (p = 0.012). Significant / not-significant /
significant is the clean dissociation: the diagnostic predicts failure under amplitude
encoding but not under an encoding free of the `rho(x) = rho(-x)` symmetry, so it measures
an encoding pathology, not generic dataset difficulty. This settles A1's Limitation 7.
*Caveats disclosed:* the recovery test is not independent of the first; the load-bearing
result is the re-uploading null. Re-uploading differs in ansatz as well as encoding.
`musk` is excluded (n = 14) for tractability.

### 5.2 Ansatz-controlled corroboration (angle arm)

*(`A2_PHASE3_FRAMEWORK.md` background; `outputs/a2_angle/`.)* An angle-encoding arm sharing
the amplitude ansatz exactly gives a near-pure encoding contrast. On the SVD-8 arm the
paired causal claim and the recovery prediction hold (Wilcoxon p = 0.016; mean gap
11.7 → 3.1 pp; 9/12 recover), but the three-part *cosine* dissociation does **not**
reproduce (ρ = −0.36, p = 0.25) — rank-8 truncation breaks the cosine, a first-moment
surrogate for a second-moment quantity. We report this failure plainly; §5.3 is the
repair.

### 5.3 The group-indexed ceiling predicts the encoding-attributable gap

*(`A2_PHASE3_FRAMEWORK.md`; `outputs/a2_phase3/`, n = 12.)* Define
`probe_advantage = probe_angle − probe_amplitude`, computed from the training split with
no QNN training. It reproduces the dissociation on the same SVD-8 arm where the cosine
failed: vs the amplitude gap ρ = +0.816 (p = 0.001); vs the angle gap ρ = −0.203 (n.s.);
vs recovery ρ = +0.641 (p = 0.025); Wilcoxon `probe_angle > probe_amplitude` p = 0.027.
Because the ceiling probe is an accuracy, it is dimension-comparable where the cosine is
not — which is why it survives the truncation that breaks §5.2. *(We report the
train-only form; a split-scored variant is stronger, ρ = +0.85, but shares the test split
with the gap it predicts and is used only as a sensitivity check.)* This result is
retrospective on arms that already existed; §5.4 is the prospective test.

### 5.4 Pre-registered prospective test (four of five predictions hold)

*(`A2_PHASE3C_PREREGISTRATION.md`, registered at commit 9096da8 before any run;
results `A2_PHASE3C_RESULTS.md`, `outputs/a2_phase3c/`.)* Three synthetic families were
constructed so the collision sits in a *different* encoding's group, and five predictions
registered in advance.

| family | construction | amplitude QNN | angle QNN | predicted |
|---|---|---|---|---|
| `antipodal` | class 1 = −class 0 | 0.514 | **0.999** | angle wins ✓ |
| `shifted_2pi` | class 1 = class 0 + 2π | **0.937** | 0.492 | *amplitude* wins ✓ |
| `generic` | orthogonal shift | 0.998 | 0.999 | no difference ✓ |

**P1, P2, P3 pass** (paired Wilcoxon p = 0.002 for both reversals). P2 is load-bearing:
the framework predicted, in advance, that amplitude encoding — which loses everywhere
else here — *wins* on a family built to collide with the angle encoding's group. **P4
passes**: `probe_advantage` has the right sign in all three families with no training. **P5
fails as registered**: absolute thresholds on `T_E` ignored its positive finite-sample
floor, which grows with Hilbert-space dimension (3 vs 8 qubits); floor-relative the
structural claim holds exactly, but that analysis is post-hoc and is labelled so. The
failure argues for reporting the ceiling probe over `T` — which is what §5.3 does.

### 5.5 Scale, noise, multiclass, and hardware — **[PENDING PHASE 4]**

*Awaiting the running jobs. To be filled from `outputs/a2_phase4/` and
`outputs/a2_angle/` (33-dataset arm) via `scripts/analyze_phase4_dissociation.py`, which
prints a PASS/FAIL verdict against the n = 12 pattern; if the dissociation does not
replicate at n = 33, that is the reported finding.* Planned subsections: (a) the
dissociation at 33 datasets; (b) survival under finite shots (8192, 1024) and 2%
depolarizing noise; (c) multiclass (K = 3, 10) staying under the encoding ceiling; (d) a
free-tier hardware run on 2–3 datasets, circuits already verified against the simulator
to ~1e-6 (`src/qnn_vs_classical/hardware_export.py`).

---

## 6. Discussion

**What the evidence supports.** A cheap, pre-training instrument predicts which of two
encodings wins on which dataset, on real data (§5.1, §5.3) and prospectively with a
built-in reversal (§5.4). The mechanism is structural (§3.3) and the ceiling it implies
is one no ansatz can beat (§3.4).

**Limitations, stated plainly.**
- §5.3 is retrospective; only §5.4 is prospective, and its `generic` control (P3) is
  obtained at ceiling and is therefore weak.
- §5.2's cosine dissociation fails at SVD-8; the ceiling probe is the instrument that
  survives, and we lead with it accordingly.
- The re-uploading arm (§5.1) differs in ansatz as well as encoding; the angle arm (§5.2)
  removes that confound at the cost of dimensionality reduction.
- P5's `T`-based operationalization failed; the floor-relative repair is post-hoc.
- No quantum advantage is claimed; the amplitude class is classically simulable.

**Positioning.** Encoding-expressivity theory characterizes encodings in isolation;
geometric QML reasons about symmetry at the ansatz; benchmarking skepticism motivates
attribution without providing it; A1 solves the `G = Z_2` case in input-space terms. The
missing layer is a group-indexed, dataset-conditional instrument with a per-encoding
ceiling and a no-go — which this paper supplies and validates.

---

## 7. Conclusion

An encoding is a choice of hypothesis class, and the invariance group it imposes is the
binding constraint on a quantum classifier. Measuring that constraint before training —
via the class-mean trace distance and its ceiling probe — predicts, per dataset and per
encoding, whether the embedding has already discarded what the task needs. The prediction
is falsifiable by reversal, and survives that test.

---

## References

See `A2_REFERENCES.md` (four geometric-QML keys verified 2026-08-12; remaining entries
inherited from `A1_REFERENCES.md`). A self-citation to A1 is pending its venue assignment
(Phase 0 banking).
