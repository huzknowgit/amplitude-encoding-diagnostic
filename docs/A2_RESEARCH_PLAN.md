# A2 Research Plan — Encoding-Induced Invariance in Quantum Classifiers

*Target venue: npj Quantum Information. Fallbacks: Quantum, MLST.*
*Author: Muhammad Huzaifa Farooq*
*Plan drafted 2026-07-24. No implementation started.*

---

## 0. Summary

A1 (`docs/DISSERTATION_A1.md`) delivers a practitioner diagnostic for one known
pathology: the ρ(x) = ρ(−x) invariance of real amplitude encoding. It is a good
applications paper and should be submitted as such.

A2 is the physics paper underneath it. The thesis:

> **An encoding is a choice of hypothesis class.** Every data encoding induces an
> invariance group G on the input; every model reading the encoded state can only
> represent G-invariant functions; the achievable accuracy is therefore ceilinged by
> the best G-invariant classifier, and no amount of readout, decoding, or circuit
> depth escapes that ceiling. Amplitude encoding is the G = ℤ₂ instance.

This gives A2 two halves that A1 lacks:

- **A no-go half.** You cannot decode your way out of an encoding-induced invariance.
  Stated as a theorem with a closure argument over channels, POVMs, multi-copy and
  adaptive protocols.
- **A constructive half.** Choose an encoding whose invariance group is a subgroup of
  the data's true label-invariance group, and the embedding is lossless by construction.
  This is a design principle, not a checklist.

A1's cosine/trace-distance diagnostic becomes the ℤ₂ instance of a general,
group-indexed instrument.

---

## 1. Relationship to A1

A1 is submitted first and cited as the companion. A2 must not depend on A1 being
accepted, so every A1 result A2 relies on is re-derived or re-run inside A2's own
artifact set. The division of labour:

| | A1 | A2 |
|---|---|---|
| Scope | amplitude encoding | any encoding with an invariance group |
| Core claim | empirical risk score | theorem + design principle |
| Diagnostic | cosine, trace distance T | group-invariant generalization |
| Remedies | 3 preprocessing fixes | encoding selection |
| Evidence | 15 datasets, exact sim | 30+ datasets, shot noise, hardware |

---

## 2. Phase 0 — bank A1 (now, ~1 week)

Blocking on user input, not research:

- Affiliation, ORCID, email, funding statement.
- Public GitHub repo + Zenodo DOI for the data-availability statement.
- Confirm target: MLST (IOP) preferred over QMI — better fit for a diagnostic/methods
  paper, and a stronger line on the CV when A2 cites it.
- MD → Word conversion in the venue template; verify the four `a1_suite` PNGs are
  300 dpi or vector.
- `docs/A1_COVER_LETTER.md` is drafted and needs only the affiliation fill-in.

**Do not** hold A1 for A2. The whole point of submitting now is that A2 carries
genuine risk of an unfavourable Phase 2 result.

---

## 3. Phase 1 — theory and recalibration (~1 week, no new compute)

Two independent units. Both run on data already in the repo.

### 1A. The no-go theorem — ⚠️ PARTIALLY SCOOPED, see §10

**Literature check 2026-07-24 result: do not write this as the paper's centerpiece.**
Zając et al. (arXiv:2602.21350) Theorem 4.1 already proves a *stronger* statement for the
amplitude case. Revised scope and framing in §10 below; the text that follows is retained
only for the residual piece (multi-copy / general-POVM closure) that Zając does not cover.


Write into `docs/A1_APPENDIX_THEORY.md` (or a new `A2_THEORY.md`):

**Setup.** Encoding E: ℝᵈ → density matrices, with invariance group G such that
E(g·x) = E(x) for all g ∈ G.

**Theorem.** For any k ∈ ℕ and any quantum protocol P — arbitrary channels, POVMs,
adaptive or multi-copy measurements on E(x)^⊗k, followed by arbitrary classical
post-processing — the induced output distribution satisfies P(x) = P(g·x) for all
g ∈ G. Consequently the Bayes-optimal accuracy achievable by *any* such protocol
equals the Bayes-optimal accuracy over G-invariant functions.

**Proof sketch.** E(g·x)^⊗k = E(x)^⊗k as density operators; every protocol is a
function of its input state alone; identical inputs give identical output
distributions. The classical post-processing step composes without breaking equality.

**Corollary (amplitude encoding).** G = {±1} acting by x ↦ −x, so the ceiling is the
best *even* function of the input.

**Empirical anchor.** The even-quadratic probe already in `diagnostics.py`
(`_even_quadratic_features`) is a lower-bound estimate of that ceiling. A1 Table 1
gives heart 0.643 and breast 0.768 against QNN baselines of ~0.607 and ~0.784 —
i.e. the trained QNN is already at or near the theoretical ceiling, with ~4 pp of
headroom on heart and none on breast. This is the quantitative statement that
decoders are the wrong lever, and it needs re-verification against current output
files before it goes in print.

**Why this matters for npj.** It converts A1 contribution (i) from "a heuristic that
correlates well" into "a computable bound with an impossibility result attached."

### 1B. Null-calibrated trace distance

A1's known weakness: the absolute cutoff T < 0.3 does not transfer because T's scale
depends on encoding dimension (climate has cos = −1.00 but T = 0.34, and is missed).
Result: 100% precision, low recall, 3 false negatives (diabetes, spambase, climate).

**Fix.** Replace the absolute cutoff with a z-score against a null distribution:
permute class labels within the dataset, recompute T at matched d and n, repeat
~1000×, and report where the observed T sits in that null. A dataset whose T is *low
relative to its own null* has an encoding problem regardless of absolute scale.

**Implementation.** New function in `diagnostics.py` alongside
`class_mean_trace_distance` (line 81); wire into `encoding_diagnostics` (line 151);
add a column to the outcome tables in `analysis_diagnostics.py`
(`dataset_level_outcome`, line 288) and re-run
`correlate_diagnostic_outcome_by_dataset` (line 367) with the existing permutation
machinery. Input data: `outputs/a1_expanded/diagnostic_table_all15.csv` and
`balanced_accuracy_by_dataset.csv`.

**Success criterion.** Recovers ≥2 of the 3 false negatives without introducing a
false positive. If it does, the binary rule becomes transferable and this alone
materially strengthens A1 — hence the option to hold A1 until 1B reports.

---

## 4. Phase 2 — the falsification test (~2–3 weeks, moderate compute)

**The question a referee will certainly ask:** is the cosine measuring an
*encoding* pathology, or is it just a proxy for "this dataset is hard for small
QNNs"? A1 concedes this as §8 Limitation 7. A2 must close it.

**The test.** Run the same 15 datasets under encodings with *different* invariance
groups and check that the ℤ₂ diagnostic's predictive power is encoding-specific:

| Encoding | Invariance group | Predicted |
|---|---|---|
| Amplitude (existing `AmplitudeQNN`) | ℤ₂: x ↦ −x | cosine predicts gap strongly |
| Angle / rotation | per-feature 2π periodicity | cosine should **not** predict |
| ZZ / IQP feature map | its own structure | cosine should **not** predict |
| Re-uploading (existing `ReuploadingQNN`) | none relevant | cosine should **not** predict — *already confirmed in A1* |

**Implementation.** Add encodings as new model classes following the
`models_reuploading.py` pattern (`ReuploadingQNN`, line 103, with
`_batched_layer_unitaries` at line 167 as the template). Each must be verified
against an independent dense-NumPy reference to the same ~1e-7 tolerance as the
existing simulator, and each needs a unit test certifying its invariance group
(the existing non-evenness test for re-uploading is the model). Extend
`--model-variant` in `run_experiment.py`.

**Interpretation.** A clean dissociation — cosine predicts under amplitude encoding
and not under the others — is the single strongest result available to this project.
It converts a correlational claim into a causal one.

**Kill criterion.** If the cosine predicts the gap equally well under *all* encodings,
the diagnostic is measuring general dataset difficulty, the A2 thesis is wrong, and
the project stops here. A1 is already submitted, so the downside is bounded to ~4
weeks. This is why Phase 2 precedes Phases 3 and 4.

---

## 5. Phase 3 — the general framework (~4–6 weeks)

Conditional on Phase 2 succeeding.

- **Group-indexed diagnostic.** Generalize the cosine/T pair to arbitrary G: the
  natural object is the trace distance between class-mean states *after* averaging
  over the group orbit. For G = ℤ₂ this reduces to the A1 quantity. Derive the
  reduction explicitly — it is what licenses citing A1's 15-dataset evidence as a
  special case rather than as separate work.
- **Ceiling computation per encoding.** For each of the three encodings, compute the
  G-invariant Bayes ceiling estimate (the analogue of the even-quadratic probe) and
  show trained models sit at it.
- **The design principle.** State and demonstrate: if G_encoding ⊆ G_data-label-
  invariance, the embedding is lossless. Construct at least one synthetic dataset
  where the principle *predicts* which of two encodings wins, then confirm — this is
  the prospective, pre-registered element (see §7).
- **Related work.** Position against geometric/equivariant QML, which applies symmetry
  reasoning to the *ansatz*; A2's claim is that the encoding layer is where the
  binding constraint lives, and that ansatz-level equivariance cannot recover what the
  encoding already discarded (a direct corollary of the Phase 1A theorem).

---

## 6. Phase 4 — credibility (~4 weeks)

- **Scale to 30+ datasets.** `datasets/openml_tabular.py` already generalizes via
  `OPENML_SPECS`; extending is mechanical. Include ≥1 multiclass task — the current
  all-binary suite is a standing objection.
- **Shot noise.** Every result to date uses exact expectation values. Re-run headline
  conditions at finite shot budgets (1k / 10k) plus depolarizing noise, and show the
  ceiling and the diagnostic both survive. Cheap and closes an obvious gap.
- **Hardware.** A free-tier IBM Quantum run on 2–3 datasets at 5–7 qubits, showing the
  amplitude-encoding ceiling is visible on real hardware. For npj I treat this as close
  to mandatory: a simulator-only submission invites the "this is ML methodology, not
  quantum information" rejection, and hardware is the cheapest available rebuttal.

---

## 7. Methodological commitments

Carried over from A1, where the conservative tone was a strength:

- **Pre-registration.** A1's validation was confirmatory and says so. A2's design-
  principle demonstration (Phase 3) should be genuinely prospective: OSF-timestamp the
  predictions before running. Costs an hour; almost no QML paper has it.
- **Paired protocol throughout.** Same statistics as A1 — paired t and Wilcoxon, Holm
  correction, bootstrap CIs, Cohen's d_z, classical control held identical across arms.
- **Balanced accuracy as primary.** A1 found raw accuracy was attenuating the signal on
  imbalanced held-out sets (ρ went from −0.64 to −0.72 on balanced accuracy). Use
  balanced accuracy from the start.
- **Dataset-level correlation only.** The pseudo-replication blocker A1 caught
  (n = 25 fraction-repeats vs true n = 5) must not recur. Use
  `correlate_diagnostic_outcome_by_dataset`, never the pooled version.

---

## 8. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Phase 2 shows cosine predicts under all encodings → thesis dead | Medium | Phase 2 runs early and cheap; A1 already submitted; kill criterion explicit |
| Null-calibrated T fails to recover false negatives | Medium | A1 unaffected (already honest about this); A2 falls back to continuous cosine only |
| No hardware access materializes | Low-Medium | Shot noise + depolarizing sim as substitute; downgrade target to Quantum or MLST |
| Theorem turns out to be folklore / already published | Medium | Literature check is the *first* task of Phase 1A, before any writing |
| Referee: "ML methodology, not quantum information" | High | Phases 1A and 3 exist specifically to answer this |
| Scope creep across 4 phases, nothing finished | High | Phase gates with explicit go/no-go; A1 banked in Phase 0 |

**Honest overall assessment.** ~30–40% at npj executed well. The two biggest levers are
the Phase 1A theorem and the Phase 4 hardware run; without both, target Quantum or MLST
instead and expect a good outcome there.

---

## 9. Immediate next actions

1. **User:** supply affiliation / ORCID / email / funding for A1; create public repo +
   Zenodo DOI.
2. **First research task:** literature check on the Phase 1A theorem. If the closure
   argument is already in print, the framing changes and the plan needs revision before
   any code is written.
3. **Then:** Phase 1B null-calibrated T, which needs no new compute and reports within
   a day.

Nothing in Phases 2–4 should start before Phase 1 reports.

---

## 10. Literature check result (2026-07-24) — plan revision required

Searched: encoding expressivity, encoding invariance/no-go, geometric & equivariant QML,
2026 encoding surveys. Findings, in order of impact.

### 10.1 The amplitude-case theorem is scooped — by a paper A1 already cites

**Zając et al., arXiv:2602.21350, Theorem 4.1 (Equivalence Theorem):** for any real-valued
amplitude encoding composed with a data-independent unitary U(θ) and observable O, the
hypothesis class reduces to f_θ(x) = c(x)ᵀ M(θ) c(x) — exactly the classical quadratic
forms, equivalent to the RKHS of the kernel k(c,c') = (cᵀc')². Their Proposition 1 adds the
geometric mechanism: the Berry connection vanishes identically, collapsing the
Fubini–Study metric to Fisher–Rao.

This is **stronger** than the "best even function" ceiling in the original Phase 1A: it
pins the class to quadratic forms exactly, not merely to even functions. Writing the even-
function ceiling as a contribution would be a visible regression on published work.

*Silver lining:* it independently confirms A1's empirical finding that the even-quadratic
probe tracks the QNN ceiling. A1 should now cite Theorem 4.1 as the **theoretical
explanation** of that observation rather than presenting the probe as a bare heuristic —
a genuine strengthening of A1 at zero cost.

### 10.2 What Zając explicitly does *not* cover

Confirmed from the full text, not the abstract. The framework is restricted to
data-independent unitaries and computational-basis measurements (their Definition 2), and
explicitly excludes:

- multi-copy measurements and adaptive protocols
- general POVMs
- data-dependent ansätze
- invariance groups beyond implicit rotations

So the **decoder closure argument survives** — but only as a short proposition extending
Theorem 4.1, not as a headline. Referees will read it as incremental. Include it; do not
build on it.

### 10.3 A1's actual contribution is intact — and needs one defensive edit

Zając makes **no claim** about class-mean antipodality, trace distance between class-mean
states, or any go/no-go decision rule. A1's core instrument is unscooped.

**However:** Zając *does* introduce "encoding diagnostics" — phase complexity
C[Φ] = 𝔼ₓ[‖Im ψ(x)‖²/‖ψ(x)‖²] and mode-wise mutual information
I[Φ] = 𝔼ₓ[S(⊗ⱼρⱼ(x)) − S(ρ(x))]. A referee who knows this paper will ask why A1's
diagnostic isn't redundant. The answer is clean and favourable, and A1 must state it
explicitly before submission:

| | Zając C[Φ], I[Φ] | A1 cosine / T |
|---|---|---|
| Depends on | the encoding alone | encoding **×** dataset |
| Answers | "is this encoding phase-deaf / entangling?" | "will *this data* fail under *this* encoding?" |
| Validation | 4 toy tasks (two-moons, circles, XOR, parity), 100 points each | 15 real datasets, 10 seeds, held-out |

An encoding-intrinsic score cannot rank datasets; that is exactly the gap A1 fills.
**Action: add this distinction to A1 §2 before submitting.** This is now a blocking edit.

### 10.4 The general framework is crowded on all sides

- Schuld, Sweke & Meyer (Phys. Rev. A 103, 032430, 2021) already established
  "encoding determines the representable function class" for angle-type encodings via the
  Fourier-series characterization.
- Zając (above) covers the amplitude case.
- Geometric/equivariant QML — Larocca et al. (PRX Quantum 3, 030341, 2022), Meyer et al.
  (PRX Quantum 4, 010328, 2023), Nguyen et al. (PRX Quantum 5, 020328, 2024) — covers
  symmetry, but at the **ansatz** layer.
- The 2026 survey arXiv:2606.05387 catalogues encoding families but was checked directly
  and has **no** invariance-group framework, **no** pre-training diagnostic, and **no**
  no-go result.

So a general encoding-invariance framework is not *published*, but it sits in the gap
between three well-known lines of work. Positioned as theory, it reads as synthesis and
will be judged harshly at npj.

### 10.4b Phase 1B RESULT (2026-07-24) — null calibration does not work

Run via `scripts/null_calibrated_trace_distance.py`; artifacts in
`outputs/a1_expanded/null_calibrated_*`. 1000 label permutations per dataset,
recomputed T verified against the committed table to 6.9e-17.

**The label-permutation null is the wrong reference, and the idea fails.**

Every one of the fifteen datasets has an observed T *above* its null mean — z-scores
run from +1.19 (blood_transfusion) to +85.5 (spambase), and twelve of fifteen sit
above all 1000 null draws. The reason is structural: permuting labels destroys *all*
class signal, so the null collapses toward T ≈ 0 and the test degenerates into "is
there any class structure at all", which is trivially yes. It does not ask the
question that matters — "is T smaller than it should be *given* the classes are
separable".

Correlation against the balanced-accuracy gap (n=15, dataset-level, permutation p):

| Predictor | Spearman ρ | perm p |
|---|---|---|
| class-mean cosine (A1 headline) | **−0.721** | **0.0034** |
| raw trace distance T | −0.539 | 0.041 |
| null-calibrated z-score | −0.446 | 0.098 |
| null left-tail percentile | −0.392 | 0.174 |

Null calibration makes T **worse**, not better (−0.539 → −0.446). The z-score is
effectively a signal-to-noise measure of class separability rather than a measure of
encoding collapse, which is why its sign is right but its strength is not.

The frozen binary rule barely moves: held-out recall 0.12 → 0.25 (one additional
catch, climate_crashes), precision stays 1.00. Six of eight held-out failures remain
missed. Diagnosis of the residual: the misses split across *both* gates, not just the
T gate — diabetes (0.760), credit_g (0.743) and blood_transfusion (0.779) are blocked
by the **probe** gate, while spambase, musk, qsar_biodeg and climate_crashes are
blocked by the **T** gate. A1's note attributing the recall failure solely to T's
dimension dependence is therefore incomplete and should be corrected.

**Consequences.** Phase 1B is closed as a negative result. A1 needs no revision to its
claims — the honest §6.2.1 framing (continuous cosine transfers, binary thresholds do
not) survives intact, and is now better supported: we tried the obvious fix and it did
not work. The cosine's dominance over every T-derived quantity is reinforced.

**Natural successor (not yet run).** A better-motivated normalizer is the *symmetry-
breaking delta*: ΔT = T(bias_pad-remedied data) − T(raw data), which measures how much
the ρ(x) = ρ(−x) invariance is actually costing on this dataset rather than how much
class signal exists. A1 already has post-remedy T for the original five; extending to
the held-out ten is diagnostics-only and needs no training compute. This is the
recommended next cheap experiment, with the caveat that A1 flagged Δcos as post-hoc
(HARKing risk), so any ΔT rule must be frozen and evaluated held-out to be credible.

### 10.4c Phase 1B' RESULT (2026-07-24) — ΔT beats the null but still fails out-of-sample

Run via `scripts/symmetry_cost_delta_t.py`; artifacts in
`outputs/a1_expanded/symmetry_cost_*`. Diagnostics only, no training compute.
ΔT = T(bias_pad) − T(raw), with the threshold calibrated on the original five and
frozen before the held-out ten were touched.

**Correlations vs the balanced-accuracy gap:**

| Predictor | ρ (n=15) | p | ρ (held-out 10 only) | p |
|---|---|---|---|---|
| class-mean cosine | **−0.721** | **0.0034** | **−0.636** | **0.056** |
| ΔT ratio, T(bias_pad)/T(raw) | +0.639 | 0.013 | +0.406 | 0.248 |
| Δcos (post-hoc, A1) | +0.639 | 0.013 | — | — |
| ΔT | +0.543 | 0.040 | +0.273 | 0.446 |
| raw T | −0.539 | 0.041 | — | — |

ΔT is significant at n=15 but **collapses on the held-out ten** (p = 0.45). The
n=15 significance is carried by the calibration five, which is exactly the failure
mode A1 was built to avoid. The cosine is the only predictor that survives on
held-out data alone.

**Frozen binary rule (cutoff ΔT > 0.0582, from the cleared calibration datasets):**

- calibration five: 5/5, precision 1.00, recall 1.00 — *meaningless*, the threshold
  was fit on these
- held-out ten: 4/10, precision 0.75, recall 0.38, one **false alarm** (parkinsons)
- still missed: climate_crashes, credit_g, musk, qsar_biodeg, spambase

Compared with A1's absolute rule this trades precision for recall (1.00/0.12 →
0.75/0.38). Since the whole value proposition of a NO-GO screen is that firing means
something, losing perfect precision for four-tenths recall is not obviously a win.

**Methodological caveat that must not be glossed.** `bias_pad` changes the encoded
dimension on five datasets (digits and fashion_mnist 64→128; diabetes 8→16; banknote
and blood_transfusion 4→8) and is absorbed into existing padding on the other ten. All
three of the lowest-dimensional datasets (d = 4, 4, 8) are dimension-doubled *and* show
large ΔT (+0.203, +0.185, +0.108), which is plausibly an artifact: at d = 4 a single
appended coordinate is a proportionally enormous perturbation. ΔT is therefore partly
confounded with the dimension change it induces. Any future use needs a
dimension-matched control — e.g. padding with an uninformative random-but-constant-norm
feature — before the quantity can be trusted.

**Verdict.** Two independent attempts to build a better T-derived instrument (null
calibration, symmetry-breaking cost) have now both failed out-of-sample, while the
class-mean cosine holds at ρ = −0.64, p = 0.056 on held-out data alone at n = 10. That
is a genuinely useful negative: it converts A1's "the cosine is the transferable
instrument" from an observation into a claim supported by failed alternatives.

*Recommended disposition:* keep this out of A1 (which is being submitted now — do not
add scope), and use it in A2 as the motivating evidence that the dataset-conditional
predictor has to be the cosine, not any function of T.

### 10.4d Phase 2 RESULT (2026-08-10) — CLEAN DISSOCIATION, the headline holds

Run via `scripts/crossencoding_dissociation.py`; artifacts
`outputs/a1_expanded/crossencoding_dissociation.{csv,json}`. Re-uploading arms:
original five committed under `outputs/a1_suite/reuploading`, held-out nine under
`outputs/a1_expanded/reuploading`. n=14 (see musk exclusion below).

Dataset-level Spearman vs the balanced-accuracy gap, permutation p:

| Test | ρ | p | expected | verdict |
|---|---|---|---|---|
| cosine vs **amplitude** gap | **−0.710** | **0.0061** | significant | ✓ |
| cosine vs **re-uploading** gap | −0.354 | 0.218 | NOT significant | ✓ |
| cosine vs **recovery** (amp−reup) | −0.666 | 0.012 | significant | ✓ |

The pattern is significant / not-significant / significant — the clean dissociation.
The class-mean cosine predicts the QNN's disadvantage under static amplitude encoding
but loses its predictive power under data re-uploading, whose logit is not an even
function of the input and is not bound by the ρ(x)=ρ(−x) symmetry. This is direct
evidence that the diagnostic measures an **encoding-specific** pathology, not generic
dataset difficulty — settling A1's Limitation 7, which A1 could not address because
every A1 arm used the same encoding. Illustrative rows: breast_cancer gap 0.230→0.020,
diabetes 0.212→0.038, climate 0.322→0.096 under re-uploading, while the already-cleared
digits/fashion/ionosphere move by <0.02.

**Caveats to disclose in the manuscript, not hide:**
- The recovery test (#3) is not fully independent of #1: recovery = amplitude_gap −
  reuploading_gap, and amplitude_gap is test #1's outcome, so some correlation is
  mechanical. The load-bearing result is test #2 (the null result), which is clean and
  independent. Report #3 as corroborating, not as a second independent confirmation.
- Re-uploading differs from amplitude encoding in **both** the encoding and the ansatz,
  so this is not a pure encoding-only contrast. A referee may push on it. The honest
  framing: re-uploading is the natural "escape the symmetry" comparison, and the null
  result is what the symmetry hypothesis predicts. A pure static-angle-encoding contrast
  is infeasible (d-qubit statevector; d=64 → 16 qubits) — noted as a limitation.
- **musk excluded (n=14, not 15).** musk is 8 qubits, and re-uploading builds per-sample
  dense unitaries of shape (batch, L=16, 256, 256) — ~50–80× the cost of the 6-qubit
  datasets, and O(4^n) per sample because the angles are data-dependent (unlike the
  amplitude QNN, which shares 5 layer unitaries across all samples). ~8 h of compute did
  not complete a single re-uploading run. The amplitude arm keeps all 15; only this
  paired comparison drops to 14. Future work to recover n=15: rewrite the simulator to
  gate-by-gate application (O(L·n·2ⁿ) vs O(L·2ⁿ·2ⁿ), ~256× cheaper at 8 qubits) and
  re-validate against the dense reference.

**Effect on the project:** Phase 2, the promoted headline, succeeded. A2 now has a
genuine, novel, encoding-specific result that no prior paper reports. This is the
strongest single piece of evidence in the A2 program.

**Write-up + figure (2026-08-10):** manuscript section drafted in
`docs/A2_PHASE2_CROSSENCODING.md` (question/confound, design, three-test table,
interpretation, honesty points). Headline two-panel figure
`outputs/a1_expanded/crossencoding_dissociation_scatter.png` via
`scripts/plot_crossencoding_dissociation.py` — amplitude (steep, significant) beside
re-uploading (flat, null).

### 10.4e Phase 2b RESULT (2026-08-10) — angle-encoding arm: PARTIAL, and it reframes the claim

`scripts/run_angle_encoding_arm.py` + `scripts/angle_dissociation_analysis.py`;
artifacts `outputs/a2_angle/`. `AngleQNN` shares `AmplitudeQNN`'s ansatz exactly, so
only data loading differs — the near-pure encoding contrast the Phase 2 write-up said
was missing.

**Design correction found mid-run (worth keeping).** The first attempt reduced
dimensionality with PCA. PCA centers, and after centering n₀μ₀ + n₁μ₁ = 0, so class
means are antipodal *by construction*: measured cosine sd collapsed 0.625 → **0.067**
(range [−0.999, −0.753]), and digits flipped +0.90 → −0.99 with its gap going ~0 →
+16.7 pp. That is A1's own mechanism appearing as an experimental artifact, and it
would have produced a meaningless correlation. Switched to **uncentered TruncatedSVD**,
which preserves the cosine almost exactly (sd 0.672; digits +0.899 → +0.900,
Fashion-MNIST +0.982 → +0.982, diabetes −0.940 → −0.940).

**Native control arm (n = 3, no reduction at all).** diabetes +20.2 → −1.2 pp,
banknote +26.8 → +1.1 pp, blood_transfusion +14.5 → +4.9 pp. All three antipodal
datasets fail under amplitude and are repaired under angle encoding on untouched data.
Three paired case studies; no significance claim.

**Headline arm (uncentered SVD k = 8, n = 12):**

| Test | ρ | p | expected | verdict |
|---|---|---|---|---|
| cosine vs amplitude gap | −0.364 | 0.245 | significant | ✗ **fails** |
| cosine vs angle gap | +0.510 | 0.094 | not significant | ✓ (n.s., but sign flips) |
| cosine vs recovery | **−0.713** | **0.012** | significant | ✓ |
| paired arms (Wilcoxon) | — | **0.016** | — | ✓ |

Mean gap 11.7 pp (amplitude) vs 3.1 pp (angle); mean recovery 8.6 pp; 9/12 recover.

**What holds and what does not.** The *paired* claim is solid and significant: switching
the encoding while holding the ansatz fixed removes most of the deficit (Wilcoxon
p = 0.016), and the cosine predicts **how much** it removes (ρ = −0.71, p = 0.012).
What does **not** hold here is Test A — on 8-component truncated data the cosine no
longer significantly predicts the amplitude gap (ρ = −0.36, p = 0.25), so the clean
three-part dissociation template of §10.4d is **not** reproduced.

**Why, honestly.** Truncation to 8 components changes the outcomes materially
(climate_crashes +32 → +6.4 pp; parkinsons +0.7 → +17.2 pp; spambase +8.1 → +17.4 pp),
so this is a different empirical setting, not a replication of the n = 14 suite. Two
datasets fail under *both* encodings — parkinsons (+17.2 amplitude, +20.9 angle) and
sonar (+10.9, +10.0) — i.e. truncation made them intrinsically hard, which is precisely
the "low T with low probe" GO-with-caution case A1's two-sided rule describes. Those two
break Test A's rank ordering. The predictor range is also compressed: only 2 of 12
datasets have positive cosine.

**The reframe this licenses (and it is arguably stronger).** In the re-uploading arm the
recovery correlation could be dismissed as mechanically inherited from a strong Test A.
Here Test A is *weak* and recovery is nonetheless strong — so the cosine is tracking the
**encoding-attributable component** of the gap specifically, not overall difficulty.
That is a sharper statement of what the diagnostic measures than the original framing.

**Disposition.** The re-uploading arm (§10.4d, full data, n = 14) remains the cleaner
headline dissociation. Phase 2b is the ansatz-controlled corroboration: it establishes
the paired causal claim and the recovery prediction, and it must report the Test A
failure plainly rather than lead with the recovery number alone.

### 10.5 Revised recommendation

**Move A2's centre of gravity from theory to the dataset × encoding interaction.**

Every existing result — Schuld/Sweke/Meyer, Zając, geometric QML — characterizes what an
encoding does *intrinsically*. **Nobody has predicted which datasets fail under which
encoding.** That interaction is inherently a dataset-level, empirical question, it is
exactly what A1's cosine measures, and it is unscooped.

Consequences for the phase plan:

- **Phase 1A** demoted: short proposition extending Theorem 4.1 to multi-copy/POVM, plus
  citing Zając as the explanation for A1's even-quadratic observation. Days, not weeks.
- **Phase 1B** (null-calibrated T) unchanged and now relatively more important.
- **Phase 2** (cross-encoding falsification) is **promoted to the headline result.** It is
  the one thing on this plan that no existing paper does, and the dissociation — cosine
  predicts under amplitude encoding but not under angle or IQP — is precisely the
  dataset × encoding interaction claim. Everything else is supporting material.
- **Phases 3–4** unchanged, but Phase 3 must be framed as *validated instrument*, not as
  *new theory*.

**Effect on npj odds: roughly neutral, possibly slightly negative** (~25–35%). The theory
contribution shrinks; the empirical contribution sharpens and becomes genuinely novel.
Hardware (Phase 4) matters more than before, since it is now the main thing separating this
from an ML-methodology paper.

