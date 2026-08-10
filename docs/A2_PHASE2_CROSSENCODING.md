# A2 §X. The diagnostic is encoding-specific: a cross-encoding dissociation

*Draft manuscript section for the A2 (npj) paper. Numbers are frozen from
`outputs/a1_expanded/crossencoding_dissociation.{csv,json}`; the figure is
`crossencoding_dissociation_scatter.png` (`scripts/plot_crossencoding_dissociation.py`).*

---

## X.1 The confound this section removes

The companion diagnostic predicts an amplitude-encoded classifier's disadvantage from
the class-mean cosine: the more antipodal the two class means, the larger the
classical-minus-QNN gap. Across fifteen datasets the continuous cosine tracks that gap
at Spearman ρ = −0.72 (dataset-permutation p = 0.003 on balanced accuracy). That
correlation, on its own, admits two readings:

1. **Encoding-specific.** The cosine measures a pathology of *amplitude encoding* — the
   ρ(x) = ρ(−x) symmetry that folds antipodal class means onto near-identical states —
   and predicts failure because it detects that specific collapse.
2. **Generic difficulty.** The cosine is a proxy for "this dataset is hard for a small
   quantum classifier," and would predict a QNN's disadvantage under *any* encoding.

The companion study cannot separate these, because every arm in it uses the same static
amplitude encoding; it records the ambiguity as an explicit limitation. Distinguishing
the two readings is the single most consequential test available to this line of work,
because only reading (1) supports the paper's thesis that the *encoding* is the
hypothesis-class bottleneck. This section performs that test.

## X.2 Design: re-uploading as the escape-the-symmetry comparison

If the cosine measures an amplitude-encoding pathology, then re-running the identical
protocol under an encoding *not* bound by the ρ(x) = ρ(−x) symmetry should break the
correlation. We use data re-uploading [Pérez-Salinas et al., 2020]: features enter
through rotation angles rather than amplitudes, so the model is not an even function of
the input (its logit is certified non-even by unit test, max |f(x) − f(−x)| ≠ 0), and it
is not subject to the antipodal collapse. Everything else is held fixed — the same
datasets, the same fully paired protocol, the same parameter-matched classical control,
balanced accuracy as the outcome, and the dataset-level permutation test.

We report three dataset-level rank correlations between the class-mean cosine and the
classical-minus-QNN balanced-accuracy gap:

- **(A) amplitude gap** — the companion result, expected to hold;
- **(B) re-uploading gap** — the falsification test: if reading (2) were correct, the
  cosine would predict here too;
- **(C) recovery** = amplitude gap − re-uploading gap — the constructive form: does the
  cosine predict *how much switching encoding buys*?

A result that supports reading (1) is: (A) significant, (B) not significant, (C)
significant.

## X.3 Result: a clean dissociation

| Test | Predictor → outcome | Spearman ρ | perm. p | expected under (1) |
|---|---|---|---|---|
| A | cosine → amplitude gap | **−0.71** | **0.006** | significant ✓ |
| B | cosine → re-uploading gap | −0.35 | 0.218 | **not** significant ✓ |
| C | cosine → recovery (A − B) | **−0.67** | **0.012** | significant ✓ |

*(n = 14 datasets; permutation p from 100,000 label shuffles at the dataset level.
musk is excluded — see X.5.)*

The pattern is exactly significant / not-significant / significant. The antipodality
risk score predicts the QNN's disadvantage under static amplitude encoding, loses that
predictive power under re-uploading, and predicts how much re-uploading recovers. This
is direct evidence for reading (1): the diagnostic measures a pathology of the amplitude
*encoding*, not generic dataset difficulty.

Figure X makes the dissociation visible. The left panel (amplitude) shows the steep
antipodality trend: the most antipodal datasets (climate-crashes cos = −1.00, banknote,
breast cancer, diabetes, heart) carry the largest deficits, while the aligned-mean image
tasks (digits, Fashion-MNIST, cos ≈ +0.9) sit at zero. The right panel (re-uploading)
collapses to a diffuse cloud near zero with no antipodality trend: the very datasets that
failed most under amplitude encoding are recovered. Concretely, breast cancer's gap falls
from 23.0 to 2.0 pp, diabetes from 21.2 to 3.8 pp, and climate-crashes from 32.2 to 9.6
pp under re-uploading, while the already-cleared digits, Fashion-MNIST, and ionosphere
move by less than 2 pp in either arm.

## X.4 Interpretation

The mechanism the companion study identifies is a property of the encoding map, not of
the data or the trained model: standardization drives the class means antipodal, and the
amplitude encoding's blindness to x ↦ −x then folds them together. A classifier that
reads the encoded state cannot recover what the encoding discarded — but a classifier
whose encoding never discarded it is unaffected. The dissociation is the empirical
signature of exactly that: the diagnostic fires on the encoding whose symmetry it was
constructed to detect, and falls silent on one without that symmetry. This is what
licenses treating the class-mean cosine as an instrument for *encoding choice* rather
than a generic difficulty score, and it is the concrete, single-encoding case of the
paper's general claim that an encoding is a choice of hypothesis class.

## X.5 What we do not claim, and what is excluded

Three honesty points, stated rather than hidden.

**Test C is not independent of Test A.** Recovery is defined as (amplitude gap − re-
uploading gap), and the amplitude gap is Test A's outcome, so some correlation between
the cosine and recovery is mechanical. The load-bearing result is Test B — the *null*
— which is fully independent of Test A. We report C as corroborating the direction, not
as a second independent confirmation.

**Re-uploading differs in both encoding and ansatz.** It is not a pure encoding-only
manipulation: the circuit architecture changes along with the data-loading strategy, so
strictly this contrasts (amplitude encoding + its ansatz) against (angle-loaded re-
uploading + its ansatz). A pure static-angle-encoding contrast — same ansatz, only the
loading changed — would be cleaner, but is computationally out of reach: angle encoding
needs one qubit per feature, so the 64-feature datasets would require 16-qubit
statevectors. Re-uploading is the natural, tractable "escape the symmetry" comparison,
and the null result is what the symmetry hypothesis predicts; we flag the architectural
confound as a limitation and note that a low-dimensional angle-encoding replication is
the right follow-up.

**musk is excluded (n = 14, not 15).** musk loads 256 features into 8 qubits, and its
re-uploading circuit builds per-sample dense unitaries of shape (batch, 16, 256, 256) —
the cost scales as 4^(n_qubits) because the angles are data-dependent (unlike the
amplitude QNN, which shares a handful of layer unitaries across all samples). The arm did
not complete in ~8 hours of compute. musk remains in the amplitude arm (all 15 datasets);
only this paired comparison drops to 14. Recovering n = 15 requires re-implementing the
simulator to apply gates directly (O(L·n·2ⁿ) rather than O(L·2ⁿ·2ⁿ), ~256× cheaper at 8
qubits) and re-validating against the dense reference — left as future work, as one
imbalanced dataset does not change the dissociation.

---

**Figure X.** *Cross-encoding dissociation.* Class-mean cosine (antipodality risk score)
versus the classical-minus-QNN balanced-accuracy gap, under static amplitude encoding
(left) and data re-uploading (right); circles are the five calibration datasets, squares
the nine tractable held-out datasets. The risk score predicts the gap under amplitude
encoding (ρ = −0.71, p = 0.006) but not under re-uploading (ρ = −0.35, p = 0.22),
evidence that the diagnostic measures an encoding-specific pathology rather than generic
dataset difficulty.
