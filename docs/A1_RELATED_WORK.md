# A1 — Related Work

This section situates our contribution — *a pre-training diagnostic for
amplitude-encoding failure, with A/B-evaluated symmetry-breaking remedies* —
against the encoding-expressivity, symmetry-failure, benchmarking-skepticism, and
trainability literatures. Throughout we are careful to separate the *mechanism*
(known, and in part concurrent theory) from our *contribution* (a practitioner
workflow plus empirical validation). Inline citations `[Author et al., YYYY]`
match `A1_REFERENCES.md` exactly. Two citations the coordinator's notes requested
are flagged there under CITATION ALERTS: an anchor whose title/authors we
corrected, and a "Pointing 2024" reference we could not locate and therefore do
not cite.

## (a) Encoding strategies and expressivity constraints

How classical data enters a quantum model is not a preprocessing detail; it fixes
the hypothesis class. The kernel view of quantum models makes this precise:
supervised quantum models that measure a fixed observable on a data-encoded state
are kernel methods, with the encoding determining the feature map and thus the
reproducing-kernel Hilbert space in which linear separation is attempted
[Schuld, 2021; Havlíček et al., 2019]. Under this lens the encoding *is* the
model's inductive bias, and a poor encoding cannot be repaired downstream by the
variational ansatz.

Three encoding families dominate practice. **Amplitude encoding** packs `2^n`
real features into the amplitudes of an `n`-qubit state — exponentially compact,
and for exactly that reason the default when feature dimension is large. **Angle
(product) encoding** writes features into single-qubit rotations, giving a
bounded-degree Fourier feature map. **Data re-uploading** interleaves data-loading
and trainable layers so a single qubit (or few qubits) can realise a universal
classifier by lifting the accessible function class to higher-degree multilinear
forms [Pérez-Salinas et al., 2020]. The trade-off is expressivity versus
robustness: encodings also determine which decision boundaries survive noise, and
robust encodings can be characterised explicitly [LaRose & Coyle, 2020]. Recent
work continues to argue that over-reliance on a *single* embedding limits fitting
capacity and proposes combining embeddings [Han et al., 2025]. Our diagnostic
lives one level up from all of these: it asks, *given a chosen amplitude
encoding and a specific dataset*, whether the encoded class means are already too
close to permit learning — before any circuit is trained.

## (b) The symmetry / parity failure mechanism

The specific failure our paper targets is now established theory, and honesty
about attribution is essential to our positioning.

**Wang et al. (2025)** prove the core mechanism for amplitude encoding. Their
Proposition 2 shows that i.i.d. zero-mean *symmetric* features
(`p(x_j) = p(−x_j)`) drive the average encoded state to the maximally mixed state
`I/2^n`, and note that standard z-score normalisation maps symmetric data into
exactly this regime. Their Proposition 3 extends this to binary classification:
when the two class-conditional feature densities are related by **reflection
through the origin** (antipodal class means), the *expected encoded states of the
two classes coincide*, `E_{x∼D_1}[ρ(x)] = E_{x∼D_2}[ρ(x)]`. Their Theorem 1 then
converts coincident encoded class means into a **loss lower bound** near the
random-guess floor `ln K` — a *loss barrier* that no optimiser can cross. (We note
in `A1_REFERENCES.md` that Prop 3 is printed with a sign typo, `−p_{2,j}(x)`,
which we read as the reflection relation `p_{1,j}(x) = p_{2,j}(−x)`.) The physical
root is that real amplitude encoding obeys `ρ(x) = ρ(−x)`, so an origin-symmetric
class geometry is invisible to it.

**Zając et al. (2026)** develop a concurrent and complementary theory from the
phase/interference side. Their equivalence theorem shows that real-valued
amplitude encoding composed with a data-independent unitary and measurement
reduces exactly to a classically realisable quadratic form; the restriction to
real amplitudes forces the **Berry connection to vanish** and collapses the
quantum Fubini–Study metric to the classical Fisher–Rao metric, so no
information-geometric excess (no genuine quantum advantage) is available. They
introduce phase-complexity and mode-mutual-information diagnostics, and argue that
**data re-uploading restores the missing structure** by violating the
data-independent-ansatz premise — for more than one layer the accessible function
class strictly exceeds the equivalence-theorem class. This dovetails with Wang
et al.: one line explains collapse via encoded-mean coincidence, the other via a
vanishing Berry connection, and both single out re-uploading as an escape.

**Our contribution is not the mechanism.** Wang et al. and (concurrently) Zając
et al. own the theory of *why* real amplitude encoding collapses antipodal,
z-scored classes. What none of them provide is a *practitioner-facing decision
procedure*. We contribute: (i) a **pre-training diagnostic** `T(ρ̄₀, ρ̄₁)` on the
empirical encoded class means, with a cheap cosine variant; (ii) a **two-sided
decision rule** — small `T` *and* high classical linear-probe accuracy jointly
imply NO-GO, distinguishing "the encoding killed a learnable problem" from "the
problem was never learnable"; (iii) three **symmetry-breaking remedies**
(constant-bias pad, positive-orthant scaling, data re-uploading) that are
*A/B-tested*, not merely proposed; and (iv) evidence that **post-remedy `T` ranks
the remedies**. In short, prior/concurrent work states the theorem; we turn it
into a diagnostic and an evaluated workflow. The re-uploading remedy in particular
is a direct empirical instantiation of the escape route both theory papers
identify [Pérez-Salinas et al., 2020; Zając et al., 2026].

## (c) QML benchmarking skepticism and negative results

Our paper is, at heart, an honest negative-then-remedy result, and it inherits a
recent culture of benchmarking skepticism. **Bowles et al. (2024)** systematically
benchmarked twelve popular QML models across many binary tasks and found that
out-of-the-box classical models generally win, and — tellingly — that *removing
entanglement* often left performance unchanged, casting doubt on "quantumness" as
the operative ingredient at these scales. This is exactly the environment in
which a diagnostic that flags *predictable* encoding failure is valuable: many
reported QML disappointments may be encoding-collapse artefacts rather than
statements about quantum learning per se. Relatedly, generalization in QML does
not behave classically — state-of-the-art models can memorise random labels, so
VC/Rademacher-style bounds are the wrong lens [Gil-Fuster et al., 2024]. Our
synthetic sweep is designed in this spirit: a classical control that stays flat
while QNN accuracy rises monotonically in `T` isolates the encoding effect from
generic model capacity, and our paired statistics on five real datasets report
effect sizes honestly rather than headline wins.

## (d) Diagnostics and trainability — distinguishing loss barriers from plateaus

There are two very different ways a variational quantum classifier can fail to
learn, and conflating them is a common error. The first is the **barren plateau**:
for wide, expressive, randomly-initialised circuits the loss gradient vanishes
exponentially in the number of qubits, so training *stalls* even though a good
minimum may exist [McClean et al., 2018; Cerezo et al., 2021]. This is a
*trainability* pathology of the optimisation landscape. The second — the failure
we diagnose — is a **symmetry-induced loss barrier**: the encoded class means
coincide, so the optimal achievable loss is itself bounded away from zero
[Wang et al., 2025]. Here the landscape may be perfectly trainable; there is
simply nothing to find. The distinction is operationally sharp and we exploit it:
on our datasets the observed gradients are **healthy** (no plateau signature),
yet performance is floored — evidence that the barrier is encoding-symmetry, not
gradient vanishing. Our two-sided rule encodes this directly, pairing the encoded
diagnostic `T` with a classical linear probe so that a NO-GO verdict means "the
signal exists classically but the encoding erased it," which no plateau test
delivers. Expressivity/trainability trade-off results [Abbas et al., 2021] and
the foundational quantum state-discrimination bounds that ultimately govern how
distinguishable two encoded class means can be [Helstrom, 1969; Holevo, 1973]
frame why coincident means are a hard information-theoretic wall rather than an
optimisation nuisance. Early demonstrations of trainable quantum classifiers on
near-term hardware [Farhi & Neven, 2018] motivate why practitioners reach for
these models in the first place, and thus why a cheap pre-training screen matters.

## (e) Positioning — what none of the above provide

The kernel and encoding literature explains that the encoding fixes the
hypothesis class but does not tell a practitioner, dataset in hand, whether *this*
amplitude encoding has already collapsed *these* classes. The symmetry-failure
theory [Wang et al., 2025; Zając et al., 2026] proves the collapse and identifies
re-uploading as an escape, but stops at the theorem: no cheap pre-training test,
no two-sided go/no-go rule, no head-to-head validation of remedies, and no
demonstration that a diagnostic *ranks* the fixes. The benchmarking-skepticism
work [Bowles et al., 2024; Gil-Fuster et al., 2024] tells us to distrust
headline QML wins but offers no mechanism to *attribute* a given failure. The
trainability literature [McClean et al., 2018; Cerezo et al., 2021] characterises
the *other* failure mode and, if anything, risks misdiagnosing symmetry barriers
as plateaus. Our contribution is precisely the missing operational layer: a
pre-training diagnostic (with a cheap cosine variant and a two-sided decision
rule) that separates symmetry-induced loss barriers from both generic
unlearnability and barren plateaus; three A/B-tested symmetry-breaking remedies;
a controlled synthetic sweep with a flat classical control and QNN accuracy
monotone in `T`; paired statistics on five real datasets; and evidence that
post-remedy `T` ranks the remedies. We operationalize a known mechanism into a
workflow a practitioner can actually run before training a single circuit.
