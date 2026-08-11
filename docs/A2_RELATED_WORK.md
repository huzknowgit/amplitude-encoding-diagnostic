# A2 — Related Work and Positioning (Phase 3D)

This section situates A2's contribution — *the encoding as a choice of hypothesis class,
made operational as a group-indexed diagnostic that predicts which datasets fail under which
encoding* — against four literatures: encoding-expressivity theory, geometric/equivariant
QML, encoding-intrinsic diagnostics, and the companion paper A1. Citation keys follow
`A1_REFERENCES.md`; new keys are flagged as **NEW** and must be added there before
submission.

## (a) Encoding fixes the hypothesis class — known, and not our claim

That the data-loading map determines the accessible function class is settled. Quantum models
measuring a fixed observable on an encoded state are kernel methods, with the encoding fixing
the feature map and hence the RKHS [Schuld, 2021; Havlíček et al., 2019]. For angle encoding
the resulting class is characterised exactly: the model computes a truncated Fourier series
whose accessible frequencies are set by the encoding Hamiltonian's spectrum, with the ansatz
controlling only the coefficients [Schuld, Sweke & Meyer, 2021]. For real amplitude encoding
with a data-independent unitary and computational-basis measurement, the class collapses to
classical quadratic forms in the input [Zając et al., 2026, Thm 4.1].

We adopt these results rather than compete with them. A2's Phase 3B ceiling probe is fitted
in exactly the class Theorem 4.1 identifies (RKHS of `k(x,x') = <psi,psi'>^2`), which is why
the trained models sit at or below it. **What this literature characterises is an encoding in
isolation. It does not say which *datasets* a given encoding will fail on** — and that
interaction is A2's object.

## (b) Geometric and equivariant QML — the same word, a different layer

Geometric QML builds symmetry into the *ansatz*: given a known label symmetry `S`, one
constructs equivariant gates so the model is `S`-invariant by design, improving sample
complexity and trainability [Larocca et al., 2022; Meyer et al., 2023; Nguyen et al., 2024].
Symmetry there is a **resource deliberately imposed to help**.

A2 inverts this. The encoding already carries an invariance group `G_E` that the practitioner
did not choose and typically does not know is there — `G_amplitude = {+1,-1}`,
`G_angle = (2 pi Z)^d` (Phase 3A, recovered from data rather than assumed). Symmetry here is
a **constraint accidentally imposed that hurts**, whenever `G_E` collides with the label
structure.

The two layers are not interchangeable, and the direction of the argument matters:

> **Ansatz-level equivariance cannot recover what the encoding discarded.** Every operation
> downstream of state preparation — variational layer, measurement, POVM, multi-copy or
> adaptive protocol, classical post-processing — is a function of `rho_E(x)` alone. If
> `rho_E(g.x) = rho_E(x)` for `g in G_E`, then any such pipeline `D` satisfies
> `D(g.x) = D(x)`. The achievable accuracy is therefore ceilinged by the best `G_E`-invariant
> classifier, and no choice of ansatz — equivariant or otherwise — moves that ceiling.

This is the group-indexed form of A2's decoder no-go (Phase 1). Its practical content is a
prescription geometric QML does not supply: **check the encoding's group against the task
before designing the ansatz**, because ansatz design operates strictly inside a ceiling the
encoding has already set. Phase 3B measures that ceiling per encoding and confirms trained
models sit at it (4/24 exceedances, all ≤ 2.9 pp).

We claim no priority on the observation that symmetry constrains quantum models. The
contribution is locating the *binding* constraint at the encoding layer, making it measurable
without training, and showing the measurement predicts outcomes.

## (c) Encoding-intrinsic diagnostics — the missing argument is the dataset

The closest existing instruments are Zając et al.'s phase complexity `C[Phi]` and mode-wise
mutual information `I[Phi]`, validated on four toy tasks. These are functions of the encoding
alone. That is precisely their limit: **an encoding-only score assigns one number to
amplitude encoding and therefore cannot rank datasets**, yet the observed failures are
dataset-conditional — under amplitude encoding the QNN loses by 23 pp on breast cancer and
ties on digits, with the encoding held fixed.

A2's instrument takes both arguments. `T_E` and the ceiling probe are functionals of
`rho_E` *under the class-conditional data distributions*, so they vary across datasets at
fixed encoding and across encodings at fixed dataset. Phase 3B shows the latter variation is
the predictive one: `probe_advantage = probe_angle - probe_amplitude`, computed with no
training and from the training split only, gives rho = +0.816 (p = 0.0012) against the
amplitude-encoding gap, rho = -0.203 (n.s.) against the angle gap, and rho = +0.641
(p = 0.025) against recovery.

## (d) Relation to A1 — strict generalization, verified

A1 [this group, companion paper] contributes a pre-training diagnostic for amplitude
encoding, a two-sided go/no-go rule, and A/B-tested symmetry-breaking remedies, on the
mechanism established by [Wang et al., 2025] and [Zając et al., 2026]. Its quantities are
written in input-space terms and do not transfer to other encodings as stated.

A2 restates the diagnostic on the encoded states, `T_E = 1/2 ||rho_0(E) - rho_1(E)||_1`, and
verifies that for amplitude encoding it reproduces A1's `T` **exactly** (max absolute error
0.0 across 12 datasets). A1's 15-dataset evidence is therefore the `G = Z_2` instance of A2's
instrument, cited as such rather than repeated. Two things are genuinely new. First, the
group is *recovered* from the encoding rather than assumed, so the framework extends to
encodings whose invariance is not obvious. Second, the ceiling difference succeeds where A1's
surrogate fails: on the ansatz-controlled SVD-8 arm the class-mean cosine gives rho = -0.368
(p = 0.24), because it is a first-moment surrogate for a second-moment quantity and rank
truncation breaks it, while the ceiling difference recovers the full dissociation.

## (e) Benchmarking skepticism — what A2 adds

Systematic benchmarking finds classical models generally win at these scales, and that
removing entanglement often changes nothing [Bowles et al., 2024]; generalization in QML does
not follow classical capacity bounds [Gil-Fuster et al., 2024]. This literature establishes
that reported QML disappointments deserve scrutiny but offers no way to **attribute** a given
failure. A2 supplies attribution with a falsifiable signature: a failure caused by the
encoding must disappear when the encoding's group stops colliding with the task, and must
persist under ansatz changes that leave the group intact. Phase 2 and 2b test exactly this
contrast on real data; Phase 3C tests it prospectively, including a pre-registered prediction
that amplitude encoding *wins* where the collision is built into the angle encoding's group
instead.

## (f) Positioning — what none of the above provide

Encoding-expressivity theory characterises encodings in isolation. Geometric QML reasons
about symmetry at the ansatz, where it is a chosen resource rather than an inherited
constraint, and does not address what the encoding has already removed. Encoding-intrinsic
diagnostics cannot be dataset-conditional by construction. Benchmarking skepticism motivates
attribution without providing it. A1 solves the `G = Z_2` case in input-space terms.

A2's contribution is the missing layer: a group-indexed instrument, defined on the encoded
states so it transfers across encodings, whose invariance group is recovered rather than
assumed; a per-encoding ceiling that trained models are shown to sit at; a no-go establishing
that no downstream design — including equivariant ansätze — can exceed it; and evidence, both
retrospective (Phase 2, 2b, 3B) and pre-registered prospective (Phase 3C), that the
instrument predicts *which datasets fail under which encoding* before any circuit is trained.

---

**NEW citation keys required in `A1_REFERENCES.md`:** Larocca et al. 2022 (PRX Quantum
3.030341); Meyer et al. 2023 (PRX Quantum 4.010328); Nguyen et al. 2024 (PRX Quantum
5.020328); Schuld, Sweke & Meyer 2021 (PRA 103.032430).
