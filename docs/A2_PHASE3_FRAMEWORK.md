# A2 Phase 3 — the group-indexed framework

Status: **3A and 3B complete (2026-08-11)**; 3C (prospective, pre-registered design-principle
demonstration) and 3D (related-work positioning) outstanding.

Code: `src/qnn_vs_classical/group_diagnostics.py`, `scripts/group_indexed_diagnostic.py`.
Artifacts: `outputs/a2_phase3/` (`group_indexed_diagnostic_svd8.{csv,json}`,
`phase3_merged_svd8.csv`).

---

## 3A. The instrument, and its reduction to A1

A1's diagnostic is written in terms of input vectors (class-mean cosine, class-mean trace
distance on amplitude-normalized rows), so as stated it does not transfer to another
encoding. The general object is defined on the encoded states instead. For an encoding
`E : x -> rho_E(x)`,

    rho_c(E) = E_{x ~ P_c}[rho_E(x)],    T_E = (1/2) || rho_0(E) - rho_1(E) ||_1 .

**Reduction (verified, exact).** For amplitude encoding `rho_E(x) = psi psi^T` with
`psi = x/||x||`, so `rho_c` is the class second-moment matrix and `T_E` *is* A1's `T`.
Measured across all 12 datasets: `reduction_max_abs_error = 0.0` (bitwise identical). A1's
15-dataset evidence therefore reads as the `G = Z_2` case of this instrument, not as
separate work.

**The group is recovered, not assumed.** `T_E` is a functional of `rho_E` alone, so it is
automatically invariant under any `g` with `rho_E(g.x) = rho_E(x)`. Measured response of
`T_E` to two group actions (max over 12 datasets):

| action | amplitude | angle |
|---|---|---|
| encoding's own group | 2.2e-16 | 1.7e-16 |
| sign flip `x -> -x` | **0.0 (exact)** | **0.397** (median 0.179) |

`G_amplitude = {+1,-1}` (extended by positive rescaling, which normalization removes);
`G_angle = (2 pi Z)^d`, per-feature shifts — a single `x_j -> x_j + 2 pi` negates both
amplitudes of qubit `j`, a global phase on the product state. `G_angle` contains **no
reflection through the origin**, since `x -> -x` flips each qubit's `sin` component
independently, which is not a global phase for `d >= 2`.

That structural difference is exactly what Phase 2 detected behaviourally. Here it is
demonstrated with no training at all.

## 3B. Ceiling per encoding, and the encoding-attributable gap

A model reading per-qubit `Z` expectations computes `<Z_q> = psi^T A_q psi`, linear in
`rho_E(x)`; the achievable class is the RKHS of the quadratic kernel
`k(x,x') = <psi(x), psi(x')>^2` — for amplitude, exactly the class Zając's Theorem 4.1
identifies. `invariant_probe_*` fits that class per encoding (SVC on the precomputed
quadratic kernel, `C` selected by 5-fold CV on the training split, since a ceiling must be
the *best* member of the class; at default `C` the probe underfits to chance on three
datasets and produces spurious "violations").

**Ceiling holds.** Trained QNN test balanced accuracy vs its own encoding's probe, 24
model-dataset cells: 4 exceedances, all ≤ 2.9 pp (CV/test noise), none structural.

**The ceiling *difference* is a new instrument.** Define
`probe_advantage = probe_angle - probe_amplitude`. It requires no QNN training and, in the
train-split-only form (5-fold CV balanced accuracy, test split never touched), no held-out
data either. Dataset-level Spearman, n = 12, SVD-8 arm:

| relation | rho | p | expected |
|---|---|---|---|
| vs **amplitude** gap | **+0.816** | 0.0012 | significant ✓ |
| vs **angle** gap | −0.203 | 0.53 | **not** significant ✓ |
| vs recovery (amp − angle gap) | +0.641 | 0.025 | significant ✓ |

Paired Wilcoxon `probe_angle > probe_amplitude`: p = 0.027 (11/12 non-negative).
The split-scored variant is stronger still (+0.853 / +0.713, Wilcoxon p = 0.00098) but
shares the test split with the QNN gap, so **the train-only numbers above are the reported
result**.

**This repairs the Phase 2b Test A failure.** On this same ansatz-controlled SVD-8 arm the
cosine gave rho = −0.368, p = 0.24 (n.s.) — the known weakness of Phase 2b. The
group-indexed ceiling difference recovers the full sig / not-sig / sig dissociation on data
where A1's `Z_2`-specific surrogate does not. Interpretation: truncating to 8 components
breaks the cosine because it is a *first-moment* surrogate for a second-moment quantity;
the ceiling difference measures the encoding-attributable component of the gap directly.

## Honest limitations

- n = 12, retrospective. These datasets and both trained arms already existed; this is a
  post-hoc instrument fitted to explain them. It is **not** the pre-registered prospective
  test — that is 3C and is still owed.
- `collision_z2` (the `Z_2` design-principle statistic, `max(0, -cos)`) correlates with
  `probe_advantage` at only rho = 0.515, p = 0.087 (n.s.). The *ceiling* form of the
  principle works; the cheap cosine form of it does not, at SVD-8.
- `musk` excluded for parity with Phase 2; `banknote`/`blood_transfusion` have fewer than 8
  features and are absent from the SVD-8 arm.
- Angle states are materialized densely (`2**d` amplitudes), so the probe is tractable only
  at reduced width.

## Remaining Phase 3 work

- **3C (prospective).** Construct synthetic datasets where the principle *predicts* which
  encoding wins; OSF-timestamp predictions **before** running. Do not reuse any dataset
  above.
- **3D.** Position against geometric/equivariant QML: symmetry there is imposed at the
  *ansatz*; the claim here is that the binding constraint sits at the encoding, and
  ansatz-level equivariance cannot recover what the encoding already discarded.
