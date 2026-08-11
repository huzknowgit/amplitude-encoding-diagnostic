# A2 Phase 3C — pre-registration

**Registered 2026-08-11, before any model in this experiment was run.** The commit that
introduces this file also introduces the generator
(`src/qnn_vs_classical/datasets/group_collision.py`) and the runner
(`scripts/run_phase3c_prospective.py`) in their final form, with all generator parameters
frozen in the module rather than exposed as flags. The commit hash is the timestamp; results
land in a *later* commit. If any prediction below fails, it is reported as a failure and the
framework claim is weakened accordingly — no post-hoc respecification of families,
parameters, or metrics.

## Hypothesis

An encoding `E` is lossy on a task exactly to the extent that some element of its invariance
group `G_E` maps one class onto the other. The groups differ:
`G_amplitude = {+1,-1}` (reflection through the origin); `G_angle = (2 pi Z)^d` (per-feature
`2 pi` shifts). So the principle is falsifiable in the way a vague "encodings matter" claim
is not — it must predict a **reversal**, not a uniform ranking.

## Design

Three synthetic families, `d = 8`, 300 per class, noise scale 0.6, 10 seeds, 70/30 stratified
split. No standardization (mean-centering would force the class means antipodal by
construction). Protocol frozen to the Phase 2b arm: 80 epochs, Adam 0.03, batch 16, 5 layers,
parameter-matched `ClassicalTinyNN` control fitted separately per arm.

| family | construction | group element that collides |
|---|---|---|
| `antipodal` | class 1 = reflection of class 0 through origin | `x -> -x` ∈ `G_amplitude` |
| `shifted_2pi` | class 1 = class 0 + `2 pi` on every feature | translation ∈ `G_angle` |
| `generic` | orthogonal mean shift, class means at positive cosine | neither |

## Predictions

Primary outcome is mean QNN test balanced accuracy over 10 seeds. "Wins" means a higher mean
with paired Wilcoxon across seeds at p < 0.05.

**P1 (antipodal).** Angle wins. Amplitude QNN ≤ 0.60; angle QNN ≥ 0.85.

**P2 (shifted_2pi) — the reversal, load-bearing.** *Amplitude* wins. Angle QNN ≤ 0.60;
amplitude QNN ≥ 0.85. This is the prediction most likely to fail and the one the framework
should be judged on: a framework that only ever ranks angle above amplitude explains nothing.

**P3 (generic).** No material difference: |mean difference| < 0.05, and the paired Wilcoxon
is not significant at p < 0.05.

**P4 (the diagnostic calls it in advance).** `probe_advantage = probe_angle -
probe_amplitude`, computed from the training split with no QNN training, has the sign of the
outcome in every family: `> +0.10` for `antipodal`, `< -0.10` for `shifted_2pi`,
`|·| < 0.05` for `generic`.

**P5 (structural).** `T_amplitude ≈ 0` on `antipodal` (< 0.10) while `T_angle` stays high
(> 0.30); `T_angle ≈ 0` on `shifted_2pi` (< 0.10) while `T_amplitude` stays high (> 0.30).
This is a claim about the encoded states alone and involves no learning.

## Kill criteria

- **If P2 fails** — angle matches or beats amplitude on `shifted_2pi` — the design principle
  does not have the directional content claimed for it. The framework degrades from "predicts
  which encoding wins" to "amplitude encoding has a specific known weakness", which is A1's
  result and not an npj-scale contribution. Report as such.
- **If P4 fails while P1–P3 hold**, the principle is sound but `probe_advantage` is not the
  instrument that operationalizes it; report the mechanism without the predictive claim.
- **If P3 fails** (a large difference with neither group colliding), the encodings differ for
  reasons outside the framework — a confound (qubit count, parameter count, trainability),
  and the cross-encoding comparisons in Phase 2/2b inherit that confound. This would be the
  most damaging outcome and must be reported prominently.

## Known limitations, registered in advance

- Synthetic data constructed to exhibit the mechanism; this tests that the principle has
  directional predictive content, not that the mechanism is common in real data. The real-data
  evidence is Phase 2/2b/3B and is separate.
- The angle arm uses 8 qubits against amplitude's 3, so parameter counts differ; the
  parameter-matched classical control per arm is what makes the comparison interpretable, and
  `generic` (P3) is the control for the confound.
