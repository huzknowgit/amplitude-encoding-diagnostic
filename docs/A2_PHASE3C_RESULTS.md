# A2 Phase 3C — results against the pre-registration

Predictions were registered in `docs/A2_PHASE3C_PREREGISTRATION.md` at commit `9096da8`,
**before** `scripts/run_phase3c_prospective.py` was executed for the first time. Results:
`outputs/a2_phase3c/{phase3c_runs.csv,phase3c_summary.json}`. 10 seeds per family.

## Outcome table

| family | amplitude QNN | angle QNN | angle − amp | Wilcoxon | probe_advantage | `T_amp` | `T_angle` |
|---|---|---|---|---|---|---|---|
| `antipodal` | 0.514 | 0.999 | **+0.484** | p = 0.0020 | +0.509 | 0.061 | 0.968 |
| `shifted_2pi` | 0.937 | 0.492 | **−0.445** | p = 0.0020 | −0.449 | 0.243 | 0.160 |
| `generic` | 0.998 | 0.999 | +0.001 | p = 1.00 | +0.000 | 0.813 | 0.960 |

## Scoring

**P1 (antipodal → angle wins). PASS.** Amplitude 0.514 (registered ≤ 0.60), angle 0.999
(registered ≥ 0.85), paired Wilcoxon p = 0.0020.

**P2 (shifted_2pi → *amplitude* wins). PASS.** This was the load-bearing prediction — the
reversal. Angle 0.492 (registered ≤ 0.60), amplitude 0.937 (registered ≥ 0.85), p = 0.0020.
The framework predicted, in advance, that the encoding with the *larger* register and the
better track record on the real-data arms would be the one that fails, on a task built so
that the collision sits in *its* group. It did.

**P3 (generic → no material difference). PASS, but a weak control.** |difference| = 0.001
(registered < 0.05), Wilcoxon p = 1.00. Registered caveat, restated: both encodings score
≈ 0.999 here, so the null is obtained at ceiling. It rules out a gross confound from qubit
count or parameter count, but a harder `generic` family would be a stronger control. This is
a limitation of the design, not a post-hoc reinterpretation.

**P4 (the diagnostic calls it in advance). PASS.** `probe_advantage` = +0.509 on `antipodal`
(registered > +0.10), −0.449 on `shifted_2pi` (registered < −0.10), +0.000 on `generic`
(registered |·| < 0.05). Sign correct in all three families, computed from the training
split with no QNN training.

**P5 (structural claim about `T_E`). FAILED as registered.** Registered: `T_angle` < 0.10 on
`shifted_2pi` and `T_amplitude` > 0.30. Observed 0.160 and 0.243. Both halves miss.

## P5: what went wrong, flagged as post-hoc

The registered thresholds were absolute. They should not have been: the trace distance
between two empirical class-mean densities has a **positive finite-sample floor** that grows
with the Hilbert-space dimension, and the two encodings do not share a dimension here
(amplitude uses 3 qubits, angle 8). A collapsed `T` in a 256-dimensional space is not a small
number in absolute terms.

Measured floor (mean over 5 seeds × 10 within-class label permutations, computed *after*
seeing the P5 failure):

| family | encoding | observed `T` | shuffled-label floor |
|---|---|---|---|
| `antipodal` | amplitude | 0.053 | 0.062 |
| `antipodal` | angle | 0.962 | 0.216 |
| `shifted_2pi` | amplitude | 0.241 | 0.045 |
| `shifted_2pi` | angle | **0.160** | **0.162** |
| `generic` | amplitude | 0.816 | 0.067 |
| `generic` | angle | 0.959 | 0.215 |

Relative to its own floor the structural claim holds exactly: the two collapse cells
(`antipodal`/amplitude, `shifted_2pi`/angle) sit *at* the floor, within one standard
deviation, and the four non-collapse cells sit far above it. The mechanism is confirmed; the
pre-registered *operationalization* of it was not.

Two honest consequences, and one connection worth stating:

- P5 is reported as a failed prediction. The floor-relative version is post-hoc and is
  labelled as such wherever it appears; it does not inherit the prospective status of P1–P4.
- This is the same dimension-dependence of raw `T` that A1 §6.2.1 already concedes, showing
  up again. It is a further argument for making the *ceiling probe*, not `T`, the reported
  instrument — the probe is an accuracy and so is dimension-comparable by construction, which
  is why P4 passed where P5 failed.
- The label-permutation null failed in Phase 1B as a way to *rank* datasets by `T`, and works
  here as a way to detect *collapse to floor*. Those are different jobs, and the Phase 1B
  negative does not contradict this use.

## Bottom line

Four of five registered predictions passed, including the reversal that the framework could
most easily have failed. The design principle has directional predictive content: it names
which encoding wins, in advance, on tasks built to collide with either group. The failure is
in the `T`-based operationalization, not the principle, and it points at the instrument the
rest of Phase 3 already prefers.
