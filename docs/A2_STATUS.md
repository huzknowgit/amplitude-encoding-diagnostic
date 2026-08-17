# A2 — status board

Updated 2026-08-17. One line per phase; the detail lives in the linked docs.

| phase | state | evidence |
|---|---|---|
| 0 — bank A1 | **blocked on user** | needs affiliation / ORCID / email / funding, public repo + Zenodo DOI |
| 1A — theory | done (demoted) | lit check found Zając Thm 4.1 stronger; see plan §10 |
| 1B — null-calibrated `T` | done, **negative** | `outputs/a1_expanded/null_calibrated_*` |
| 1B' — ΔT instrument | done, **negative** | `outputs/a1_expanded/symmetry_cost_*` |
| 2 — cross-encoding dissociation | **done, headline** | `docs/A2_PHASE2_CROSSENCODING.md`, n=14 |
| 2b — ansatz-controlled angle arm | done, partial | Test A fails at SVD-8; `outputs/a2_angle/` |
| 3A — group-indexed diagnostic | **done** | `docs/A2_PHASE3_FRAMEWORK.md`; reduction exact (0.0) |
| 3B — per-encoding ceiling | **done** | ceiling holds; `probe_advantage` repairs 2b's Test A failure |
| 3C — prospective pre-registered test | **done, 4/5 pass** | registered `9096da8`; `docs/A2_PHASE3C_RESULTS.md` |
| 3D — related work | done | `docs/A2_RELATED_WORK.md` |
| refs — A2 references | **done, coverage pass clean** | `scripts/verify_references.py`: 10 entries, 0 dangling, 0 orphan |
| manuscript — draft | **complete**, all sections written against measured results | `docs/A2_MANUSCRIPT.md` |
| manuscript — figures | **done, 4 figures + Table 1** | `scripts/make_figures.py` → `docs/figures/`, `docs/tables/` |
| 4 — 33 datasets | **DONE, 30/30** | arm complete; probe complete; see the n=30 outcome below |
| 4 — shot noise | **DONE, 60/60 cells** | `outputs/a2_phase4/shot_noise_svd8.csv` |
| 4 — multiclass | **DONE, 8/8 cells** | `outputs/a2_phase4/multiclass_arm.csv` |
| 4 — hardware | **blocked on user** | circuits built and verified; needs an IBM Quantum account |
| claim verification | **31 claims, 0 mismatches** | `scripts/verify_manuscript_claims.py` |

## The n = 30 outcome (2026-08-14) — recorded per the pre-commitment

The scale test ran. Reporting it as promised, including the leg that failed.

| leg | n = 12 | n = 30 | pre-registered |
|---|---|---|---|
| vs amplitude gap | +0.816 (p = .0012) | **+0.786 (p < .0001)** | sig + positive — **held** |
| vs angle gap | −0.203 (p = .53) | **−0.363 (p = .0487)** | NOT sig — **failed** |
| vs recovery | +0.641 (p = .025) | **+0.680 (p < .0001)** | sig + positive — **held** |

Structural claims held exactly at n = 30: `reduction_abs_error` max **0.0**, own-group
invariance ~1e-16, sign flip moves `T_angle` (median 0.166) and `T_amplitude` by exactly 0.

**The properly specified test is decisive.** Comparing the two dependent correlations rather
than eyeballing two p-values (`scripts/correlation_difference_test.py`): difference **+1.148**,
bootstrap 95% CI **[+0.661, +1.501]** excluding zero, p < 1e-4 over 10,000 dataset resamples;
Williams t(27) = 6.243, p = 1e-6. The instrument predicts the amplitude gap **significantly
more strongly** than the angle gap.

**How this must be written up.** The pre-registered null failed — say so plainly. The
difference test does not rescue that prediction; it establishes a different, better-specified
claim, and it is the analysis the referee prescribed. Both belong in the paper. One further
caveat to state in the text and label as **post-hoc**: `probe_advantage` is *defined* as
`probe_angle − probe_amplitude`, so it contains a term measuring the angle ceiling; expecting
a clean null against the angle gap was a poorly-specified prediction, and the negative sign
(higher angle ceiling → smaller angle gap) is directionally consistent with the thesis. That
reasoning was derived after seeing the result and must never be presented as prospective.

## What is blocked on the user, and why

**Hardware run.** `src/qnn_vs_classical/hardware_export.py` builds the trained model as a
Qiskit circuit and `tests/test_hardware_export.py` verifies it reproduces the project
simulator to ~1e-6. What is missing is only the submission: that needs an IBM Quantum
account and API token, which is the user's credential to supply and use. Nothing else in
Phase 4 depends on it.

**A1 banking (Phase 0).** Author metadata and the Zenodo DOI cannot be invented.

## Running the arms on Kaggle (preferred — survives the laptop being off)

See `kaggle/README.md`. Build the bundle, upload it once as a private dataset, import
`kaggle/a2_phase4_runner.ipynb`, and use **Save & Run All (Commit)**. Each subsequent commit
must attach the previous version under **+ Add Input → Notebook Output**, or the run restarts
from zero instead of resuming.

```bash
python kaggle/make_kaggle_bundle.py
```

## Re-running the arms (all three are complete; kept for reproduction)

All three scripts write incrementally, skip completed work, and accept `--max-seconds` to
stop cleanly under a session cap. Because they skip what is already done, re-running them
against the committed outputs is a no-op — delete the relevant CSV first to force a rebuild:

```bash
python scripts/run_angle_encoding_arm.py --mode svd --components 8
```

```bash
python scripts/run_shot_noise_arm.py --components 8
```

```bash
python scripts/run_multiclass_arm.py
```

The 33-dataset arm is the long pole: 18 new datasets x 2 encodings x 10 seeds, several of
them an order of magnitude larger than the original suite. Expect many hours. It was run on
Kaggle across several sessions; the multiclass arm is the shortest of the three.

## Analysis: complete

All four items previously listed here are done. For the record of what they returned:

1. The dissociation was recomputed at n = 30 and **does not replicate** as the three-part
   pattern; the verdict was reported rather than restricted back to n = 12, and the
   correlation-difference test replaced it. See the n = 30 section above.
2. The shot-noise arm survives both conditions (max per-cell deviation 0.066; Wilcoxon vs
   exact p = 0.85 and p = 0.36), and the exact-calibrated diagnostic still predicts the noisy
   gaps (amplitude ρ = +0.758 / +0.749 / +0.758).
3. No multiclass model exceeds its encoding's ceiling at K = 3 or K = 10 (largest QNN minus
   probe = −0.024, across all eight cells).
4. §5.5 is written from measured results, and §5.1–5.3 were rewritten against n = 30. The A1
   self-citation remains pending A1's venue (Phase 0).

To regenerate everything from the committed artifacts:

```bash
python scripts/make_figures.py
```

```bash
python scripts/verify_manuscript_claims.py
```

## What is actually left

Nothing here is blocked on compute; the arms are finished.

1. ~~`docs/A2_REFERENCES.md` completeness pass~~ — **done 2026-08-17**, clean; see that file's
   coverage section. Two smaller things it surfaced and did *not* resolve: confirm whether
   Schuld (2021) now has a journal version, and revisit the two Schuld-2021 entries if the
   target venue uses bare `Author (year)` citations.
2. **The A1 blocking edit.** A1 still needs the §2 paragraph distinguishing its
   dataset × encoding score from Zając's encoding-intrinsic scores. A1 should not be
   submitted without it, and A2's self-citation waits on A1's venue.
3. **Phase 0 banking** — blocked on the user (below).
4. **Hardware run** — blocked on the user (below). §5.5 currently reports it as *not
   performed*, which is honest and complete as written; supplying it is a venue decision for
   npj, not a correctness one.

## Standing honesty commitments

- Phase 3C P5 failed as registered; the floor-relative repair is post-hoc and is labelled
  that way wherever it appears.
- Phase 2b Test A failed; §10.4d (re-uploading, n=14) remains the headline, with 2b as
  ansatz-controlled corroboration that reports its own failure plainly.
- Phase 3B is retrospective on arms that already existed; only 3C is prospective.
- The shot-noise models use a straight-through gradient estimator, which is optimistic
  relative to hardware parameter-shift. Disclosed in `models_noisy.py`.
- The n = 30 rewrite **withdrew** the claim that the cosine fails at SVD-8. It was an n = 12
  power artifact; at n = 30 the cosine gives ρ = −0.481 (p = 0.007). The ceiling probe is
  preferred because it is stronger, not because the cosine broke. Do not let the old framing
  creep back in.
- The paired recovery claim **weakened badly** at scale — Wilcoxon p = 0.164, 15/30 datasets,
  versus p = 0.016 and 9/12 at n = 12. Swapping the encoding is not a general remedy. This is
  reported as the paper's most useful negative result (§5.2, Figure 2), not minimised.
- Raw `T_E` is dead as a predictor at n = 30 (ρ = −0.018, p = 0.93). The ceiling probe leads
  because of this, and it corroborates the P5 failure.
- The manuscript figures are generated from the committed CSVs by `scripts/make_figures.py`;
  no figure number is hand-entered. Regenerate rather than editing a figure by hand.
