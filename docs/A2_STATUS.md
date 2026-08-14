# A2 — status board

Updated 2026-08-11. One line per phase; the detail lives in the linked docs.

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
| refs — A2 references | done | `docs/A2_REFERENCES.md` (4 geometric-QML keys verified live 2026-08-12) |
| manuscript — draft | §§1–4, 5.1–5.4, 6–7 written; 5.5 placeholder | `docs/A2_MANUSCRIPT.md` |
| 4 — 33 datasets | **DONE, 30/30** | arm complete; probe complete; see the n=30 outcome below |
| 4 — shot noise | apparatus done, **run in flight** | `outputs/a2_phase4/shot_noise_svd8.csv` |
| 4 — multiclass | apparatus done, **run in flight** | `outputs/a2_phase4/multiclass_arm.csv` |
| 4 — hardware | **blocked on user** | circuits built and verified; needs an IBM Quantum account |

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

## Resuming locally

All three scripts write incrementally, skip completed work, and accept `--max-seconds` to
stop cleanly under a session cap, so they can be re-run verbatim after any interruption:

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
them an order of magnitude larger than the original suite. Expect many hours. The
multiclass arm has no resume support and restarts from the top; it is the shortest of the
three.

## Analysis still owed once the runs land

1. Recompute the three-part dissociation at n = 33 — now a two-command flow:

   ```bash
   python scripts/group_indexed_diagnostic.py --components 8 --probe
   python scripts/analyze_phase4_dissociation.py
   ```

   `analyze_phase4_dissociation.py` merges the arm gaps with the group-indexed ceiling,
   prints a PASS/FAIL verdict against the n = 12 pattern (+0.816 / −0.203 / +0.641), and
   writes `outputs/a2_phase4/dissociation_{merged.csv,summary.json}`. It uses the train-only
   `probe_cv_*` columns as primary (the split-scored variant shares the test split with the
   gap) and prints the split-scored as a labeled sensitivity check. **If the verdict is DOES
   NOT REPLICATE, that is the finding — report it, do not restrict back to 12** (the script
   says so in its own output). Verified to reproduce +0.816 / −0.203 / +0.641 on the current
   n = 12 data.
2. Shot-noise arm: confirm the gap pattern survives 8192 and 1024 shots + 2% depolarizing,
   and that `probe_advantage` (calibrated on exact numbers) still predicts noisy gaps.
3. Multiclass arm: confirm the trained models stay under their encoding's ceiling at K = 3
   and K = 10.
4. Fill manuscript §5.5 (`docs/A2_MANUSCRIPT.md`) from the Phase 4 outputs; the rest of the
   draft is written. Add the A1 self-citation once A1's venue is assigned (Phase 0).

## Standing honesty commitments

- Phase 3C P5 failed as registered; the floor-relative repair is post-hoc and is labelled
  that way wherever it appears.
- Phase 2b Test A failed; §10.4d (re-uploading, n=14) remains the headline, with 2b as
  ansatz-controlled corroboration that reports its own failure plainly.
- Phase 3B is retrospective on arms that already existed; only 3C is prospective.
- The shot-noise models use a straight-through gradient estimator, which is optimistic
  relative to hardware parameter-shift. Disclosed in `models_noisy.py`.
