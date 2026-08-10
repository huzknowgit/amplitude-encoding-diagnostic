# TODO — A2 (npj Quantum Information) + A1 banking

_Last updated: 2026-08-09. A1 is scientifically complete; A2 is the active work._

## Thesis (one line)
An encoding is a choice of hypothesis class: it induces an invariance group **G**, any
model can only represent G-invariant functions, and accuracy is ceilinged by the best
G-invariant classifier. Amplitude encoding = the **G = ℤ₂** case. A1's cosine diagnostic
is the ℤ₂ instance of a general, group-indexed instrument.

---

## NOW — in flight
- [ ] **Phase 2 · musk reuploading arm on Kaggle** — running detached (Save & Run All).
      Bundle + notebook delivered. On finish: download `musk_dissociation_outputs.zip`,
      drop `musk/` + `crossencoding_dissociation.{csv,json}` into `outputs/a1_expanded/`.
      Moves the dissociation from n=14 → **n=15**.

## Phase 2 — cross-encoding falsification (HEADLINE for npj)
Kill criterion: cosine must predict the gap under **amplitude** but NOT under other
encodings. If it predicts everywhere → it's just dataset difficulty (A1 Limitation 7), test fails.
- [ ] Finish n=15 dissociation with musk (above).
- [ ] **Add genuine angle + ZZ/IQP encodings** as `--model-variant` options (reuploading
      is only a proxy for "not-even"; the real test needs true alternative encodings).
- [ ] Re-run the 15 datasets under angle + IQP; confirm cosine predicts amplitude gap
      but NOT angle/IQP gaps. This is the paper's central figure.

## Phase 1 — theory (mostly no-compute)
- [ ] Write encoding → invariance-group G formalization.
- [ ] Decoder no-go as a short **extending proposition** (Zając Thm 4.1 already proves the
      quadratic-form ceiling for data-independent U + comp-basis measurement; our addition
      covers multi-copy / adaptive / general POVM, which Zając explicitly excludes).
- [ ] §2 paragraph distinguishing A1/A2's **dataset × encoding** score from Zając's
      **encoding-intrinsic** scores (an encoding-only metric can't rank datasets — that's the gap).

## Phase 3 — general framework
- [ ] Group-indexed diagnostic + prospective **OSF-preregistered** design principle.

## Phase 4 — scale (near-mandatory for npj)
- [ ] 30+ datasets, multiclass, finite-shot noise.
- [ ] Free-tier IBM hardware run.

---

## A1 banking (Phase 0 — blocks submission, not research)
- [ ] **USER**: affiliation, ORCID, email, funding statement.
- [ ] **USER**: confirm venue — MLST (preferred) vs QMI.
- [ ] Public GitHub repo + **Zenodo DOI** for data-availability statement.
- [ ] MD → Word conversion in target template (can do via docx skill).
- [ ] Verify the 4 `a1_suite` figures are 300 dpi / vector.

## Housekeeping
- [ ] Commit the untracked A2 scripts + artifacts (`scripts/crossencoding_dissociation.py`,
      `scripts/null_calibrated_trace_distance.py`, `scripts/symmetry_cost_delta_t.py`,
      `outputs/a1_expanded/*`, `notebooks/kaggle_musk_dissociation.ipynb`) so work isn't lost.

## Closed (negative results — kept out of A1, motivate A2)
- [x] Phase 1B null-calibrated T — label-permutation null is the wrong reference; makes T worse.
- [x] Phase 1B′ ΔT / symmetry-cost — fails out-of-sample; confirms the cosine is the predictor.
