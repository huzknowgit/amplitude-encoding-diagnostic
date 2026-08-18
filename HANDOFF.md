# HANDOFF — read this first

_Written 2026-08-17 at commit `69555db` (branch `master`). This is the session-pickup
document: what state both papers are in, what is genuinely left, and how to verify any of
it in under two minutes._

---

## Read this before you trust anything else

**Verify a "still owed" item against the actual file before acting on it.** This repo's
notes have twice claimed work was outstanding when it had already landed — most recently
the A1 §2 Zając paragraph, which sat marked "blocking" in both `TODO.md` and the project
memory for roughly three weeks after it was committed in `33e518c`. A session that trusts
a stale note redoes finished work, or worse, "fixes" something that was already correct.

`TODO.md` in this repo is **stale (2026-08-09)** and describes finished Phase 2/4 work as
in flight. Do not plan from it. This file and `docs/A2_STATUS.md` are the current sources.

---

## One-line status

**Both papers are scientifically complete.** Every experiment is run, every number is
verified against a committed artifact, and every figure is generated rather than
hand-entered. The only remaining blocker is **Phase 0 banking** — author metadata and a
DOI — which is entirely user-supplied and cannot be invented.

---

## Verify the whole state in ~2 minutes

Run these four. If all pass, everything below is true and you can start work with
confidence.

```bash
python -m pytest tests/ -q
```

```bash
python scripts/verify_manuscript_claims.py
```

```bash
python scripts/verify_references.py
```

```bash
python scripts/make_figures.py
```

Expected, as of `69555db`:

| check | expected |
|---|---|
| test suite | **191 passed** |
| manuscript claims | **50 claims, 0 mismatches** |
| references | **10 entries, 9 citations, 0 dangling, 0 orphan** |
| figures | 5 figures + Table 1 regenerate cleanly |

`make_figures.py` rewrites all five PDFs. Their *content* is deterministic but the embedded
timestamp is not, so `git status` will show the four unchanged PDFs as modified. That is
cosmetic — `git restore` them rather than committing timestamp churn.

---

## The two papers

### A1 — `docs/DISSERTATION_A1.md`
A pre-training diagnostic for amplitude-encoding failure, plus validated symmetry-breaking
remedies. Scientifically complete at n=15. Targeting QMI.

- §2 already distinguishes A1's *dataset × encoding* score from Zając's *encoding-intrinsic*
  scores, and cites Thm 4.1 as the theory explaining why the even-quadratic probe tracks the
  QNN ceiling (`33e518c`). **This is done — do not re-add it.**
- Remaining edits are metadata only (see Phase 0 below).
- Not yet converted to Word. QMI wants `.docx`; the `docx` skill can do this on request.

### A2 — `docs/A2_MANUSCRIPT.md`
"The encoding is the hypothesis class" — a group-indexed diagnostic. Targeting npj QI.
All sections written from measured results at n=30, plus a four-cell hardware run.

Supporting docs: `docs/A2_STATUS.md` (phase-by-phase board), `docs/A2_REFERENCES.md`,
`docs/A2_RELATED_WORK.md`, `docs/A2_PHASE3C_PREREGISTRATION.md`.

---

## What is actually left

### 1. Phase 0 banking — THE blocker, and it is yours

None of this can be invented. Both papers are submission-blocked until it exists.

| item | exact location |
|---|---|
| Institution, city, country | `docs/DISSERTATION_A1.md` line 4 |
| Corresponding e-mail, ORCID | `docs/DISSERTATION_A1.md` line 5 |
| Funding statement (or "no specific funding") | A1 *Statements and Declarations* |
| Competing interests — confirm the "none" wording | A1 *Statements and Declarations* |
| Author contributions (single-author line is drafted) | A1 *Statements and Declarations* |
| AI-tool disclosure, per venue policy | A1 *Statements and Declarations* |
| Public GitHub URL + Zenodo DOI | A1 *Code availability* |

Then: once A1 has a venue and an identifier, fill A2's **self-citation** in
`docs/A2_REFERENCES.md`. That is the last dependency between the two papers.

### 2. Optional strengtheners — neither is blocking

- **~420s of IBM Quantum budget is unused.** The hardware arm cost ~179s of 600s. A
  multi-seed or more-dataset run would firm up §5.5, whose current limitation is that it is
  n=2 with one seed. See "Hardware" below for the exact command.
- **A1 → Word conversion** for QMI submission.
- The two `Schuld 2021` reference entries would need `2021a`/`2021b` suffixes *only* if the
  target venue uses bare `Author (year)` citations. Under the current author-year style the
  differing author lists already disambiguate; the decision is recorded in
  `scripts/verify_references.py`'s `ACCEPTED_AMBIGUITY` table.

---

## Hardware arm — how to run more, safely

`scripts/run_hardware_arm.py`. **Dry run is the default; `--submit` is required to touch a
device.** The budget is non-refundable, so the script is built defensively.

```bash
python scripts/run_hardware_arm.py
```

That contacts nothing and exercises the full scoring path by sampling the exact
distribution. Then, worst cell first:

```bash
python scripts/run_hardware_arm.py --submit --calibrate --datasets breast_cancer --encodings angle
```

Then the real run, **pinned to the same backend** so cells stay comparable:

```bash
python scripts/run_hardware_arm.py --submit --backend ibm_marrakesh --max-samples 150 --shots 1024
```

Check what a job actually cost (needs `IBM_QUANTUM_TOKEN` in *your* environment):

```bash
python scripts/check_job_usage.py <job_id>
```

Notes that matter:
- Completed `(dataset, encoding)` cells are skipped on re-run; delete rows from
  `outputs/a2_hardware/hardware_arm.csv` to force a redo.
- Raw counts are written **before** any scoring, so an analysis bug cannot destroy paid data.
- A pre-flight refuses cells whose routed two-qubit count exceeds `--max-twoq` (default 200);
  `--force-deep` overrides. Heavy-hex has girth 12, so the CNOT ring is not embeddable and
  routing inflates the 8-qubit angle circuit from 40 logical to ~101–131 two-qubit gates.
- After any new hardware cells, re-run
  `python scripts/add_hardware_subsample_classical.py` so the classical control is scored on
  the same subsample, then update the §5.5 table and `verify_manuscript_claims.py`.

---

## Things that must not silently regress

These are guarded by tests. If you touch the relevant code, run the suite.

- **Bit ordering** in `src/qnn_vs_classical/hardware_run.py`. Three conventions meet in
  `expectations_from_counts`, and getting it wrong yields plausible numbers rather than a
  crash. Pinned per basis state in `tests/test_hardware_run.py`; mutation-tested (flipping
  the index fails 8 tests).
- **QPU usage accounting.** It previously read a `metrics()` key that does not exist on the
  installed client and silently reported `0.0s` for a job that really cost budget. Now uses
  `RuntimeJobV2.usage(partial=True)` and *warns* rather than dropping an unreadable value.
  Pinned in `tests/test_run_hardware_arm.py`.
- **Backend resolution** happens once per run. Resolving `least_busy` per cell would let the
  amplitude and angle arms land on different devices — a confound, not a convenience.
- **Figures are generated, never hand-edited.** `scripts/make_figures.py` reads only
  committed CSVs. Regenerate; do not touch a number in a figure.

---

## Standing honesty commitments

Carried forward and enforced in the manuscripts. Full list in `docs/A2_STATUS.md`; the ones
most likely to be accidentally reversed:

- The **"cosine fails at SVD-8" claim is withdrawn** — it was an n=12 power artifact. At
  n=30 the cosine gives ρ = −0.481 (p = 0.007). The ceiling probe is preferred because it is
  *stronger*, not because the cosine broke. Do not let the old framing creep back.
- The **paired recovery result weakened at scale** (Wilcoxon p = 0.164, 15/30, versus
  p = 0.016 and 9/12 at n = 12). Swapping encoding is *not* a general remedy. This is
  reported as the paper's most useful negative result (§5.2, Figure 2), not minimised.
- **A pre-registered prediction failed** (the angle-gap null, ρ = −0.363, p = 0.049) and is
  reported plainly in §5.3. The correlation-difference test does not rescue it; it
  establishes a different, better-specified claim. Both belong in the paper.
- **Raw `T_E` is dead as a predictor** at n = 30 (ρ = −0.018).
- **Hardware is n = 2, one seed, inference only.** It shows the simulator-predicted encoding
  ranking surviving real noise in both cells tested — a single data point in the ranking's
  favour, not a trend. The degradation does *not* track circuit depth cleanly, and §5.5 says
  so rather than fitting it to a tidier story.
- **No quantum advantage is claimed.** The achievable class under amplitude encoding is
  classically simulable; the contribution is diagnostic.

---

## Key paths

```
docs/DISSERTATION_A1.md          A1 manuscript
docs/A2_MANUSCRIPT.md            A2 manuscript
docs/A2_STATUS.md                A2 phase board — current, keep it that way
docs/figures/                    fig1..fig5 (.pdf for typesetting, .png for review)
docs/tables/table1_datasets.md   generated dataset table
outputs/a2_phase4/               n=30 arm, shot noise, multiclass, dissociation
outputs/a2_hardware/             hardware counts, results CSV, usage ledger
scripts/make_figures.py          all figures + Table 1
scripts/verify_manuscript_claims.py   50 claims re-derived from artifacts
scripts/verify_references.py     citation <-> reference coverage
scripts/run_hardware_arm.py      hardware arm (dry run by default)
src/qnn_vs_classical/hardware_run.py  counts -> logit (the delicate part)
```

---

## Recent history

```
69555db  Add Figure 5 (hardware), settle the Schuld reference, correct a stale blocker
c6026b3  Report the real IBM Quantum hardware run: 4/4 cells, 172s of a 600s budget
0b72be1  Fix QPU usage accounting: it was silently reporting 0.0s on real jobs
342d845  Verify the runtime API surface now that qiskit-ibm-runtime is installed
261875c  Add the hardware arm runner, built around a non-refundable 10-minute budget
3556f07  Add a references checker and record a clean coverage pass
3116605  Bring the status board up to date with the finished Phase 4 runs
43414be  Add figure 4: the pre-registered reversal, drawn per seed
f7ecff9  Add the three manuscript figures and the generated dataset table
3d8e8d1  Rewrite the results section against the completed n=30 Phase 4 runs
```

_Environment note: `qiskit-ibm-runtime` 0.49 is installed, which upgraded qiskit 2.2.3 →
2.5.2. The full suite was re-run after that upgrade (191 passed), including the
cross-framework check that the Qiskit circuits still reproduce the project simulator._
