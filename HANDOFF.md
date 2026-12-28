# HANDOFF — read this first

_Updated 2026-12-02 for release 2.0.0 (branch `master`). Previous version: 2026-08-17 at
`69555db`. This is the session-pickup document: what state both papers are in, what is
genuinely left, and how to verify any of it in about two minutes._

The forward plan lives in [`docs/ROADMAP.md`](docs/ROADMAP.md). This file is the present
tense.

---

## Read this before you trust anything else

**Verify a "still owed" item against the actual file before acting on it.** This repo's
notes have now been wrong three times in the same direction, claiming work was outstanding
after it had landed:

1. The A1 §2 Zając paragraph sat marked "blocking" for ~3 weeks after `33e518c`.
2. "Phase 0 banking" (affiliation, e-mail, declarations, DOI) was listed here, in
   `docs/A2_STATUS.md` and in the cover letter as *the* blocker from August until December,
   although A1 was posted to Zenodo on 2026-09-05 and the v2 manuscript (`3d22823`,
   2026-11-04) already carries every one of those items.
3. `TODO.md` described finished Phase 2/4 work as in flight; it is retired.

A session that trusts a stale note redoes finished work, or "fixes" something that was
already correct. Grep the manuscript; query the record; then decide.

---

## One-line status

**Both papers are scientifically complete and packaged.** A1 v1 is public as a Zenodo
preprint; A1 v2 and A2 are ready to submit. The GitHub repository is now public, so the
forecast commits cited in A1 can be inspected. What remains is a handful of decisions
and uploads that only the author can do (license, optional Zenodo v2.0.0 refresh, venue
choice), listed in `docs/ROADMAP.md` §1.

---

## Verify the whole state in ~2 minutes

```bash
python -m pytest tests/ -q
python scripts/verify_manuscript_claims.py
python scripts/verify_references.py
python scripts/make_figures.py
python -m ruff check src tests scripts kaggle run_experiment.py run_analysis.py
python -m mypy src run_experiment.py run_analysis.py
```

Expected, as of release 2.0.0:

| check | expected |
|---|---|
| test suite | **192 passed** |
| manuscript claims (A2) | **50 claims, 0 mismatches** |
| references (A2) | **11 entries, 10 citations, 0 dangling, 0 orphan** |
| figures | 5 figures + Table 1; **byte-identical on regeneration** (git status stays clean) |
| ruff / mypy | clean / clean |

Then build the release (needs a clean tree; see `docs/RELEASE.md`):

```bash
python scripts/package_release.py
```

It compiles both papers from flat temporary bundles and fails on any undefined reference,
citation or missing figure.

---

## The two papers

### A1 — `docs/DISSERTATION_A1_v2.md` (current) · `docs/latex/A1_v2.tex`
A pre-training diagnostic for amplitude-encoding failure, plus evaluated symmetry-breaking
remedies. n = 15, headline ρ = −0.72 (p = 0.003).

- **Public record:** Zenodo preprint v1.0.0, 2026-09-05, concept DOI
  `10.5281/zenodo.22323357` (record 22323358, CC-BY-4.0). Its `A1_arXiv_bundle.zip`
  (892 KB) contains the September manuscript plus code, tables and figures under `code/`
  and `tables/`, but **no Git history**. The GitHub repository
  `https://github.com/huzknowgit/amplitude-encoding-diagnostic` is now public, so commits
  `9f53b94` (forecast) and `7410307` (remedy-arm artifacts) are inspectable. A Zenodo
  v2.0.0 upload of the final code archive is optional.
- **v2 (2026-11-04)** restructured the paper after reader feedback; no new results.
  Title block, declarations, funding, competing interests, author contributions, AI-tool
  disclosure and DOI are all filled. **ORCID is the only empty author field** (optional for
  most venues).
- **Release 2.0.0 added the figures.** Until now both A1 PDFs had *zero* figures and only
  pointed at PNG paths. v2 now embeds three (synthetic sweep, n = 15 cosine scatter, remedy
  recovery) with captions checked against the tables. The fourth existing plot,
  `diagnostic_scatter.png`, is deliberately *not* embedded: it is annotated with the pooled
  n = 25 statistics the paper rejects as pseudo-replicated.
- `docs/DISSERTATION_A1.md` is v1, kept as the record; it still has `[TO ADD]` placeholders
  that v2 resolved. Do not submit from it.
- §2 already distinguishes A1's *dataset × encoding* score from Zając's
  *encoding-intrinsic* scores (`33e518c`). **Done — do not re-add it.**

### A2 — `docs/A2_MANUSCRIPT.md` · `docs/latex/A2.tex`
"The encoding is the hypothesis class." n = 30, plus a four-cell hardware run. Targeting
npj Quantum Information.

- Release 2.0.0 added the **A1 self-citation** (`[Farooq, 2026]`, the Zenodo preprint) and
  a **Statements and Declarations** section, which A2 lacked entirely and npj requires. The
  funding / competing-interests / contributions / AI wording mirrors A1's; **the author
  should confirm it applies to A2 too.** The acknowledgement uses IBM's standard wording for
  work that used IBM Quantum services.
- Supporting docs: `docs/A2_STATUS.md` (phase board), `docs/A2_REFERENCES.md`,
  `docs/A2_RELATED_WORK.md`, `docs/A2_PHASE3C_PREREGISTRATION.md`.

---

## Hardware arm — how to run more, safely

`scripts/run_hardware_arm.py`. **Dry run is the default; `--submit` is required to touch a
device.** The budget is non-refundable, so the script is built defensively. About **420 s of
the 600 s budget is unused** (the run cost 172 s + 7 s calibration).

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

These are guarded by tests or tooling. If you touch the relevant code, run the suite.

- **Bit ordering** in `src/qnn_vs_classical/hardware_run.py`. Three conventions meet in
  `expectations_from_counts`, and getting it wrong yields plausible numbers rather than a
  crash. Pinned per basis state in `tests/test_hardware_run.py`; mutation-tested.
- **QPU usage accounting** uses `RuntimeJobV2.usage(partial=True)` and *warns* rather than
  dropping an unreadable value. Pinned in `tests/test_run_hardware_arm.py`.
- **Backend resolution** happens once per run; per-cell `least_busy` would be a confound.
- **Figures are generated, never hand-edited.** `scripts/make_figures.py` reads only
  committed CSVs and now writes PDFs without a creation date, so an unchanged regeneration
  leaves git clean. A diff in `docs/figures/` therefore means the *data* changed.
- **Two sources per paper.** Each manuscript exists as Markdown (the edited source) and
  LaTeX (the typeset one). Any change to a number or claim must land in both; the verifiers
  only read the Markdown/CSV side. A tex ↔ md consistency check is on the roadmap.
- **The code archive is HEAD only.** `package_release.py` refuses a dirty tree for that
  reason; do not work around it with `--allow-dirty` for a real release.

---

## Standing honesty commitments

Carried forward and enforced in the manuscripts. Full list in `docs/A2_STATUS.md`; the ones
most likely to be accidentally reversed:

- The **"cosine fails at SVD-8" claim is withdrawn** — it was an n=12 power artifact. At
  n=30 the cosine gives ρ = −0.481 (p = 0.007). The ceiling probe is preferred because it is
  *stronger*, not because the cosine broke.
- The **paired recovery result weakened at scale** (Wilcoxon p = 0.164, 15/30, versus
  p = 0.016 and 9/12 at n = 12). Swapping encoding is *not* a general remedy.
- **A pre-registered prediction failed** (the angle-gap null, ρ = −0.363, p = 0.049) and is
  reported plainly in §5.3.
- **Raw `T_E` is dead as a predictor** at n = 30 (ρ = −0.018).
- **Hardware is n = 2, one seed, inference only.** A single data point in the ranking's
  favour, not a trend; degradation does *not* track circuit depth cleanly.
- **A1's pooled n = 25 correlation is pseudo-replicated** and is cited only to reject it.
- **No quantum advantage is claimed.**

---

## Key paths

```
docs/DISSERTATION_A1_v2.md       A1 manuscript (current; v1 = DISSERTATION_A1.md)
docs/A2_MANUSCRIPT.md            A2 manuscript
docs/latex/                      A1_v2.tex, A2.tex (build: pdflatex twice)
docs/Farooq_2026_*.pdf           built PDFs (A1 v2, A2)
docs/ROADMAP.md                  plan from here
docs/RELEASE.md                  what the release contains and where each file goes
docs/A2_STATUS.md                A2 phase board
docs/figures/                    A2 fig1..fig5 (.pdf for typesetting, .png for review)
outputs/a1_suite/analysis/       A1 figures (sweep, recovery) + supplementary plots
outputs/a1_expanded/             A1 n=15 artifacts incl. the headline scatter
outputs/a2_phase4/               A2 n=30 arm, shot noise, multiclass, dissociation
outputs/a2_hardware/             hardware counts, results CSV, usage ledger
scripts/package_release.py       submission bundles + code archive + checksums
scripts/make_figures.py          A2 figures + Table 1
scripts/verify_manuscript_claims.py   50 A2 claims re-derived from artifacts
scripts/verify_references.py     A2 citation <-> reference coverage
scripts/run_hardware_arm.py      hardware arm (dry run by default)
```

---

## Housekeeping notes

- 16 Traycer worktrees live under `~/.traycer/worktrees/`, each on a `traycer/*` branch with
  **no commits beyond `master`**. They belong to that tool; prune them from it (or with
  `git worktree remove`) when no longer needed. Fully merged local branches from the July
  build (`a1/*`, `worktree-agent-*`, `papers/latex-builds`) were deleted in release 2.0.0;
  every commit they held is on `master`.
- `docs/Farooq_2026_Amplitude-Encoding-Diagnostic_Dissertation.pdf` is an untracked July
  export of v1 with `[TO ADD]` placeholders. Superseded; safe to delete.
- `outputs/final_suite` memory columns are all 0.0 (a Win32 API bug fixed after that run);
  timing columns are fine and no paper number uses memory.

_Environment: Python 3.13.7, qiskit 2.5.2, qiskit-ibm-runtime 0.49.0, MiKTeX pdflatex.
Exact package pins in `requirements-lock.txt`._
